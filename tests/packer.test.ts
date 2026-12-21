import { describe, expect, it } from "vitest";
import { ArrayType, Bit, DataViewPacker, Float16, Float32, Int8, SignedBit, Struct, TSLPacker, Uint16, Uint32, Uint32Packer, Uint8 } from "../src";

const createDataViewPacker = <T extends Struct<any>>(struct: T, packMsbFirst = true, littleEndian = true) => {
    const packer = new DataViewPacker(struct, packMsbFirst, littleEndian);
    const buffer = packer.setBuffer();

    return {
        packer,
        buffer,
        view: packer.view
    };
};

const createUint32Packer = <T extends Struct<any>>(struct: T, packMsbFirst = true) => {
    const packer = new Uint32Packer(struct, packMsbFirst);
    const buffer = packer.setBuffer();

    return {
        packer,
        buffer,
        view: packer.view
    };
};

const readUint32LE = (buffer: ArrayBuffer, byteOffset: number) => new DataView(buffer).getUint32(byteOffset, true);

describe("BitPacker Memory Layout & Offset Accuracy Test Suite", () => {

    it("verifies exact bit locations during automatic 32-bit bucket spilling", () => {
        const schema = new Struct({
            b1: new Bit(3),   // Bucket 0: bits 0..2
            b2: new Bit(29),  // Bucket 0: bits 3..31 (Fills Bucket 0)
            b3: new Bit(12),  // Bucket 1: bits 0..11
            b4: new Bit(25),  // Spills! Needs 25 bits, only 20 left in Bucket 1.
                              // Must jump to Bucket 2: bits 0..24
        });

        expect(schema.fields.b1.offset).toBe(0);
        expect(schema.fields.b2.offset).toBe(3);
        expect(schema.fields.b3.offset).toBe(32);
        expect(schema.fields.b4.offset).toBe(64); // Spilled to next bucket
        expect(schema.SIZE).toBe(89);            // 64 + 25
        expect(schema.stride).toBe(12);          // 3 full 32-bit buckets = 12 bytes

        const { buffer, view } = createDataViewPacker(schema, true, true);

        view.b1 = 0b101;
        view.b2 = 0x1FFFFFFF;
        view.b3 = 0xABC;
        view.b4 = 0x1234567 & 0x1FFFFFF; // 25-bit mask

        expect(view.b1).toBe(0b101);
        expect(view.b2).toBe(0x1FFFFFFF);
        expect(view.b3).toBe(0xABC);
        expect(view.b4).toBe(0x1234567 & 0x1FFFFFF);

        // Verification of raw bucket memory:
        // Bucket 0: (0b101 << 29) | (0x1FFFFFFF) = 0xBFFFFFFF
        expect(readUint32LE(buffer, 0)).toBe(0xBFFFFFFF);
        // Bucket 1: (0xABC << 20) = 0xABC00000
        expect(readUint32LE(buffer, 4)).toBe(0xABC00000);
        // Bucket 2: (0x1234567 & 0x1FFFFFF) << 7 = 0x91A2B380
        expect(readUint32LE(buffer, 8)).toBe(((0x1234567 & 0x1FFFFFF) << 7) >>> 0);
    });

    it("verifies array striding math with 31-bit elements in raw memory", () => {
        const schema = new Struct({
            flag: new Bit(1),
            arr: new ArrayType(new Bit(31), 3) // 31 bits each. Each element must get its own bucket
        });

        expect(schema.SIZE).toBe(96);
        expect(schema.stride).toBe(12);

        const { buffer, view, packer } = createDataViewPacker(schema, true, true);

        expect(packer.struct.fields.arr.offset).toBe(1);
        expect(packer.struct.fields.arr.getElementOffset(0)).toBe(1);
        expect(packer.struct.fields.arr.getElementOffset(1)).toBe(33);
        expect(packer.struct.fields.arr.getElementOffset(2)).toBe(65);

        view.flag = 1;
        view.arr.set(0, 0x55555555 & 0x7FFFFFFF); // 0x55555555
        view.arr.set(1, 0x2AAAAAAA & 0x7FFFFFFF); // 0x2AAAAAAA
        view.arr.set(2, 0x7FFFFFFF);              // All 31 bits set

        expect(view.flag).toBe(1);
        expect(view.arr.get(0)).toBe(0x55555555 & 0x7FFFFFFF);
        expect(view.arr.get(1)).toBe(0x2AAAAAAA & 0x7FFFFFFF);
        expect(view.arr.get(2)).toBe(0x7FFFFFFF);

        expect(readUint32LE(buffer, 0)).toBe(0xD5555555);
        expect(readUint32LE(buffer, 4)).toBe(0x2AAAAAAA);
        expect(readUint32LE(buffer, 8)).toBe(0x7FFFFFFF);
    });

    it("verifies sub-structs starting mid-bucket pack tightly without phantom padding", () => {
        const Vector3D = new Struct({
            x: new Bit(4),
            y: new Bit(8),
            z: new Bit(8)
        });

        const schema = new Struct({
            header: new Bit(12),  // Bucket 0: bits 0..11
            vector: Vector3D,     // Bucket 0: bits 12..31 (4 + 8 + 8 = 20 bits) -> Perfect fit!
            footer: new Uint16()  // Bucket 1: bits 0..15
        });

        expect(schema.SIZE).toBe(48); // 32 bits (Bucket 0) + 16 bits (Bucket 1)
        expect(schema.stride).toBe(6);

        const { buffer, view, packer } = createDataViewPacker(schema, true, true);

        expect(packer.struct.fields.header.offset).toBe(0);
        expect(packer.struct.fields.vector.offset).toBe(12);
        expect(packer.struct.fields.vector.fields.x.offset).toBe(12);
        expect(packer.struct.fields.vector.fields.y.offset).toBe(16);
        expect(packer.struct.fields.vector.fields.z.offset).toBe(24);
        expect(packer.struct.fields.footer.offset).toBe(32);

        view.header = 0x00A;
        view.vector.x = 0xB;
        view.vector.y = 0xCC;
        view.vector.z = 0xDD;
        view.footer = 0x1234;

        expect(view.header).toBe(0x00A);
        expect(view.vector.x).toBe(0xB);
        expect(view.vector.y).toBe(0xCC);
        expect(view.vector.z).toBe(0xDD);
        expect(view.footer).toBe(0x1234);

        expect(readUint32LE(buffer, 0)).toBe(0x00ABCCDD);
        expect(readUint32LE(buffer, 4)).toBe(0x12340000);
    });

    it("verifies two-phase unaligned array layout (mid-bucket start to full buckets)", () => {
        const schema = new Struct({
            prefix: new Bit(12),
            data: new ArrayType(new Bit(8), 5)
        });

        const { buffer, view, packer } = createDataViewPacker(schema, true, true);

        expect(packer.struct.fields.data.offset).toBe(16);
        expect(packer.struct.fields.data.leftOverInBucket).toBe(0);
        expect(packer.struct.fields.data.getElementOffset(0)).toBe(16);
        expect(packer.struct.fields.data.getElementOffset(1)).toBe(24);
        expect(packer.struct.fields.data.getElementOffset(2)).toBe(32);
        expect(packer.struct.fields.data.getElementOffset(3)).toBe(40);
        expect(packer.struct.fields.data.getElementOffset(4)).toBe(48);

        view.prefix = 0x123;
        view.data.set(0, 0xAA);
        view.data.set(1, 0xBB);
        view.data.set(2, 0xCC);
        view.data.set(3, 0xDD);
        view.data.set(4, 0xEE);

        expect(view.prefix).toBe(0x123);
        expect(view.data.get(0)).toBe(0xAA);
        expect(view.data.get(1)).toBe(0xBB);
        expect(view.data.get(2)).toBe(0xCC);
        expect(view.data.get(3)).toBe(0xDD);
        expect(view.data.get(4)).toBe(0xEE);

        // Verification of raw buffer contents:
        // Bucket 0: (0x123 << 20) | (0xAA << 8) | 0xBB = 0x1230AABB
        expect(readUint32LE(buffer, 0)).toBe(0x1230AABB);
        // Bucket 1: (0xCC << 24) | (0xDD << 16) | (0xEE << 8) = 0xCCDDEE00
        expect(readUint32LE(buffer, 4)).toBe(0xCCDDEE00);
    });

    it("verifies LSB-first vs MSB-first packing at raw bit positions", () => {
        const lsbSchema = new Struct({
            a: new Bit(4),
            b: new Bit(4)
        });

        const { buffer: lsbBuffer, view: lsbView } = createDataViewPacker(lsbSchema, false, true);
        lsbView.a = 0x1;
        lsbView.b = 0x2;

        expect(lsbView.a).toBe(0x1);
        expect(lsbView.b).toBe(0x2);
        expect(readUint32LE(lsbBuffer, 0)).toBe(0x21);

        const msbSchema = new Struct({
            a: new Bit(4),
            b: new Bit(4)
        });

        const { buffer: msbBuffer, view: msbView } = createDataViewPacker(msbSchema, true, true);
        msbView.a = 0x1;
        msbView.b = 0x2;

        expect(msbView.a).toBe(0x1);
        expect(msbView.b).toBe(0x2);
        expect(readUint32LE(msbBuffer, 0)).toBe(0x12000000);
    });

    it("verifies zero allocation proxy identity preservation across setBuffer", () => {
        const schema = new Struct({ val: new Uint32() });
        const packer = new DataViewPacker(schema, true, true);
        const buffer1 = packer.setBuffer();
        const view1 = packer.view;

        view1.val = 0x11111111;
        expect(view1.val).toBe(0x11111111);
        expect(readUint32LE(buffer1, 0)).toBe(0x11111111);

        const buffer2 = new ArrayBuffer(schema.stride);
        expect(packer.setBuffer(buffer2)).toBe(buffer2);
        expect(view1).toBe(packer.view);

        view1.val = 0x22222222;
        expect(view1.val).toBe(0x22222222);
        expect(readUint32LE(buffer2, 0)).toBe(0x22222222);
        expect(readUint32LE(buffer1, 0)).toBe(0x11111111);
    });

    it("verifies TSL Packer node AST generation structure", () => {
        const ParticleStruct = new Struct({
            life: new Bit(10),
            size: new Bit(10),
            color: new Struct({
                r: new Bit(6),
                g: new Bit(6)
            })
        });

        const EmitterSchema = new Struct({
            particles: new ArrayType(ParticleStruct, 4),
            count: new Uint16()
        });

        const mockNode = (): any => ({
            element: () => mockNode(),
            sub: () => mockNode(),
            div: () => mockNode(),
            floor: () => mockNode(),
            shiftRight: () => mockNode(),
            bitAnd: () => mockNode(),
            mul: () => mockNode(),
            add: () => mockNode(),
            shiftLeft: () => mockNode(),
            toConst: () => mockNode(),
            get: () => mockNode(),
        });

        const tslPacker = new TSLPacker(EmitterSchema);
        tslPacker.setNode(mockNode());
        const tslView = tslPacker.view;

        expect(EmitterSchema.SIZE).toBe(144);
        expect(EmitterSchema.stride).toBe(18);
        expect(tslView.particles.length).toBe(4);
        expect(tslView.particles.get(0).life).toBeDefined();
        expect(tslView.particles.get(0).color.r).toBeDefined();
        expect(tslView.count).toBeDefined();
        expect(tslView.particles.get(mockNode()).life).toBeDefined();
    });

    it("verifies unaligned array mid-bucket alignment, pre-padding, and bucket spilling", () => {
        // Case 1: space (20) is an exact multiple of elemSize (10) -> starts at bit 12
        const exactFit = new Struct({
            prefix: new Bit(12),
            data: new ArrayType(new Bit(10), 6)
        });

        expect(exactFit.fields.prefix.offset).toBe(0);
        expect(exactFit.fields.data.offset).toBe(12);
        expect(exactFit.fields.data.leftOverInBucket).toBe(2);
        expect(exactFit.fields.data.getElementOffset(0)).toBe(12);
        expect(exactFit.fields.data.getElementOffset(1)).toBe(22);
        expect(exactFit.fields.data.getElementOffset(2)).toBe(32);
        expect(exactFit.fields.data.getElementOffset(3)).toBe(44);
        expect(exactFit.fields.data.getElementOffset(4)).toBe(54);
        expect(exactFit.fields.data.getElementOffset(5)).toBe(64);

        const { view, buffer } = createDataViewPacker(exactFit, true, true);
        view.prefix = 0x123;
        view.data.set(0, 0x2AA);
        view.data.set(1, 0x155);
        view.data.set(2, 0x3FF);
        view.data.set(3, 0x111);
        view.data.set(4, 0x222);
        view.data.set(5, 0x333);

        expect(view.prefix).toBe(0x123);
        expect(view.data.get(0)).toBe(0x2AA);
        expect(view.data.get(1)).toBe(0x155);
        expect(view.data.get(2)).toBe(0x3FF);
        expect(view.data.get(3)).toBe(0x111);
        expect(view.data.get(4)).toBe(0x222);
        expect(view.data.get(5)).toBe(0x333);
        expect(readUint32LE(buffer, 0)).toBe(0x123AA955);

        // Case 2: space (21) % elemSize (10) = 1 -> pre-pads 1 bit to offset 12
        const prePadded = new Struct({
            prefix: new Bit(11),
            data: new ArrayType(new Bit(10), 4)
        });
        expect(prePadded.fields.data.offset).toBe(12);
        expect(prePadded.fields.data.getElementOffset(2)).toBe(32);
        expect(prePadded.fields.data.getElementOffset(3)).toBe(44);

        // Case 3: space (7) < elemSize (10) -> spills to next bucket boundary (offset 32)
        const spilled = new Struct({
            prefix: new Bit(25),
            data: new ArrayType(new Bit(10), 4)
        });
        expect(spilled.fields.data.offset).toBe(32);
        expect(spilled.fields.data.getElementOffset(0)).toBe(32);
        expect(spilled.fields.data.getElementOffset(2)).toBe(52);
        expect(spilled.fields.data.getElementOffset(3)).toBe(64);
    });

    it("verifies deeply nested struct array flyweight cursor identities", () => {
        const InnerStruct = new Struct({
            val: new Bit(8)
        });

        const ContainerStruct = new Struct({
            inners: new ArrayType(InnerStruct, 2)
        });

        const schema = new Struct({
            nested: ContainerStruct
        });

        const tslPacker = new TSLPacker(schema);
        const tslView = tslPacker.view;

        const nested1 = tslView.nested;
        const nested2 = tslView.nested;
        expect(nested1).toBe(nested2);

        const inners1 = nested1.inners;
        const inners2 = nested1.inners;
        expect(inners1).toBe(inners2);

        const elem1 = inners1.get(0);
        const elem2 = inners1.get(0);
        expect(elem1).toBe(elem2);

        const createMockNode = () => {
            const node: any = {
                sub: () => node,
                mul: () => node,
                div: () => node,
                add: () => node,
                shiftLeft: () => node,
            };
            return node;
        };
        const mockNode1 = createMockNode();
        const dyn1 = inners1.get(mockNode1);
        const dyn2 = inners1.get(mockNode1);
        expect(dyn1).toBe(dyn2);
    });

    it("verifies signed bit packing and float types on CPU", () => {
        const schema = new Struct({
            s8: new Int8(),
            s12: new SignedBit(12),
            f16: new Float16(),
            f32: new Float32()
        });

        const { packer, buffer, view } = createDataViewPacker(schema, true, true);

        view.s8 = -123;
        view.s12 = -1000;
        view.f16 = -15.5;
        view.f32 = 3.14159265;

        expect(view.s8).toBe(-123);
        expect(view.s12).toBe(-1000);
        expect(view.f16).toBe(-15.5);
        expect(Math.abs(view.f32 - 3.14159265)).toBeLessThan(0.00001);

        expect(readUint32LE(buffer, 0)).toBe(0x85C18000);
        expect(readUint32LE(buffer, 4)).toBe(0xCBC00000);
        expect(readUint32LE(buffer, 8)).toBe(0x40490FDB);
    });

    it("verifies TSL Packer AST generation for signed bits and floats", () => {
        const schema = new Struct({
            s8: new Int8(),
            s12: new SignedBit(12),
            f16: new Float16(),
            f32: new Float32()
        });

        const mockNode = (): any => ({
            element: () => mockNode(),
            sub: () => mockNode(),
            div: () => mockNode(),
            floor: () => mockNode(),
            shiftRight: () => mockNode(),
            bitAnd: () => mockNode(),
            mul: () => mockNode(),
            add: () => mockNode(),
            shiftLeft: () => mockNode(),
            toInt: () => mockNode(),
            toUint: () => mockNode(),
            toConst: () => mockNode(),
            get: () => mockNode(),
        });

        const tslPacker = new TSLPacker(schema);
        tslPacker.setNode(mockNode());
        const tslView = tslPacker.view;

        expect(tslView.s8).toBeDefined();
        expect(tslView.s12).toBeDefined();
        expect(tslView.f16).toBeDefined();
        expect(tslView.f32).toBeDefined();

        // Static type assertions:
        const _s8: import("three/webgpu").Node<"int"> = tslView.s8;
        const _s12: import("three/webgpu").Node<"int"> = tslView.s12;
        const _f16: import("three/webgpu").Node<"float"> = tslView.f16;
        const _f32: import("three/webgpu").Node<"float"> = tslView.f32;
        expect(_s8).toBeDefined();
        expect(_s12).toBeDefined();
        expect(_f16).toBeDefined();
        expect(_f32).toBeDefined();

        expect(tslPacker.getBit(schema.fields.s8, 0)).toBeDefined();
        expect(tslPacker.getSignedBit(schema.fields.s12, 8)).toBeDefined();
        expect(tslPacker.getFloat16(schema.fields.f16, 32)).toBeDefined();
        expect(tslPacker.getFloat32(schema.fields.f32, 64)).toBeDefined();
    });

    it("verifies user fields named 'packer', 'baseOffset', 'elementView' do not collide with internals", () => {
        const CollisionSchema = new Struct({
            packer: new Uint8(),
            baseOffset: new Uint16(),
            elementView: new Bit(8)
        });

        const { view, packer } = createDataViewPacker(CollisionSchema);
        view.packer = 42;
        view.baseOffset = 1234;
        view.elementView = 99;

        expect(view.packer).toBe(42);
        expect(view.baseOffset).toBe(1234);
        expect(view.elementView).toBe(99);

        expect(packer.struct).toBe(CollisionSchema);
    });

    it("verifies deep multi-level hierarchical struct topology (3-level entity tree)", () => {
        const Vec3H = new Struct({
            x: new Float16(),
            y: new Float16(),
            z: new Float16(),
        });

        const Quat10 = new Struct({
            x: new SignedBit(10),
            y: new SignedBit(10),
            z: new SignedBit(10),
            w: new SignedBit(10),
        });

        const Transform = new Struct({
            position: Vec3H,
            rotation: Quat10,
            uniformScale: new Float16(),
        });

        const Physics = new Struct({
            velocity: Vec3H.clone(),
            mass: new Float32(),
            flags: new Bit(6),
        });

        const EntitySchema = new Struct({
            entityId: new Uint16(),
            active: new Bit(1),
            transform: Transform,
            physics: Physics,
        });

        for (const createPacker of [createDataViewPacker, createUint32Packer]) {
            const { view } = createPacker(EntitySchema);

            view.entityId = 42000;
            view.active = 1;

            // Level 2 & 3: Transform
            view.transform.position.x = 10.5;
            view.transform.position.y = -20.25;
            view.transform.position.z = 0.5;
            view.transform.rotation.x = -512;
            view.transform.rotation.y = 511;
            view.transform.rotation.z = -1;
            view.transform.rotation.w = 0;
            view.transform.uniformScale = 2.0;

            // Level 2 & 3: Physics
            view.physics.velocity.x = -1.5;
            view.physics.velocity.y = 3.0;
            view.physics.velocity.z = 0.0;
            view.physics.mass = 99.75;
            view.physics.flags = 0b101101;

            expect(view.entityId).toBe(42000);
            expect(view.active).toBe(1);
            expect(view.transform.position.x).toBe(10.5);
            expect(view.transform.position.y).toBe(-20.25);
            expect(view.transform.position.z).toBe(0.5);
            expect(view.transform.rotation.x).toBe(-512);
            expect(view.transform.rotation.y).toBe(511);
            expect(view.transform.rotation.z).toBe(-1);
            expect(view.transform.rotation.w).toBe(0);
            expect(view.transform.uniformScale).toBe(2.0);

            expect(view.physics.velocity.x).toBe(-1.5);
            expect(view.physics.velocity.y).toBe(3.0);
            expect(view.physics.velocity.z).toBe(0.0);
            expect(Math.abs(view.physics.mass - 99.75)).toBeLessThan(0.0001);
            expect(view.physics.flags).toBe(0b101101);
        }
    });

    it("verifies multi-dimensional array topology (array of structs containing arrays)", () => {
        const Cell = new Struct({
            terrain: new Bit(3),
            elevation: new SignedBit(7),
            resources: new ArrayType(new Bit(4), 3),
        });

        const Chunk = new Struct({
            chunkId: new Bit(10),
            cells: new ArrayType(Cell, 4),
        });

        for (const createPacker of [createDataViewPacker, createUint32Packer]) {
            const { view } = createPacker(Chunk);

            view.chunkId = 777;

            for (let i = 0; i < 4; i++) {
                const cell = view.cells.get(i);
                cell.terrain = i + 1;
                cell.elevation = (i % 2 === 0 ? 1 : -1) * (i * 10 + 5);
                cell.resources.set(0, i * 2);
                cell.resources.set(1, i * 3);
                cell.resources.set(2, 15 - i);
            }

            expect(view.chunkId).toBe(777);

            for (let i = 0; i < 4; i++) {
                const cell = view.cells.get(i);
                expect(cell.terrain).toBe(i + 1);
                expect(cell.elevation).toBe((i % 2 === 0 ? 1 : -1) * (i * 10 + 5));
                expect(cell.resources.get(0)).toBe(i * 2);
                expect(cell.resources.get(1)).toBe(i * 3);
                expect(cell.resources.get(2)).toBe(15 - i);
            }
        }
    });

    it("verifies particle system topology with nested RGB struct and lifetime curve array", () => {
        const RGB565 = new Struct({
            r: new Bit(5),
            g: new Bit(6),
            b: new Bit(5),
        });

        const Particle = new Struct({
            alive: new Bit(1),
            age: new Bit(9),
            color: RGB565,
            lifetimeSamples: new ArrayType(new Float16(), 4),
        });

        const ParticleSystem = new Struct({
            systemId: new Uint8(),
            particles: new ArrayType(Particle, 3),
        });

        for (const createPacker of [createDataViewPacker, createUint32Packer]) {
            const { view } = createPacker(ParticleSystem);

            view.systemId = 128;

            const p0 = view.particles.get(0);
            p0.alive = 1;
            p0.age = 250;
            p0.color.r = 31;
            p0.color.g = 63;
            p0.color.b = 0;
            p0.lifetimeSamples.set(0, 0.0);
            p0.lifetimeSamples.set(1, 0.33);
            p0.lifetimeSamples.set(2, 0.66);
            p0.lifetimeSamples.set(3, 1.0);

            const p1 = view.particles.get(1);
            p1.alive = 0;
            p1.age = 0;
            p1.color.r = 0;
            p1.color.g = 32;
            p1.color.b = 31;
            p1.lifetimeSamples.set(0, 10.5);
            p1.lifetimeSamples.set(1, 20.5);
            p1.lifetimeSamples.set(2, 30.5);
            p1.lifetimeSamples.set(3, 40.5);

            const check0 = view.particles.get(0);
            expect(check0.alive).toBe(1);
            expect(check0.age).toBe(250);
            expect(check0.color.r).toBe(31);
            expect(check0.color.g).toBe(63);
            expect(check0.color.b).toBe(0);
            expect(Math.abs(check0.lifetimeSamples.get(0) - 0.0)).toBeLessThan(0.01);
            expect(Math.abs(check0.lifetimeSamples.get(1) - 0.33)).toBeLessThan(0.01);
            expect(Math.abs(check0.lifetimeSamples.get(2) - 0.66)).toBeLessThan(0.01);
            expect(Math.abs(check0.lifetimeSamples.get(3) - 1.0)).toBeLessThan(0.01);

            const check1 = view.particles.get(1);
            expect(check1.alive).toBe(0);
            expect(check1.age).toBe(0);
            expect(check1.color.r).toBe(0);
            expect(check1.color.g).toBe(32);
            expect(check1.color.b).toBe(31);
            expect(check1.lifetimeSamples.get(0)).toBe(10.5);
            expect(check1.lifetimeSamples.get(1)).toBe(20.5);
            expect(check1.lifetimeSamples.get(2)).toBe(30.5);
            expect(check1.lifetimeSamples.get(3)).toBe(40.5);
        }
    });

    it("verifies heterogeneous bucket stress topology across MSB and LSB pack modes", () => {
        const StressSchema = new Struct({
            b1: new Bit(1),
            b3: new Bit(3),
            b5: new Bit(5),
            b7: new Bit(7),
            s9: new SignedBit(9),
            b11: new Bit(11),
            s13: new SignedBit(13),
            f16: new Float16(),
            b17: new Bit(17),
            s19: new SignedBit(19),
            f32: new Float32(),
            u32: new Uint32(),
            s32: new SignedBit(32),
        });

        for (const packMsb of [true, false]) {
            const dv = new DataViewPacker(StressSchema, packMsb, true);
            const u32 = new Uint32Packer(StressSchema.clone(), packMsb);
            const dvBuf = dv.setBuffer();
            const u32Buf = u32.setBuffer();

            const testVals = {
                b1: 1,
                b3: 7,
                b5: 31,
                b7: 127,
                s9: -256,
                b11: 2047,
                s13: -4096,
                f16: -12.5,
                b17: 131071,
                s19: -262144,
                f32: 12345.678,
                u32: 0xDEADBEEF >>> 0,
                s32: -123456789,
            };

            for (const [k, v] of Object.entries(testVals)) {
                (dv.view as any)[k] = v;
                (u32.view as any)[k] = v;
            }

            for (const [k, v] of Object.entries(testVals)) {
                if (k === "f32") {
                    expect(Math.abs((dv.view as any)[k] - v)).toBeLessThan(0.01);
                    expect(Math.abs((u32.view as any)[k] - v)).toBeLessThan(0.01);
                } else {
                    expect((dv.view as any)[k]).toBe(v);
                    expect((u32.view as any)[k]).toBe(v);
                }
            }

            const dvU8 = new Uint8Array(dvBuf);
            const u32U8 = new Uint8Array(u32Buf);
            expect(Array.from(dvU8)).toEqual(Array.from(u32U8));
        }
    });

    it("verifies contiguous multi-instance buffer scanning with nested sub-structs", () => {
        const RecordSchema = new Struct({
            id: new Bit(8),
            status: new Bit(2),
            coords: new Struct({
                x: new SignedBit(11),
                y: new SignedBit(11),
            }),
            temperature: new Float16(),
        });

        const RECORD_COUNT = 10;
        const stride = RecordSchema.bucketStride * 4;
        const totalBytes = RECORD_COUNT * stride;

        const dvBuffer = new ArrayBuffer(totalBytes);
        const u32Buffer = new ArrayBuffer(totalBytes);

        const dvPacker = new DataViewPacker(RecordSchema);
        dvPacker.setBuffer(dvBuffer);

        const u32Packer = new Uint32Packer(RecordSchema.clone());
        u32Packer.setBuffer(u32Buffer);

        for (let i = 0; i < RECORD_COUNT; i++) {
            dvPacker.setBaseOffset(i * stride);
            dvPacker.view.id = (i + 1) * 10;
            dvPacker.view.status = i % 4;
            dvPacker.view.coords.x = -100 + i * 20;
            dvPacker.view.coords.y = 500 - i * 50;
            dvPacker.view.temperature = 20.0 + i * 1.5;

            u32Packer.setBaseOffset(i * stride);
            u32Packer.view.id = (i + 1) * 10;
            u32Packer.view.status = i % 4;
            u32Packer.view.coords.x = -100 + i * 20;
            u32Packer.view.coords.y = 500 - i * 50;
            u32Packer.view.temperature = 20.0 + i * 1.5;
        }

        for (let i = 0; i < RECORD_COUNT; i++) {
            dvPacker.setBaseOffset(i * stride);
            expect(dvPacker.view.id).toBe((i + 1) * 10);
            expect(dvPacker.view.status).toBe(i % 4);
            expect(dvPacker.view.coords.x).toBe(-100 + i * 20);
            expect(dvPacker.view.coords.y).toBe(500 - i * 50);
            expect(dvPacker.view.temperature).toBe(20.0 + i * 1.5);

            u32Packer.setBaseOffset(i * stride);
            expect(u32Packer.view.id).toBe((i + 1) * 10);
            expect(u32Packer.view.status).toBe(i % 4);
            expect(u32Packer.view.coords.x).toBe(-100 + i * 20);
            expect(u32Packer.view.coords.y).toBe(500 - i * 50);
            expect(u32Packer.view.temperature).toBe(20.0 + i * 1.5);
        }

        expect(Array.from(new Uint8Array(dvBuffer))).toEqual(Array.from(new Uint8Array(u32Buffer)));
    });

    it("verifies JSON serialization and deserialization (compact format round-tripping)", () => {
        const schema = new Struct({
            id: new Bit(10),
            signedVal: new SignedBit(12),
            half: new Float16(),
            single: new Float32(),
            tags: new ArrayType(new Bit(8), 4),
            color: new Struct({
                r: new Bit(6),
                g: new Bit(6),
                b: new Bit(6)
            }),
            particles: new ArrayType(new Struct({
                life: new Bit(10),
                size: new Bit(10)
            }), 8)
        });

        const json = schema.toJSON();

        expect(json).toEqual({
            id: "u10",
            signedVal: "i12",
            half: "f16",
            single: "f32",
            tags: ["u8", 4],
            color: {
                r: "u6",
                g: "u6",
                b: "u6"
            },
            particles: [
                {
                    life: "u10",
                    size: "u10"
                },
                8
            ]
        });

        // Reconstruct from JSON
        const restored = Struct.fromJSON(json);

        expect(restored.SIZE).toBe(schema.SIZE);
        expect(restored.stride).toBe(schema.stride);
        expect(restored.fields.id.offset).toBe(schema.fields.id.offset);
        expect(restored.fields.particles.offset).toBe(schema.fields.particles.offset);

        // Verify that the restored struct operates identically in CPU DataViewPacker
        const { view, buffer } = createDataViewPacker(restored, true, true);
        view.id = 512;
        view.signedVal = -50;
        view.half = 1.5;
        view.single = 3.1415;
        // Static type verification that array and struct interfaces are recognized:
        const _tags: import("../src").CPUArrayView<number> = view.tags;
        const _color: { r: number; g: number; b: number } = view.color;
        const _particles: import("../src").CPUArrayView<{ life: number; size: number }> = view.particles;
        expect(_tags).toBeDefined();
        expect(_color).toBeDefined();
        expect(_particles).toBeDefined();

        view.tags.set(0, 0xAB);
        view.tags.set(1, 0xCD);
        view.color.r = 0x1F;
        view.particles.get(0).life = 777;

        expect(view.id).toBe(512);
        expect(view.signedVal).toBe(-50);
        expect(view.half).toBe(1.5);
        expect(Math.abs(view.single - 3.1415)).toBeLessThan(0.001);
        expect(view.tags.get(0)).toBe(0xAB);
        expect(view.tags.get(1)).toBe(0xCD);
        expect(view.color.r).toBe(0x1F);
        expect(view.particles.get(0).life).toBe(777);
    });

    it("verifies factory creation directly from compact JSON string descriptors", () => {
        const schema = Struct.fromJSON({
            flags: "u4",
            pos: {
                x: "f16",
                y: "f16"
            },
            history: ["i16", 5]
        });

        const { view } = createDataViewPacker(schema);
        const _flags: number = view.flags;
        const _pos: { x: number; y: number } = view.pos;
        const _history: import("../src").CPUArrayView<number> = view.history;
        expect(_flags).toBeDefined();
        expect(_pos).toBeDefined();
        expect(_history).toBeDefined();

        view.flags = 0b1010;
        view.pos.x = 2.5;
        view.pos.y = -1.25;
        view.history.set(0, -3200);
        view.history.set(4, 3200);

        expect(view.flags).toBe(0b1010);
        expect(view.pos.x).toBe(2.5);
        expect(view.pos.y).toBe(-1.25);
        expect(view.history.get(0)).toBe(-3200);
        expect(view.history.get(4)).toBe(3200);
    });

    it("verifies CPU array views support Symbol.iterator, values, keys, and entries", () => {
        const schema = new Struct({
            numbers: new ArrayType(new Bit(8), 4),
            vectors: new ArrayType(new Struct({
                x: new Bit(8),
                y: new Bit(8)
            }), 3)
        });

        const { view } = createDataViewPacker(schema);

        // Populate numbers
        view.numbers.set(0, 10);
        view.numbers.set(1, 20);
        view.numbers.set(2, 30);
        view.numbers.set(3, 40);

        // Test for...of on primitive array
        const collectedNumbers: number[] = [];
        for (const num of view.numbers) {
            collectedNumbers.push(num);
        }
        expect(collectedNumbers).toEqual([10, 20, 30, 40]);

        // Test spread on primitive array
        expect([...view.numbers]).toEqual([10, 20, 30, 40]);

        // Test keys and entries on primitive array
        expect([...view.numbers.keys()]).toEqual([0, 1, 2, 3]);
        expect([...view.numbers.entries()]).toEqual([[0, 10], [1, 20], [2, 30], [3, 40]]);

        // Populate struct array
        view.vectors.get(0).x = 1;
        view.vectors.get(0).y = 2;
        view.vectors.get(1).x = 3;
        view.vectors.get(1).y = 4;
        view.vectors.get(2).x = 5;
        view.vectors.get(2).y = 6;

        // Test for...of on struct array with in-loop access
        const pairs: [number, number][] = [];
        for (const v of view.vectors) {
            pairs.push([v.x, v.y]);
        }
        expect(pairs).toEqual([[1, 2], [3, 4], [5, 6]]);

        // Test eager snapshot collection with Array.from mapping
        const snapshots = Array.from(view.vectors, v => ({ x: v.x, y: v.y }));
        expect(snapshots).toEqual([
            { x: 1, y: 2 },
            { x: 3, y: 4 },
            { x: 5, y: 6 }
        ]);

        // Test mutating during for...of iteration
        let multiplier = 10;
        for (const v of view.vectors) {
            v.x *= multiplier;
            v.y *= multiplier;
        }

        expect(view.vectors.get(0).x).toBe(10);
        expect(view.vectors.get(0).y).toBe(20);
        expect(view.vectors.get(1).x).toBe(30);
        expect(view.vectors.get(1).y).toBe(40);
        expect(view.vectors.get(2).x).toBe(50);
        expect(view.vectors.get(2).y).toBe(60);
    });

    it("verifies multi-bucket packing for small-element arrays (BitArray and 10-bit arrays)", () => {
        const BitArraySchema = new Struct({
            bits: new ArrayType(new Bit(1), 70)
        });

        expect(BitArraySchema.fields.bits.elementsPerBucket).toBe(32);
        expect(BitArraySchema.fields.bits.leftOverInBucket).toBe(0);
        expect(BitArraySchema.fields.bits.getElementOffset(0)).toBe(0);
        expect(BitArraySchema.fields.bits.getElementOffset(31)).toBe(31);
        expect(BitArraySchema.fields.bits.getElementOffset(32)).toBe(32);
        expect(BitArraySchema.fields.bits.getElementOffset(64)).toBe(64);
        expect(BitArraySchema.SIZE).toBe(70);
        expect(BitArraySchema.bucketStride).toBe(3);

        const bitPacker = new Uint32Packer(BitArraySchema);
        bitPacker.setBuffer();
        for (let i = 0; i < 70; i++) {
            bitPacker.view.bits.set(i, i % 3 === 0 ? 1 : 0);
        }
        for (let i = 0; i < 70; i++) {
            expect(bitPacker.view.bits.get(i)).toBe(i % 3 === 0 ? 1 : 0);
        }

        const TenBitSchema = new Struct({
            vals: new ArrayType(new Bit(10), 7)
        });

        // 3 elements per 32-bit bucket = 30 bits used, 2 leftover bits at end of each bucket
        expect(TenBitSchema.fields.vals.offset).toBe(0);
        expect(TenBitSchema.fields.vals.elementsPerBucket).toBe(3);
        expect(TenBitSchema.fields.vals.leftOverInBucket).toBe(2);
        expect(TenBitSchema.fields.vals.getElementOffset(0)).toBe(0);
        expect(TenBitSchema.fields.vals.getElementOffset(2)).toBe(20);
        expect(TenBitSchema.fields.vals.getElementOffset(3)).toBe(32);
        expect(TenBitSchema.fields.vals.getElementOffset(5)).toBe(52);
        expect(TenBitSchema.fields.vals.getElementOffset(6)).toBe(64);
        expect(TenBitSchema.offset).toBe(0);
        expect(TenBitSchema.SIZE).toBe(74);
        expect(TenBitSchema.bucketStride).toBe(3);

        const tenPacker = new Uint32Packer(TenBitSchema);
        tenPacker.setBuffer();
        for (let i = 0; i < 7; i++) {
            tenPacker.view.vals.set(i, (i + 1) * 100);
        }
        for (let i = 0; i < 7; i++) {
            expect(tenPacker.view.vals.get(i)).toBe((i + 1) * 100);
        }

        // Regression: bucket-aligned non-divisor array (Bit(17) x 2) followed by trailing field
        const Bit17Schema = new Struct({
            a: new ArrayType(new Bit(17), 2),
            b: new Bit(1),
        });
        expect(Bit17Schema.offset).toBe(0);
        expect(Bit17Schema.fields.a.offset).toBe(0);
        expect(Bit17Schema.fields.a.getElementOffset(0)).toBe(0);
        expect(Bit17Schema.fields.a.getElementOffset(1)).toBe(32);
        expect(Bit17Schema.fields.b.offset).toBe(49);
        expect(Bit17Schema.SIZE).toBe(50);
        expect(Bit17Schema.bucketStride).toBe(2);

        const { view: b17View } = createDataViewPacker(Bit17Schema, true, true);
        b17View.a.set(0, 0x1ABCD);
        b17View.a.set(1, 0x15555);
        b17View.b = 1;
        expect(b17View.a.get(0)).toBe(0x1ABCD);
        expect(b17View.a.get(1)).toBe(0x15555);
        expect(b17View.b).toBe(1);

        // Regression: bucket-aligned array with elemSize > 32 starts at offset 0 (no skipped bucket 0)
        const FortyBitStruct = new Struct({
            hi: new Uint32(),
            lo: new Bit(8),
        });
        const WideArraySchema = new Struct({
            arr: new ArrayType(FortyBitStruct, 2),
        });
        expect(WideArraySchema.offset).toBe(0);
        expect(WideArraySchema.fields.arr.offset).toBe(0);
        expect(WideArraySchema.fields.arr.getElementOffset(0)).toBe(0);
        expect(WideArraySchema.fields.arr.getElementOffset(1)).toBe(64);
        expect(WideArraySchema.bucketStride).toBe(4);

        const { view: wideView } = createDataViewPacker(WideArraySchema, true, true);
        wideView.arr.get(0).hi = 0x11223344;
        wideView.arr.get(0).lo = 0xAA;
        wideView.arr.get(1).hi = 0x55667788;
        wideView.arr.get(1).lo = 0xBB;
        expect(wideView.arr.get(0).hi).toBe(0x11223344);
        expect(wideView.arr.get(0).lo).toBe(0xAA);
        expect(wideView.arr.get(1).hi).toBe(0x55667788);
        expect(wideView.arr.get(1).lo).toBe(0xBB);
    });
});