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

        view.arr.set(0, 0x55555555 & 0x7FFFFFFF); // 0x55555555
        view.arr.set(1, 0x2AAAAAAA & 0x7FFFFFFF); // 0x2AAAAAAA
        view.arr.set(2, 0x7FFFFFFF);              // All 31 bits set

        expect(view.arr.get(0)).toBe(0x55555555 & 0x7FFFFFFF);
        expect(view.arr.get(1)).toBe(0x2AAAAAAA & 0x7FFFFFFF);
        expect(view.arr.get(2)).toBe(0x7FFFFFFF);

        expect(readUint32LE(buffer, 0)).toBe(0x55555555);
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
        expect(packer.struct.fields.data.firstBucketCount).toBe(0);
        expect(packer.struct.fields.data.firstBucketPadding).toBe(0);
        expect(packer.struct.fields.data.getElementOffset(0)).toBe(16);
        expect(packer.struct.fields.data.getElementOffset(1)).toBe(24);
        expect(packer.struct.fields.data.getElementOffset(2)).toBe(32);
        expect(packer.struct.fields.data.getElementOffset(3)).toBe(40);
        expect(packer.struct.fields.data.getElementOffset(4)).toBe(72);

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
        // Bucket 1: (0xCC << 24) | (0xDD << 16) = 0xCCDD0000
        expect(readUint32LE(buffer, 4)).toBe(0xCCDD0000);
        // Bucket 2: (0xEE << 16) = 0x00EE0000
        expect(readUint32LE(buffer, 8)).toBe(0x00EE0000);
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

    it("verifies unaligned array with non-divisor element size shifts to next bucket boundary", () => {
        const schema = new Struct({
            prefix: new Bit(12),
            data: new ArrayType(new Bit(10), 3)
        });

        expect(schema.fields.prefix.offset).toBe(0);
        expect(schema.fields.data.offset).toBe(12);
        expect(schema.fields.data.firstBucketCount).toBe(0);
        expect(schema.fields.data.leftOverInBucket).toBe(22);

        const { view, buffer } = createDataViewPacker(schema, true, true);

        view.prefix = 0x123;
        view.data.set(0, 0x2AA);
        view.data.set(1, 0x155);
        view.data.set(2, 0x3FF);

        expect(view.prefix).toBe(0x123);
        expect(view.data.get(0)).toBe(0x2AA);
        expect(view.data.get(1)).toBe(0x155);
        expect(view.data.get(2)).toBe(0x3FF);

        expect(readUint32LE(buffer, 0)).toBe(0x123AA955);
        expect(readUint32LE(buffer, 4)).toBe(0xFFC00000);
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

    it("measures raw CPU throughput: DataViewPacker vs Uint32Packer (1,000,000 get/set cycles)", () => {
        const dvSchema = new Struct({
            id: new Bit(10),
            flags: new Bit(6),
            health: new Uint16(),
            pos: new Float32()
        });

        const u32Schema = dvSchema.clone();

        const { view: dvView } = createDataViewPacker(dvSchema);
        const { view: u32View } = createUint32Packer(u32Schema);

        // Warm up V8 JIT for DataViewPacker
        let dvSink = 0;
        for (let i = 0; i < 50_000; i++) {
            dvView.id = i & 1023;
            dvView.flags = i & 63;
            dvView.health = i & 65535;
            dvView.pos = i * 0.1;
            dvSink = (dvSink + dvView.id + dvView.flags + dvView.health + (dvView.pos | 0)) | 0;
        }

        const N = 1_000_000;
        const dvStart = performance.now();
        for (let i = 0; i < N; i++) {
            dvView.id = i;
            dvView.flags = i;
            dvView.health = i;
            dvView.pos = 3.14;
            dvSink = (dvSink + dvView.id + dvView.flags + dvView.health + (dvView.pos | 0)) | 0;
        }
        const dvElapsed = performance.now() - dvStart;

        // Warm up V8 JIT for Uint32Packer
        let u32Sink = 0;
        for (let i = 0; i < 50_000; i++) {
            u32View.id = i & 1023;
            u32View.flags = i & 63;
            u32View.health = i & 65535;
            u32View.pos = i * 0.1;
            u32Sink = (u32Sink + u32View.id + u32View.flags + u32View.health + (u32View.pos | 0)) | 0;
        }

        const u32Start = performance.now();
        for (let i = 0; i < N; i++) {
            u32View.id = i;
            u32View.flags = i;
            u32View.health = i;
            u32View.pos = 3.14;
            u32Sink = (u32Sink + u32View.id + u32View.flags + u32View.health + (u32View.pos | 0)) | 0;
        }
        const u32Elapsed = performance.now() - u32Start;

        console.log(`\n  ⚡ [DataViewPacker] 1,000,000 cycles (8M ops): ${dvElapsed.toFixed(2)} ms (${((N * 8) / (dvElapsed / 1000) / 1_000_000).toFixed(2)}M ops/sec)`);
        console.log(`  ⚡ [Uint32Packer]   1,000,000 cycles (8M ops): ${u32Elapsed.toFixed(2)} ms (${((N * 8) / (u32Elapsed / 1000) / 1_000_000).toFixed(2)}M ops/sec)`);
        console.log(`  ⚡ Speedup: ${(dvElapsed / u32Elapsed).toFixed(2)}x faster\n`);

        expect(u32Sink).toBe(dvSink);
        expect(dvElapsed).toBeGreaterThan(0);
        expect(u32Elapsed).toBeGreaterThan(0);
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
});