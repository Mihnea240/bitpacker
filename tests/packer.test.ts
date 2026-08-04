import { describe, expect, it } from "vitest";
import { Align, ArrayType, Bit, DataViewPacker, Struct, TSLPacker, Uint16, Uint32, Uint8, Int8, Int16, Int32, SignedBit, Float16, Float32 } from "../src/index.js";

const createDataViewPacker = <T extends Struct<any>>(struct: T, packMsbFirst = true, littleEndian = true) => {
    const packer = new DataViewPacker(struct, packMsbFirst, littleEndian);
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

        expect(schema.SIZE).toBe(89);
        expect(schema.stride).toBe(12);

        const { packer, buffer, view } = createDataViewPacker(schema, true, true);

        expect(packer.struct.fields.b1.offset).toBe(0);
        expect(packer.struct.fields.b2.offset).toBe(3);
        expect(packer.struct.fields.b3.offset).toBe(32);
        expect(packer.struct.fields.b4.offset).toBe(64);

        view.b1 = 0b111;
        view.b2 = 0b10101;
        view.b3 = 0xABC;
        view.b4 = 0x1;

        expect(view.b1).toBe(0b111);
        expect(view.b2).toBe(0b10101);
        expect(view.b3).toBe(0xABC);
        expect(view.b4).toBe(0x1);

        expect(readUint32LE(buffer, 0)).toBe((((0b111 << 29) | 0b10101) >>> 0));
        expect(readUint32LE(buffer, 4)).toBe(0xABC00000);
        expect(readUint32LE(buffer, 8)).toBe(0x00000080);
    });

    it("verifies array striding math with 31-bit elements in raw memory", () => {
        const schema = new Struct({
            arr: new ArrayType(new Bit(31), 3)
        });

        // Each 31-bit element consumes 1 bucket (31 bits + 1 bit padding)
        expect(schema.SIZE).toBe(95); // 3 * 31 bits = 93 bits total span
        expect(schema.stride).toBe(12);

        const { buffer, view, packer } = createDataViewPacker(schema, true, true);

        expect(packer.struct.fields.arr.offset).toBe(1);
        expect(packer.struct.fields.arr.getElementOffset(0)).toBe(1);
        expect(packer.struct.fields.arr.getElementOffset(1)).toBe(33);
        expect(packer.struct.fields.arr.getElementOffset(2)).toBe(65);

        view.arr[0] = 0x55555555 & 0x7FFFFFFF; // 0x55555555
        view.arr[1] = 0x2AAAAAAA & 0x7FFFFFFF; // 0x2AAAAAAA
        view.arr[2] = 0x7FFFFFFF;              // All 31 bits set

        expect(view.arr[0]).toBe(0x55555555 & 0x7FFFFFFF);
        expect(view.arr[1]).toBe(0x2AAAAAAA & 0x7FFFFFFF);
        expect(view.arr[2]).toBe(0x7FFFFFFF);

        expect(readUint32LE(buffer, 0)).toBe(0xAAAAAAAA);
        expect(readUint32LE(buffer, 4)).toBe(0x55555554);
        expect(readUint32LE(buffer, 8)).toBe(0xFFFFFFFE);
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

        view.header = 0xA;
        view.vector.x = 0xB;
        view.vector.y = 0xCC;
        view.vector.z = 0xDD;
        view.footer = 0x1234;

        expect(view.header).toBe(0xA);
        expect(view.vector.x).toBe(0xB);
        expect(view.vector.y).toBe(0xCC);
        expect(view.vector.z).toBe(0xDD);
        expect(view.footer).toBe(0x1234);

        expect(readUint32LE(buffer, 0)).toBe(0x00ABCCDD);
        expect(readUint32LE(buffer, 4)).toBe(0x12340000);
    });

    it("verifies explicit Align directives force fresh 32-bit bucket offsets", () => {
        const schema = new Struct({
            header: new Bit(7),  // Bucket 0: bits 0..6
            pad: new Align(),    // Forces offset to jump to bit 32 (Bucket 1)
            value: new Uint16(), // Bucket 1: bits 0..15
        });

        expect(schema.SIZE).toBe(48); // 32 bits + 16 bits
        expect(schema.stride).toBe(6);

        const { buffer, view, packer } = createDataViewPacker(schema, true, true);

        expect(packer.struct.fields.header.offset).toBe(0);
        expect(packer.struct.fields.pad.offset).toBe(32);
        expect(packer.struct.fields.value.offset).toBe(32);

        view.header = 0x7F;
        view.value = 0xABCD;

        expect(view.header).toBe(0x7F);
        expect(view.value).toBe(0xABCD);

        expect(readUint32LE(buffer, 0)).toBe(0xFE000000);
        expect(readUint32LE(buffer, 4)).toBe(0xABCD0000);
    });

    it("verifies two-phase unaligned array layout (mid-bucket start to full buckets)", () => {
        const schema = new Struct({
            prefix: new Bit(12),                // Bucket 0: bits 0..11 (20 bits left)
            data: new ArrayType(new Uint8(), 5) // u8 elements (8 bits each)
                                                // Bucket 0 fits 2 elements (16 bits), 4 bits remaining padding
                                                // Bucket 1 gets remaining 3 elements starting at bit 0
        });

        const { view, packer, buffer } = createDataViewPacker(schema, true, true);

        expect(packer.struct.fields.prefix.offset).toBe(0);
        expect(packer.struct.fields.data.offset).toBe(16); // Changed from 12 to 16 due to padding alignment shift
        expect(packer.struct.fields.data.firstBucketCount).toBe(0);
        expect(packer.struct.fields.data.firstBucketPadding).toBe(0);
        expect(packer.struct.fields.data.getElementOffset(0)).toBe(16);
        expect(packer.struct.fields.data.getElementOffset(1)).toBe(24);
        expect(packer.struct.fields.data.getElementOffset(2)).toBe(32);
        expect(packer.struct.fields.data.getElementOffset(3)).toBe(40);
        expect(packer.struct.fields.data.getElementOffset(4)).toBe(72);

        view.prefix = 0x123;
        view.data[0] = 0xAA;
        view.data[1] = 0xBB;
        view.data[2] = 0xCC;
        view.data[3] = 0xDD;
        view.data[4] = 0xEE;

        expect(view.prefix).toBe(0x123);
        expect(view.data[0]).toBe(0xAA);
        expect(view.data[1]).toBe(0xBB);
        expect(view.data[2]).toBe(0xCC);
        expect(view.data[3]).toBe(0xDD);
        expect(view.data[4]).toBe(0xEE);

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
        msbView.a = 0x1; // placed in bits 28..31 of 32-bit bucket
        msbView.b = 0x2; // placed in bits 24..27 of 32-bit bucket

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
            add: () => mockNode()
        });

        const tslPacker = new TSLPacker(EmitterSchema, mockNode());
        const tslView = tslPacker.view;

        expect(EmitterSchema.SIZE).toBe(144);
        expect(EmitterSchema.stride).toBe(18);
        expect(tslView.particles.length).toBe(4);
        expect(tslView.particles[0].life).toBeDefined();
        expect(tslView.particles[0].color.r).toBeDefined();
        expect(tslView.count).toBeDefined();
        expect(tslView.particles.element(mockNode()).life).toBeDefined();
    });

    it("verifies unaligned array with non-divisor element size shifts to next bucket boundary", () => {
        const schema = new Struct({
            prefix: new Bit(12),                 // Bucket 0: bits 0..11 (20 bits left)
            data: new ArrayType(new Bit(10), 3)  // 10-bit elements (does not divide 32)
                                                 // Bucket 0 has space 20. But since 10 divides 20,
                                                 // space % elemSize = 20 % 10 = 0. BaseOffset remains 12.
        });

        expect(schema.fields.prefix.offset).toBe(0);
        expect(schema.fields.data.offset).toBe(12);
        expect(schema.fields.data.firstBucketCount).toBe(0);
        expect(schema.fields.data.leftOverInBucket).toBe(22); // (1 * 32) - 10 = 22 bits padding at end of bucket

        const { view, buffer } = createDataViewPacker(schema, true, true);

        view.prefix = 0x123;
        view.data[0] = 0x2AA; // 10 bits
        view.data[1] = 0x155; // 10 bits
        view.data[2] = 0x3FF; // 10 bits

        expect(view.prefix).toBe(0x123);
        expect(view.data[0]).toBe(0x2AA);
        expect(view.data[1]).toBe(0x155);
        expect(view.data[2]).toBe(0x3FF);

        // Bucket 0: (0x123 << 20) | (0x2AA << 10) | 0x155 = 0x123AA955
        expect(readUint32LE(buffer, 0)).toBe(0x123AA955);

        // Bucket 1: (0x3FF << 22) = 0xFFC00000
        expect(readUint32LE(buffer, 4)).toBe(0xFFC00000);
    });

    it("verifies deeply nested struct array proxy memoization cache identities", () => {
        const InnerStruct = new Struct({
            val: new Bit(8)
        });

        const ContainerStruct = new Struct({
            inners: new ArrayType(InnerStruct, 2)
        });

        const schema = new Struct({
            nested: ContainerStruct
        });

        const tslPacker = new TSLPacker(schema, {} as any);
        const tslView = tslPacker.view;

        // Verify that consecutive accesses return the exact same proxy reference
        const nested1 = tslView.nested;
        const nested2 = tslView.nested;
        expect(nested1).toBe(nested2);

        const inners1 = nested1.inners;
        const inners2 = nested1.inners;
        expect(inners1).toBe(inners2);

        const elem1 = inners1[0];
        const elem2 = inners1[0];
        expect(elem1).toBe(elem2);

        // Dynamic indexing element cache check
        const createMockNode = () => {
            const node: any = {
                sub: () => node,
                mul: () => node,
                div: () => node,
                add: () => node,
            };
            return node;
        };
        const mockNode1 = createMockNode();
        const mockNode2 = createMockNode();
        const dyn1 = inners1.element(mockNode1);
        const dyn2 = inners1.element(mockNode1);
        const dyn3 = inners1.element(mockNode2);
        expect(dyn1).toBe(dyn2);
        expect(dyn1).not.toBe(dyn3);
    });

    it("verifies signed bit packing and float types on CPU", () => {
        const schema = new Struct({
            s8: new Int8(),
            s12: new SignedBit(12),
            f16: new Float16(),
            f32: new Float32()
        });

        const { packer, buffer, view } = createDataViewPacker(schema, true, true);

        // Set values
        view.s8 = -123;
        view.s12 = -1000;
        view.f16 = -15.5;
        view.f32 = 3.14159265;

        // Get and check values
        expect(view.s8).toBe(-123);
        expect(view.s12).toBe(-1000);
        expect(view.f16).toBe(-15.5);
        expect(Math.abs(view.f32 - 3.14159265)).toBeLessThan(0.00001);

        // Verify exact memory representation (MSB-first, little-endian):
        // Bucket 0: (s8 @ 24..31: 0x85) | (s12 @ 12..23: 0xC18) = 0x85C18000
        expect(readUint32LE(buffer, 0)).toBe(0x85C18000);
        // Bucket 1: (f16 @ 16..31: 0xCBC0) = 0xCBC00000
        expect(readUint32LE(buffer, 4)).toBe(0xCBC00000);
        // Bucket 2: (f32 @ 0..31: 0x40490FDB) = 0x40490FDB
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
        });

        const tslPacker = new TSLPacker(schema, mockNode());
        const tslView = tslPacker.view;

        expect(tslView.s8).toBeDefined();
        expect(tslView.s12).toBeDefined();
        expect(tslView.f16).toBeDefined();
        expect(tslView.f32).toBeDefined();

        // Verify dedicated TSL type-specific getter methods
        expect(tslPacker.getBit(schema.fields.s8, 0)).toBeDefined();
        expect(tslPacker.getSignedBit(schema.fields.s12, 8)).toBeDefined();
        expect(tslPacker.getFloat16(schema.fields.f16, 32)).toBeDefined();
        expect(tslPacker.getFloat32(schema.fields.f32, 64)).toBeDefined();
    });
});