import { uvec4 } from "three/tsl";
import { describe, expect, it } from "vitest";
import {
    ArrayType,
    Bit,
    Float16,
    Struct,
    TSLPacker,
    TSLStorageAccessor,
    Uint16,
    Uint32,
} from "../src";

describe("TSLPacker Vector Storage Abstraction & Word-Level Component Mapping", () => {
    // 16 bytes = 128 bits = 4 words
    const QuadStruct = new Struct({
        // Bucket 0 (bits 0..31):
        x: new Bit(4),
        y: new Bit(4),
        z: new Bit(4),
        normal: new Bit(3),
        flags: new Bit(17),
        // Bucket 1 (bits 32..63):
        geometry_id: new Uint16(),
        texture_id: new Uint16(),
        // Bucket 2 (bits 64..95):
        uv_packed: new Uint32(),
        // Bucket 3 (bits 96..127):
        tint: new Uint32(),
    });

    const getNodeValue = (n: any) => n?.node?.value ?? n?.value;

    const createMockVectorNode = () => {
        const xNode = { isNode: true, name: "quad.x" };
        const yNode = { isNode: true, name: "quad.y" };
        const zNode = { isNode: true, name: "quad.z" };
        const wNode = { isNode: true, name: "quad.w" };
        const components = [xNode, yNode, zNode, wNode];
        const vecNode: any = {
            isNode: true,
            element: (idx: number) => components[idx],
            x: xNode,
            y: yNode,
            z: zNode,
            w: wNode,
            toConstCalled: 0,
            toConst: function () {
                this.toConstCalled++;
                return this;
            },
        };
        const structNode: any = {
            isNode: true,
            get: (field: string) => (field === "data" ? vecNode : undefined),
        };
        return { structNode, vecNode, xNode, yNode, zNode, wNode };
    };

    it("accepts TSLStorageAccessor with layout 'uvec4' and binds node via .setNode", () => {
        const { structNode, xNode, yNode, zNode, wNode } = createMockVectorNode();

        const packer = new TSLPacker(QuadStruct, new TSLStorageAccessor("uvec4"), true);
        packer.setNode(structNode);
        const view = packer.view;

        expect(packer.accessor.isVector).toBe(true);
        expect(packer.accessor.vectorWidth).toBe(4);
        expect(packer.accessor.isArray).toBe(false);

        // Bucket 0 fields -> xNode
        // Bucket 0 fields -> component 0 (x)
        const xField: any = view.x;
        expect(xField.valNode).toBe(xNode);
        expect(getNodeValue(xField.offsetNode)).toBe(28); // 32 - 0 - 4
        expect(getNodeValue(xField.countNode)).toBe(4);

        const yField: any = view.y;
        expect(yField.valNode).toBe(xNode);
        expect(getNodeValue(yField.offsetNode)).toBe(24); // 32 - 4 - 4
        expect(getNodeValue(yField.countNode)).toBe(4);

        const normalField: any = view.normal;
        expect(normalField.valNode).toBe(xNode);
        expect(getNodeValue(normalField.offsetNode)).toBe(17); // 32 - 12 - 3
        expect(getNodeValue(normalField.countNode)).toBe(3);

        // Bucket 1 fields -> yNode
        // Bucket 1 fields -> component 1 (y)
        const geomField: any = view.geometry_id;
        expect(geomField.valNode).toBe(yNode);
        expect(getNodeValue(geomField.offsetNode)).toBe(16); // 32 - 0 - 16
        expect(getNodeValue(geomField.countNode)).toBe(16);

        const texField: any = view.texture_id;
        expect(texField.valNode).toBe(yNode);
        expect(getNodeValue(texField.offsetNode)).toBe(0); // 32 - 16 - 16
        expect(getNodeValue(texField.countNode)).toBe(16);

        // Bucket 2 -> zNode
        // Bucket 2 -> component 2 (z)
        const uvField: any = view.uv_packed;
        expect(uvField.valNode).toBe(zNode);
        expect(getNodeValue(uvField.offsetNode)).toBe(0);

        // Bucket 3 -> wNode
        // Bucket 3 -> component 3 (w)
        const tintField: any = view.tint;
        expect(tintField.valNode).toBe(wNode);
        expect(getNodeValue(tintField.offsetNode)).toBe(0);
    });

    it("verifies register caching shares vector and word components across fields in the same bucket", () => {
        const { structNode, xNode } = createMockVectorNode();
        const packer = new TSLPacker(QuadStruct, new TSLStorageAccessor("uvec4"), true);
        packer.setNode(structNode);
        const view = packer.view;

        // Access multiple fields in bucket 0
        const _1 = view.x;
        const _2 = view.y;
        const _3 = view.z;
        const _4 = view.normal;

        // All fields from bucket 0 must share the exact same word/component instance
        expect((_1 as any).valNode).toBe(xNode);
        expect((_2 as any).valNode).toBe(xNode);
        expect((_3 as any).valNode).toBe(xNode);
        expect((_4 as any).valNode).toBe(xNode);
    });

    it("supports layout 'array<uvec4, 3>' for 12-word CubeStruct via .setNode", () => {
        // 12 words = 48 bytes = 384 bits = 3 vec4s
        const CubeStruct = new Struct({
            // Vector 0: buckets 0..3
            v0_a: new Uint32(),
            v0_b: new Uint32(),
            v0_c: new Uint32(),
            v0_d: new Uint32(),
            // Vector 1: buckets 4..7
            v1_a: new Uint32(),
            v1_b: new Uint32(),
            v1_c: new Uint32(),
            v1_d: new Uint32(),
            // Vector 2: buckets 8..11
            v2_a: new Uint32(),
            v2_b: new Uint32(),
            v2_c: new Uint32(),
            v2_d: new Uint32(),
        });

        const createVecMock = (prefix: string) => {
            const x = { isNode: true, name: `${prefix}.x` };
            const y = { isNode: true, name: `${prefix}.y` };
            const z = { isNode: true, name: `${prefix}.z` };
            const w = { isNode: true, name: `${prefix}.w` };
            const comps = [x, y, z, w];
            return {
                isNode: true,
                x,
                y,
                z,
                w,
                element: (i: number) => comps[i],
                toConst: function () {
                    return this;
                },
            };
        };
        const v0 = createVecMock("v0");
        const v1 = createVecMock("v1");
        const v2 = createVecMock("v2");

        const mockCubeNode: any = {
            isNode: true,
            element: (idx: number) => [v0, v1, v2][idx],
        };
        const structNode: any = {
            isNode: true,
            get: (field: string) => (field === "data" ? mockCubeNode : undefined),
        };

        const packerArray = new TSLPacker(CubeStruct, new TSLStorageAccessor("array<uvec4, 3>"), true);
        packerArray.setNode(structNode);
        const viewArray = packerArray.view;

        expect((viewArray.v0_a as any).valNode).toBe(v0.x);
        expect((viewArray.v0_d as any).valNode).toBe(v0.w);
        expect((viewArray.v1_a as any).valNode).toBe(v1.x);
        expect((viewArray.v1_d as any).valNode).toBe(v1.w);
        expect((viewArray.v2_a as any).valNode).toBe(v2.x);
        expect((viewArray.v2_d as any).valNode).toBe(v2.w);
    });

    it("verifies toTSLStruct returns a struct with correct data field layout", () => {
        const accessorSingle = new TSLStorageAccessor("uvec4");
        const tslStructSingle = accessorSingle.toTSLStruct("QuadBuffer");

        expect(tslStructSingle).toBeDefined();
        expect(tslStructSingle.isStructTypeNode).toBe(true);
        expect(tslStructSingle.membersLayout).toEqual([
            { name: "data", type: "uvec4", atomic: false },
        ]);

        const accessorArray = new TSLStorageAccessor("array<uvec4, 3>");
        const tslStructArray = accessorArray.toTSLStruct("CubeBuffer");
        expect(tslStructArray.membersLayout).toEqual([
            { name: "data", type: "array<uvec4, 3>", atomic: false },
        ]);

        const accessorUint = new TSLStorageAccessor("uint");
        const tslStructUint = accessorUint.toTSLStruct("SingleUintBuffer");
        expect(tslStructUint.membersLayout).toEqual([
            { name: "data", type: "uint", atomic: false },
        ]);

        const accessorRawArray = new TSLStorageAccessor("array<uint, 8>");
        const tslStructRawArray = accessorRawArray.toTSLStruct("RawArrayBuffer");
        expect(tslStructRawArray.membersLayout).toEqual([
            { name: "data", type: "array<uint, 8>", atomic: false },
        ]);
    });

    it("verifies dynamic array element offset uses shiftLeft(5) for 32-bit elements", () => {
        const FaceUVStruct = new Struct({
            u: new Bit(8),
            v: new Bit(8),
            w: new Bit(8),
            h: new Bit(8),
        });

        const CubeUVStruct = new Struct({
            flags: new Uint32(),
            uvs: new ArrayType(FaceUVStruct, 6),
        });

        const createdOps: string[] = [];
        const mockIndex: any = {
            isNode: true,
            shiftLeft: (amt: number) => {
                createdOps.push(`shiftLeft(${amt})`);
                return {
                    isNode: true,
                    shiftRight: (s: number) => {
                        createdOps.push(`shiftRight(${s})`);
                        return { isNode: true };
                    },
                    bitAnd: (b: number) => {
                        createdOps.push(`bitAnd(${b})`);
                        return { isNode: true };
                    },
                    add: () => mockIndex,
                };
            },
            mul: (m: number) => {
                createdOps.push(`mul(${m})`);
                return mockIndex;
            },
        };

        const packer = new TSLPacker(CubeUVStruct);
        packer.getArrayElementOffset(CubeUVStruct.fields.uvs, mockIndex);

        expect(createdOps).toContain("shiftLeft(5)");
        expect(createdOps.filter((op) => op.startsWith("mul"))).toHaveLength(0);
    });

    it("verifies setNode updates underlying node and resets word cache", () => {
        const { structNode: struct1, xNode: x1 } = createMockVectorNode();
        const { structNode: struct2, xNode: x2 } = createMockVectorNode();

        const packer = new TSLPacker(QuadStruct, new TSLStorageAccessor("uvec4"), true);
        packer.setNode(struct1);
        const view = packer.view;

        const field1: any = view.x;
        expect(field1.valNode).toBe(x1);

        packer.setNode(struct2);
        const field2: any = view.x;
        expect(field2.valNode).toBe(x2);
    });

    it("works with real Three.js TSL uvec4 node wrapped in struct", () => {
        const realQuadNode = uvec4(0x12345678, 0x9abcdef0, 0x0000ffff, 0x11223344);
        const structNode: any = {
            isNode: true,
            get: (field: string) => (field === "data" ? realQuadNode : undefined),
        };

        const packer = new TSLPacker(QuadStruct, new TSLStorageAccessor("uvec4"), true);
        packer.setNode(structNode);
        const view = packer.view;

        expect(view.x).toBeDefined();
        expect(view.y).toBeDefined();
        expect(view.z).toBeDefined();
        expect(view.normal).toBeDefined();
        expect(view.geometry_id).toBeDefined();
        expect(view.texture_id).toBeDefined();
        expect(view.uv_packed).toBeDefined();
        expect(view.tint).toBeDefined();
    });

    it("supports uvec2 and uvec3 layouts via .setNode", () => {
        const Vec2Struct = new Struct({
            a: new Uint32(),
            b: new Uint32(),
        });
        const mockVec2: any = {
            isNode: true,
            x: { name: "v2.x" },
            y: { name: "v2.y" },
            element: (i: number) => (i === 0 ? mockVec2.x : mockVec2.y),
            toConst: () => mockVec2,
        };
        const packer2 = new TSLPacker(Vec2Struct, new TSLStorageAccessor("uvec2"), true);
        packer2.setNode({ isNode: true, get: () => mockVec2 } as any);

        expect(packer2.accessor.isVector).toBe(true);
        expect(packer2.accessor.vectorWidth).toBe(2);
        expect((packer2.view.a as any).valNode).toBe(mockVec2.x);
        expect((packer2.view.b as any).valNode).toBe(mockVec2.y);

        const Vec3Struct = new Struct({
            a: new Uint32(),
            b: new Uint32(),
            c: new Uint32(),
        });
        const mockVec3: any = {
            isNode: true,
            x: { name: "v3.x" },
            y: { name: "v3.y" },
            z: { name: "v3.z" },
            element: (i: number) => [mockVec3.x, mockVec3.y, mockVec3.z][i],
            toConst: () => mockVec3,
        };
        const packer3 = new TSLPacker(Vec3Struct, new TSLStorageAccessor("uvec3"), true);
        packer3.setNode({ isNode: true, get: () => mockVec3 } as any);

        expect(packer3.accessor.isVector).toBe(true);
        expect(packer3.accessor.vectorWidth).toBe(3);
        expect((packer3.view.a as any).valNode).toBe(mockVec3.x);
        expect((packer3.view.b as any).valNode).toBe(mockVec3.y);
        expect((packer3.view.c as any).valNode).toBe(mockVec3.z);
    });

    it("verifies default layout from struct is uvec4", () => {
        const packer = new TSLPacker(QuadStruct);
        expect(packer.accessor.isVector).toBe(true);
        expect(packer.accessor.vectorWidth).toBe(4);
        expect(packer.accessor.isArray).toBe(false);
    });

    it("supports Float16 fields with vector storage", () => {
        const DualF16Struct = new Struct({
            h1: new Float16(),
            h2: new Float16(),
        });

        const mockNode: any = {
            isNode: true,
            x: { isNode: true, name: "bucket0" },
            y: { isNode: true, name: "bucket1" },
            z: { isNode: true, name: "bucket2" },
            w: { isNode: true, name: "bucket3" },
            element: (i: number) => [mockNode.x, mockNode.y, mockNode.z, mockNode.w][i],
            toConst: () => mockNode,
        };
        const structNode: any = {
            isNode: true,
            get: (field: string) => (field === "data" ? mockNode : undefined),
        };

        const packer = new TSLPacker(DualF16Struct, new TSLStorageAccessor("uvec4"), true);
        packer.setNode(structNode);
        const nodeH1 = packer.view.h1;
        const nodeH2 = packer.view.h2;

        expect(nodeH1).toBeDefined();
        expect(nodeH2).toBeDefined();
    });

    it("verifies dynamic bucket access on vector storage uses bracket subscripting", () => {
        const CubeStruct = new Struct({
            v0: new Uint32(),
            v1: new Uint32(),
            v2: new Uint32(),
            v3: new Uint32(),
        });

        const ops: string[] = [];
        const mockDynamicIndex: any = {
            isNode: true,
            shiftRight: (amt: number) => {
                ops.push(`shiftRight(${amt})`);
                return mockDynamicIndex;
            },
            bitAnd: (mask: number) => {
                ops.push(`bitAnd(${mask})`);
                return mockDynamicIndex;
            },
        };

        const mockBuffer: any = {
            isNode: true,
            element: (vIdx: any) => {
                ops.push("buffer.element");
                return {
                    isNode: true,
                    element: (cIdx: any) => {
                        ops.push("vector.element");
                        return { isNode: true };
                    },
                };
            },
        };

        const packer = new TSLPacker(CubeStruct, new TSLStorageAccessor("array<uvec4, 2>"), true);
        packer.setNode({ isNode: true, get: () => mockBuffer } as any);
        packer.getBucket(mockDynamicIndex);

        // Vector index: index >> 2
        expect(ops).toContain("shiftRight(2)");
        // Component index: index & 3
        expect(ops).toContain("bitAnd(3)");
        // Buffer element: buffer[vIdx]
        expect(ops).toContain("buffer.element");
        // Vector element: vector[cIdx]
        expect(ops).toContain("vector.element");
    });

    it("supports pure uint array mode when useArray is true in fromStruct", () => {
        const accessor = TSLStorageAccessor.fromStruct(QuadStruct, true);
        expect(accessor.usesArray).toBe(true);
        expect(accessor.isArray).toBe(true);
        expect(accessor.isVector).toBe(false);
    });

    it("disallows array<uvec3, N> due to WGSL alignment requirements", () => {
        expect(() => new TSLStorageAccessor("array<uvec3, 2>" as any)).toThrow(
            /Arrays of uvec3 are not supported/
        );
    });

    it("caches dataNode access so get('data') is called only once", () => {
        let getDataCalled = 0;
        const mockVec = {
            isNode: true,
            element: () => ({ isNode: true }),
        };
        const mockStructNode = {
            isNode: true,
            get: (field: string) => {
                if (field === "data") {
                    getDataCalled++;
                    return mockVec;
                }
                return undefined;
            },
        };

        const packer = new TSLPacker(QuadStruct, new TSLStorageAccessor("uvec4"), true);
        packer.setNode(mockStructNode as any);

        // Access multiple fields across different buckets
        const _a = packer.view.x;
        const _b = packer.view.y;
        const _c = packer.view.geometry_id;
        const _d = packer.view.tint;

        // get("data") should only be called once because dataNode is cached
        expect(getDataCalled).toBe(1);
    });
});

