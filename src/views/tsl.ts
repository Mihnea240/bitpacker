import { uintBitsToFloat, unpackHalf2x16 } from "three/tsl";
import { ArrayNode } from "three/webgpu";
import { InferTSLType } from "../inference.js";
import { extractBits } from "../nodes/ExtractBitsNode.js";
import { Bit, Float16, Float32, SignedBit } from "../types/bit.js";
import { Struct } from "../types/struct.js";
import { ArrayType, DataType } from "../types/type.js";

import type Node from "three/src/nodes/core/Node.js";

export class TSLPacker<T extends Struct<any> = Struct<any>> {
    public node: any;
    public view: InferTSLType<T>;
    public struct: T;
    public packMsbFirst: boolean;

    constructor(struct: T, node: ArrayNode<"uint">, packMsbFirst = true) {
        this.struct = struct.clone();
        this.node = node;
        this.packMsbFirst = packMsbFirst;
        this.view = this.structProxy(this.struct, 0) as any;
    }

    setNode(node: ArrayNode<"uint">) {
        this.node = node;
        return this;
    }

    createProxy(type: DataType, offset: Node<"uint"> | number) {
        const kind = type.getKind();
        if (kind === 'struct') {
            return this.structProxy(type as Struct, offset);
        } else if (kind === 'array') {
            return this.arrayProxy(type as ArrayType, offset);
        }
    }

    structProxy(struct: Struct, offset: Node<"uint"> | number): Record<string, any> {
        const cache: Record<string, any> = {};
        return new Proxy({}, {
            get: (_, prop: string) => {
                const field = struct.fields[prop];
                if (!field) return undefined;

                if (prop in cache) return cache[prop];

                const relativeOffset = field.offset - struct.offset;
                const newOffset = this.add(offset, relativeOffset);
                const proxy = this.createProxy(field, newOffset);
                if (proxy) {
                    cache[prop] = proxy;
                    return proxy;
                }

                const val = this.get(field, newOffset);
                cache[prop] = val;
                return val;
            }
        });
    }

    arrayProxy(array: ArrayType, offset: Node<"uint"> | number): Record<string, any> {
        const staticCache: Record<number, any> = {};
        const dynamicCache = new Map<any, any>();

        return new Proxy([], {
            get: (target, prop) => {
                if (prop === "length") return array.length;
                if (prop === "element") {
                    return (index: number | Node<"uint">) => {
                        const isNumber = typeof index === "number";
                        if (isNumber) {
                            if (index in staticCache) return staticCache[index];
                        } else {
                            if (dynamicCache.has(index)) return dynamicCache.get(index);
                        }

                        const elemOffset = this.getArrayElementRelativeOffset(array, index);
                        const newOffset = this.add(offset, elemOffset);
                        const proxy = this.createProxy(array.elementType, newOffset);
                        const result = proxy || this.get(array.elementType, newOffset);

                        if (isNumber) {
                            staticCache[index] = result;
                        } else {
                            dynamicCache.set(index, result);
                        }

                        return result;
                    };
                }

                const index = Number(prop);
                if (isNaN(index)) return (target as any)[prop];

                if (index in staticCache) return staticCache[index];

                const elemOffset = this.getArrayElementRelativeOffset(array, index);
                const newOffset = this.add(offset, elemOffset);
                const proxy = this.createProxy(array.elementType, newOffset);
                const result = proxy || this.get(array.elementType, newOffset);

                staticCache[index] = result;
                return result;
            }
        });
    }

    getArrayElementRelativeOffset(array: ArrayType, index: number | Node<"uint">): Node<"uint"> | number {
        const elemSize = array.elementType.SIZE;
        const{ firstBucketCount, leftOverInBucket, elementsPerBucket } = array; 

        if (typeof index === "number") {
            const alignedIndex = index - firstBucketCount;
            return (alignedIndex * elemSize) + Math.floor(alignedIndex / elementsPerBucket) * leftOverInBucket;
        }

        // TSL node operations
        index = index.sub(firstBucketCount);
        const term1 = index.mul(elemSize);
        const term2 = index.div(elementsPerBucket).mul(leftOverInBucket);
        return term1.add(term2);
    }

    get(type: DataType, offset: Node<"uint"> | number): Node<any> {
        const kind = type.getKind();
        switch (kind) {
            case 'bit':
                return this.getBit(type as Bit, offset);
            case 'signed-bit':
                return this.getSignedBit(type as SignedBit, offset);
            case 'float16':
                return this.getFloat16(type as Float16, offset);
            case 'float32':
                return this.getFloat32(type as Float32, offset);
            default:
                throw new Error(`Unsupported TSL type: ${kind}`);
        }
    }

    private getBucketAndShift(ui: DataType, offset: Node<"uint"> | number) {
        const SIZE = ui.SIZE;
        let bucketIndex;
        let offsetInBucket;

        if (typeof offset === "number") {
            bucketIndex = offset >> 5;
            offsetInBucket = offset & 31;
        } else {
            bucketIndex = offset.div(32);
            offsetInBucket = offset.bitAnd(31);
        }

        const data = this.node.element(bucketIndex);

        let shift;
        if (this.packMsbFirst) {
            if (typeof offsetInBucket === "number") {
                shift = 32 - offsetInBucket - SIZE;
            } else {
                shift = offsetInBucket.sub(32 - SIZE).mul(-1);
            }
        } else {
            shift = offsetInBucket;
        }

        return { data, shift };
    }

    getBit(ui: Bit, offset: Node<"uint"> | number): Node<any> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        return extractBits(data, shift, ui.SIZE, false);
    }

    getSignedBit(ui: SignedBit, offset: Node<"uint"> | number): Node<any> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        return extractBits(data, shift, ui.SIZE, true);
    }

    getFloat16(ui: Float16, offset: Node<"uint"> | number): Node<any> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        const bits = extractBits(data, shift, ui.SIZE, false);
        return (unpackHalf2x16(bits) as any).x;
    }

    getFloat32(ui: Float32, offset: Node<"uint"> | number): Node<any> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        const bits = extractBits(data, shift, ui.SIZE, false);
        return uintBitsToFloat(bits);
    }

    private add(a: Node<"uint"> | number, b: Node<"uint"> | number): Node<"uint"> | number {
        if (typeof a === "number" && typeof b === "number") {
            return a + b;
        }
        if (a && typeof (a as any).add === "function") {
            return (a as any).add(b);
        }
        if (b && typeof (b as any).add === "function") {
            return (b as any).add(a);
        }
        return (a as number) + (b as number);
    }
}
