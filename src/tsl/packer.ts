import { uintBitsToFloat, unpackHalf2x16 } from "three/tsl";
import type { ArrayNode, Node } from "three/webgpu";
import { InferTSLType } from "../inference";
import { extractBits } from "../nodes/ExtractBitsNode";
import { Bit, Float16, Float32, SignedBit } from "../types/bit";
import { Struct } from "../types/struct";
import { ArrayType, DataType, DataTypeKind } from "../types/type";
import { createTSLStructView, NumberNode } from "./view";

export class TSLPacker<T extends Struct<any> = Struct<any>> {
    public view: InferTSLType<T>;

    constructor(
        public struct: T,
        public node: ArrayNode<any> | Node<any> | any,
        public packMsbFirst = true
    ) {
        const ViewClass = createTSLStructView(this.struct);
        this.view = new ViewClass(this, 0) as any;
    }

    setNode(node: ArrayNode<any> | Node<any> | any): this {
        this.node = node;
        return this;
    }

    getArrayElementOffset(array: ArrayType, index: NumberNode): NumberNode {
        const elemSize = array.elementType.SIZE;
        const { firstBucketCount, leftOverInBucket, elementsPerBucket } = array;

        if (typeof index === "number") {
            const alignedIndex = index - firstBucketCount;
            return (alignedIndex * elemSize) + Math.floor(alignedIndex / elementsPerBucket) * leftOverInBucket;
        }

        const alignedIndex = firstBucketCount > 0 ? index.sub(firstBucketCount) : index;
        const offsetInElements = elemSize === 1 ? alignedIndex : (alignedIndex as any).mul(elemSize);
        const bucketPadding = leftOverInBucket > 0 ? (alignedIndex as any).div(elementsPerBucket).mul(leftOverInBucket) : 0;
        return bucketPadding !== 0 ? (offsetInElements as any).add(bucketPadding) : offsetInElements;
    }

    get(type: DataType, offset: NumberNode): Node<any> {
        const kind = type.getKind();
        switch (kind) {
            case DataTypeKind.Bit:
                return this.getBit(type as Bit, offset);
            case DataTypeKind.SignedBit:
                return this.getSignedBit(type as SignedBit, offset);
            case DataTypeKind.Float16:
                return this.getFloat16(type as Float16, offset);
            case DataTypeKind.Float32:
                return this.getFloat32(type as Float32, offset);
            default:
                throw new Error(`Unsupported TSL type: ${kind}`);
        }
    }

    private getBucketAndShift(ui: DataType, offset: NumberNode) {
        const SIZE = ui.SIZE;
        let bucketIndex: any;
        let offsetInBucket: any;

        if (typeof offset === "number") {
            bucketIndex = offset >> 5;
            offsetInBucket = offset & 31;
        } else {
            bucketIndex = offset.div(32);
            offsetInBucket = offset.bitAnd(31);
        }

        const data = this.node.element(bucketIndex);

        let shift: any;
        if (this.packMsbFirst) {
            if (typeof offsetInBucket === "number") {
                shift = 32 - offsetInBucket - SIZE;
            } else {
                shift = (offsetInBucket as any).sub(32 - SIZE).mul(-1);
            }
        } else {
            shift = offsetInBucket;
        }

        return { data, shift };
    }

    getBit(ui: Bit, offset: NumberNode): Node<"uint"> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        return extractBits(data, shift, ui.SIZE, false) as any;
    }

    getSignedBit(ui: SignedBit, offset: NumberNode): Node<"int"> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        return extractBits(data, shift, ui.SIZE, true) as any;
    }

    getFloat16(ui: Float16, offset: NumberNode): Node<"float"> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        const bits = extractBits(data, shift, ui.SIZE, false);
        return (unpackHalf2x16(bits) as any).x;
    }

    getFloat32(ui: Float32, offset: NumberNode): Node<"float"> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        const bits = extractBits(data, shift, ui.SIZE, false);
        return uintBitsToFloat(bits) as any;
    }
}
