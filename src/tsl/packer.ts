import { add, uint, uintBitsToFloat, unpackHalf2x16 } from "three/tsl";
import type { Node } from "three/webgpu";
import { InferTSLType } from "../inference";
import { Bit, Float16, Float32, SignedBit } from "../types/bit";
import { Struct } from "../types/struct";
import { ArrayType, DataType, DataTypeKind } from "../types/type";
import { extractBits } from "./extract-bits";
import { StorageLayout, TSLStorageAccessor } from "./storage";
import { createTSLStructView, NumberNode } from "./view";

export class TSLPacker<T extends Struct<Record<string, DataType>> = Struct<Record<string, DataType>>> {
    public view: InferTSLType<T>;
    public accessor: TSLStorageAccessor;
    public packMsbFirst: boolean;

    constructor(
        public struct: T,
        accessor?: TSLStorageAccessor,
        packMsbFirst = false,
    ) {
        this.packMsbFirst = packMsbFirst;
        this.accessor = accessor ?? TSLStorageAccessor.fromStruct(struct);

        const ViewClass = createTSLStructView(this.struct);
        this.view = new ViewClass(this, 0);
    }

    setNode(node: Node): this {
        this.accessor.setNode(node);
        return this;
    }

    getBucket(bucketIndex: NumberNode): Node {
        return this.accessor.getBucket(bucketIndex);
    }

    getStorageBufferType(): StorageLayout {
        return this.accessor.getStorageBufferType();
    }

    getArrayElementOffset(array: ArrayType, index: NumberNode): NumberNode {
        const elemSize = array.elementType.SIZE;
        const { firstBucketCount, leftOverInBucket, elementsPerBucket } = array;

        if (typeof index === "number") {
            const alignedIndex = index - firstBucketCount;
            return alignedIndex * elemSize + Math.floor(alignedIndex / elementsPerBucket) * leftOverInBucket;
        }

        const numIndex = index;
        const alignedIndex = firstBucketCount > 0 ? numIndex.sub(firstBucketCount) : index;
        const isPowerOfTwo = (elemSize & (elemSize - 1)) === 0 && elemSize > 0;

        let offsetInElements: NumberNode;
        if (elemSize === 1) {
            offsetInElements = alignedIndex;
        } else if (isPowerOfTwo) {
            offsetInElements = alignedIndex.shiftLeft(Math.log2(elemSize));
        } else {
            offsetInElements = alignedIndex.mul(elemSize);
        }

        const bucketPadding: NumberNode =
            leftOverInBucket > 0
                ? alignedIndex.div(elementsPerBucket).mul(leftOverInBucket)
                : 0;

        return bucketPadding !== 0
            ? add(offsetInElements, bucketPadding)
            : offsetInElements;
    }

    get(type: DataType, offset: NumberNode): Node {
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
        let bucketIndex: NumberNode;
        let offsetInBucket: NumberNode;

        if (typeof offset === "number") {
            bucketIndex = offset >> 5;
            offsetInBucket = offset & 31;
        } else {
            bucketIndex = offset.shiftRight(5);
            offsetInBucket = offset.bitAnd(31);
        }

        const data = this.accessor.getBucket(bucketIndex);

        let shift: NumberNode;
        if (this.packMsbFirst) {
            if (typeof offsetInBucket === "number") {
                shift = 32 - offsetInBucket - SIZE;
            } else {
                shift = uint(32 - SIZE).sub(offsetInBucket);
            }
        } else {
            shift = offsetInBucket;
        }

        return { data, shift };
    }

    getBit(ui: Bit, offset: NumberNode): Node<"uint"> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        return extractBits(data, shift, ui.SIZE, false) as unknown as Node<"uint">;
    }

    getSignedBit(ui: SignedBit, offset: NumberNode): Node<"int"> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        return extractBits(data, shift, ui.SIZE, true) as unknown as Node<"int">;
    }

    getFloat16(ui: Float16, offset: NumberNode): Node<"float"> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        const bits = extractBits(data, shift, ui.SIZE, false);
        return (unpackHalf2x16(bits) as unknown as Node<"vec2">).x;
    }

    getFloat32(ui: Float32, offset: NumberNode): Node<"float"> {
        const { data, shift } = this.getBucketAndShift(ui, offset);
        const bits = extractBits(data, shift, ui.SIZE, false);
        return uintBitsToFloat(bits) as unknown as Node<"float">;
    }
}
