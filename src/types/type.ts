    export const enum DataTypeKind {
        Unknown = 0,
        Struct = 1,
        Array = 2,
        Bit = 3,
        SignedBit = 4,
        Float16 = 5,
        Float32 = 6,
    }

    export class DataType {
        getKind(): DataTypeKind {
            return DataTypeKind.Unknown;
        }
        SIZE: number = 0;
        offset: number = 0;
        mask: number = 0;

        updateOffsets(baseOffset: number) {
            if (32 - (baseOffset & 31) < this.SIZE) {
                baseOffset = (1 + (baseOffset >> 5)) << 5;
            }

            this.offset = baseOffset;
            this.mask = this.SIZE === 32 ? 0xFFFFFFFF : (1 << this.SIZE) - 1;
        }

        /** Stride in bytes required for this field*/
        get stride(): number {
            return Math.ceil(this.SIZE / 8);
        }

        /** Returns true if this field starts on a new bucket */
        get isAligned(): boolean {
            return (this.offset & 31) === 0;
        }

        clone(): this {
            const copy = Object.create(this.constructor.prototype);
            Object.assign(copy, this);
            return copy;
        }
    }

    export class ArrayType<TElem extends DataType = DataType> extends DataType {
        override getKind(): DataTypeKind {
            return DataTypeKind.Array;
        }
        readonly elementType: TElem;
        readonly length: number;

        public firstBucketCount: number = 0;
        public firstBucketPadding: number = 0;
        public elementsPerBucket: number = 0;
        public bucketsPerElement: number = 0;
        public leftOverInBucket: number = 0;

        constructor(elementType: TElem, length: number) {
            super();
            this.elementType = elementType;
            this.length = length;
        }

        updateOffsets(baseOffset: number) {
            const elemSize = this.elementType.SIZE;
            const space = 32 - (baseOffset & 31);

            if (space < elemSize) {
                baseOffset = (1 + (baseOffset >> 5)) << 5;
            } else if (space % elemSize !== 0) {
                baseOffset += space % elemSize;
            }

            this.elementsPerBucket = Math.floor(32 / elemSize) || 1;
            this.bucketsPerElement = Math.ceil(elemSize / 32);
            this.leftOverInBucket = (this.bucketsPerElement * 32) - elemSize;

            this.offset = baseOffset;

            const lastOffset = this.getElementOffset(this.length - 1);
            this.SIZE = lastOffset + elemSize - baseOffset;
            this.mask = 0;
        }

        getElementOffset(index: number) {
            const elemSize = this.elementType.SIZE;
            const { firstBucketCount, leftOverInBucket, elementsPerBucket } = this;
            let offset = this.offset;

            const alignedIndex = index - firstBucketCount;
            return offset + (alignedIndex * elemSize) + Math.floor(alignedIndex / elementsPerBucket) * leftOverInBucket;
        }

        override clone(): this {
            const copy = Object.create(this.constructor.prototype);
            Object.assign(copy, this);
            copy.elementType = this.elementType.clone() as TElem;
            return copy; 
        }
    }