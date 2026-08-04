import { InferCPUType } from "../inference.js";
import { Struct } from "../types/struct.js";
import { ArrayType, DataType } from "../types/type.js";


export class DataViewPacker<T extends Struct<any> = Struct<any>>{
    public dataView!: DataView;
    public byteOffset: number = 0;
    public view: InferCPUType<T>;
    public struct: T;

    constructor(struct: T, public packMsbFirst = true, public littleEndian = false) {
        this.struct = struct.clone();
        this.view = this.structProxy(this.struct, 0) as any;
    }

    setBuffer(buffer?: ArrayBuffer, byteOffset = 0) {
        buffer ??= new ArrayBuffer(Math.ceil(this.struct.SIZE / 32) * 4);

        this.dataView = new DataView(buffer, byteOffset);
        this.byteOffset = byteOffset;

        return buffer;
    }

    private createProxy(type: DataType, offset: number) {
        if (type instanceof Struct) {
            return this.structProxy(type, offset);
        } else if (type instanceof ArrayType) {
            return this.arrayProxy(type, offset);
        }
    }

    private structProxy(struct: Struct, offset: number): Record<string, any> {
        return new Proxy({}, {
            get: (_, prop: string) => {
                const field = struct.fields[prop];
                if (!field) return undefined;

                const relativeOffset = field.offset - struct.offset;
                const newOffset = offset + relativeOffset;
                const proxy = this.createProxy(field, newOffset);
                if (proxy) return proxy;

                return this.getUint(field, newOffset);
            },
            set: (_, prop: string, value: number) => {
                const field = struct.fields[prop];
                if (!field) return false;

                const relativeOffset = field.offset - struct.offset;
                const newOffset = offset + relativeOffset;
                this.setUint(field, newOffset, value);
                return true;
            }
        });
    }

    private arrayProxy(array: ArrayType, offset: number) {
        
        return new Proxy([], {
            get: (target, prop) => {
                if (prop === "length") return array.length;

                const index = Number(prop);
                if (isNaN(index)) return (target as any)[prop];

                const newOffset = offset + this.getArrayElementRelativeOffset(array, index);
                const elemType = array.elementType;
                const proxy = this.createProxy(elemType, newOffset);
                if (proxy) return proxy;

                return this.getUint(elemType, newOffset);
            },
            set: (target, prop, value: number) => {
                const index = Number(prop);
                if (isNaN(index)) return false;

                const newOffset = offset + this.getArrayElementRelativeOffset(array, index);
                const elemType = array.elementType;

                this.setUint(elemType, newOffset, value);
                return true;
            }
        });
    }

    getArrayElementRelativeOffset(array: ArrayType, index: number) {
        const elemSize = array.elementType.SIZE;
        const elementsPerBucket = array.elementsPerBucket;
        const leftOverInBucket = array.leftOverInBucket;
        const firstBucketCount = array.firstBucketCount;
        const alignedIndex = index - firstBucketCount;

        return (alignedIndex * elemSize) + Math.floor(alignedIndex / elementsPerBucket) * leftOverInBucket;
    }

    getUint(ui: DataType, offset: number): number {
        const SIZE = ui.SIZE;
        const offsetInBucket = offset & 31;
        const bucketByteAddress = this.byteOffset + (offset >> 5) * 4;
        const mask = SIZE === 32 ? 0xFFFFFFFF : (1 << SIZE) - 1;

        const data = this.dataView.getUint32(bucketByteAddress, this.littleEndian);
        const shift = this.packMsbFirst ? 32 - offsetInBucket - SIZE : offsetInBucket;
        const shiftedData = data >>> shift;

        return (shiftedData & mask) >>> 0;
    }

    setUint(ui: DataType, offset: number, value: number): void {
        const SIZE = ui.SIZE;
        const offsetInBucket = offset & 31;
        const bucketByteAddress = this.byteOffset + (offset >> 5) * 4;
        const mask = SIZE === 32 ? 0xFFFFFFFF : (1 << SIZE) - 1;

        const data = this.dataView.getUint32(bucketByteAddress, this.littleEndian);
        const shift = this.packMsbFirst ? 32 - offsetInBucket - SIZE : offsetInBucket;
        const newBucketData = ((data & ~(mask << shift)) | ((value & mask) << shift)) >>> 0;

        this.dataView.setUint32(bucketByteAddress, newBucketData, this.littleEndian);
    }
}
