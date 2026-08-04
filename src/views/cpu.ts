import { InferCPUType } from "../inference.js";
import { Bit, Float16, Float32, SignedBit } from "../types/bit.js";
import { Struct } from "../types/struct.js";
import { ArrayType, DataType } from "../types/type.js";

// Float16 Polyfill for older environments (Node < 22 / older browsers)
if (typeof DataView.prototype.getFloat16 !== 'function') {
    (DataView.prototype as any).getFloat16 = function(this: DataView, byteOffset: number, littleEndian?: boolean): number {
        const bits = this.getUint16(byteOffset, littleEndian);
        const exponent = (bits & 0x7c00) >> 10;
        const fraction = bits & 0x03ff;
        const sign = (bits & 0x8000) ? -1 : 1;
        
        if (exponent === 0) {
            return sign * Math.pow(2, -14) * (fraction / 1024);
        } else if (exponent === 31) {
            return fraction ? NaN : sign * Infinity;
        }
        return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
    };
}

if (typeof (DataView.prototype as any).setFloat16 !== 'function') {
    (DataView.prototype as any).setFloat16 = function(this: DataView, byteOffset: number, value: number, littleEndian?: boolean): void {
        const floatView = new Float32Array(1);
        const uint32View = new Uint32Array(floatView.buffer);
        floatView[0] = value;
        const bits = uint32View[0];
        
        const sign = (bits >>> 16) & 0x8000;
        let e = ((bits >>> 23) & 0xff) - 127 + 15;
        let m = bits & 0x007fffff;
        let result = 0;
        
        if (isNaN(value)) {
            result = 0x7e00;
        } else if (value === Infinity) {
            result = sign | 0x7c00;
        } else if (value === -Infinity) {
            result = sign | 0x7c00;
        } else if (e <= 0) {
            if (e >= -10) {
                m = (m | 0x00800000) >> (1 - e);
                result = sign | (m >> 13);
            } else {
                result = sign;
            }
        } else if (e >= 31) {
            result = sign | 0x7c00;
        } else {
            result = sign | (e << 10) | (m >> 13);
        }
        this.setUint16(byteOffset, result, littleEndian);
    };
}

// Shared temporary buffer to cast float/uint bit patterns at zero allocation cost
const tempBuffer = new ArrayBuffer(8);
const tempView = new DataView(tempBuffer);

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
        const kind = type.getKind();
        if (kind === 'struct') {
            return this.structProxy(type as Struct, offset);
        } else if (kind === 'array') {
            return this.arrayProxy(type as ArrayType, offset);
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

                return this.get(field, newOffset);
            },
            set: (_, prop: string, value: number) => {
                const field = struct.fields[prop];
                if (!field) return false;

                const relativeOffset = field.offset - struct.offset;
                const newOffset = offset + relativeOffset;
                this.set(field, newOffset, value);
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

                return this.get(elemType, newOffset);
            },
            set: (target, prop, value: number) => {
                const index = Number(prop);
                if (isNaN(index)) return false;

                const newOffset = offset + this.getArrayElementRelativeOffset(array, index);
                const elemType = array.elementType;

                this.set(elemType, newOffset, value);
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

    get(type: DataType, offset: number): any {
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
                throw new Error(`Unsupported type: ${kind}`);
        }
    }

    set(type: DataType, offset: number, value: any): void {
        const kind = type.getKind();
        switch (kind) {
            case 'bit':
                this.setBit(type as Bit, offset, value);
                break;
            case 'signed-bit':
                this.setSignedBit(type as SignedBit, offset, value);
                break;
            case 'float16':
                this.setFloat16(type as Float16, offset, value);
                break;
            case 'float32':
                this.setFloat32(type as Float32, offset, value);
                break;
            default:
                throw new Error(`Unsupported type: ${kind}`);
        }
    }

    getBit(ui: Bit, offset: number): number {
        return this.getUint(ui, offset);
    }

    setBit(ui: Bit, offset: number, value: number): void {
        this.setUint(ui, offset, value);
    }

    getSignedBit(ui: SignedBit, offset: number): number {
        const val = this.getUint(ui, offset);
        const shiftAmount = 32 - ui.SIZE;
        return (val << shiftAmount) >> shiftAmount;
    }

    setSignedBit(ui: SignedBit, offset: number, value: number): void {
        const mask = ui.SIZE === 32 ? 0xFFFFFFFF : (1 << ui.SIZE) - 1;
        const bits = value & mask;
        this.setUint(ui, offset, bits);
    }

    getFloat16(ui: Float16, offset: number): number {
        const bits = this.getUint(ui, offset);
        (tempView as any).setUint16(0, bits, this.littleEndian);
        return (tempView as any).getFloat16(0, this.littleEndian);
    }

    setFloat16(ui: Float16, offset: number, value: number): void {
        (tempView as any).setFloat16(0, value, this.littleEndian);
        const bits = (tempView as any).getUint16(0, this.littleEndian);
        this.setUint(ui, offset, bits);
    }

    getFloat32(ui: Float32, offset: number): number {
        const bits = this.getUint(ui, offset);
        tempView.setUint32(0, bits, this.littleEndian);
        return tempView.getFloat32(0, this.littleEndian);
    }

    setFloat32(ui: Float32, offset: number, value: number): void {
        tempView.setFloat32(0, value, this.littleEndian);
        const bits = tempView.getUint32(0, this.littleEndian);
        this.setUint(ui, offset, bits);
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
