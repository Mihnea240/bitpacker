import { InferCPUType } from "../inference";
import { Bit, Float16, Float32, SignedBit } from "../types/bit";
import { Struct } from "../types/struct";
import { ArrayType, DataType, DataTypeKind } from "../types/type";
import { createCPUStructView } from "./view";

// Shared temporary buffer to cast float/uint bit patterns at zero allocation cost
const tempBuffer = new ArrayBuffer(8);
const tempView = new DataView(tempBuffer);

function float32ToFloat16(val: number): number {
    if (typeof (DataView.prototype as any).setFloat16 === "function") {
        (tempView as any).setFloat16(0, val, true);
        return tempView.getUint16(0, true);
    }
    tempView.setFloat32(0, val, true);
    const f32 = tempView.getUint32(0, true);
    const sign = (f32 >>> 16) & 0x8000;
    let exp = ((f32 >>> 23) & 0xff) - 127 + 15;
    let frac = f32 & 0x7fffff;

    if (exp <= 0) {
        if (exp < -10) return sign;
        frac = (frac | 0x800000) >> (1 - exp);
        return sign | (frac >> 13);
    } else if (exp >= 0x1f) {
        return sign | 0x7c00 | (frac ? 1 : 0);
    }
    return sign | (exp << 10) | (frac >> 13);
}

function float16ToFloat32(bits: number): number {
    if (typeof (DataView.prototype as any).getFloat16 === "function") {
        tempView.setUint16(0, bits, true);
        return (tempView as any).getFloat16(0, true);
    }
    const sign = (bits & 0x8000) << 16;
    const exp = (bits >>> 10) & 0x1f;
    const frac = bits & 0x3ff;

    if (exp === 0) {
        if (frac === 0) {
            tempView.setUint32(0, sign, true);
            return tempView.getFloat32(0, true);
        }
        let e = 1;
        let f = frac;
        while ((f & 0x400) === 0) {
            f <<= 1;
            e++;
        }
        f &= 0x3ff;
        const outExp = (127 - 15 - e + 1) << 23;
        const outFrac = f << 13;
        tempView.setUint32(0, sign | outExp | outFrac, true);
        return tempView.getFloat32(0, true);
    } else if (exp === 0x1f) {
        const outExp = 0xff << 23;
        const outFrac = frac ? 0x200000 : 0;
        tempView.setUint32(0, sign | outExp | outFrac, true);
        return tempView.getFloat32(0, true);
    }

    const outExp = (exp - 15 + 127) << 23;
    const outFrac = frac << 13;
    tempView.setUint32(0, sign | outExp | outFrac, true);
    return tempView.getFloat32(0, true);
}

export class DataViewPacker<T extends Struct<any> = Struct<any>> {
    public dataView!: DataView;
    public byteOffset: number = 0;
    public view: InferCPUType<T>;

    constructor(
        public struct: T,
        public packMsbFirst = true,
        public littleEndian = false
    ) {
        const ViewClass = createCPUStructView(this.struct);
        this.view = new ViewClass(this, 0) as any;
    }

    setBuffer(buffer?: ArrayBuffer, byteOffset = 0): ArrayBuffer {
        buffer ??= new ArrayBuffer(Math.ceil(this.struct.SIZE / 32) * 4);

        this.dataView = new DataView(buffer, byteOffset);
        this.byteOffset = byteOffset;

        return buffer;
    }

    getArrayElementOffset(array: ArrayType, index: number): number {
        const elemSize = array.elementType.SIZE;
        const elementsPerBucket = array.elementsPerBucket;
        const leftOverInBucket = array.leftOverInBucket;
        const firstBucketCount = array.firstBucketCount;
        const alignedIndex = index - firstBucketCount;

        return (alignedIndex * elemSize) + Math.floor(alignedIndex / elementsPerBucket) * leftOverInBucket;
    }

    get(type: DataType, offset: number): any {
        switch (type.getKind()) {
            case DataTypeKind.Bit:
                return this.getBit(type as Bit, offset);
            case DataTypeKind.SignedBit:
                return this.getSignedBit(type as SignedBit, offset);
            case DataTypeKind.Float16:
                return this.getFloat16(type as Float16, offset);
            case DataTypeKind.Float32:
                return this.getFloat32(type as Float32, offset);
            default:
                throw new Error(`Unsupported type: ${type.getKind()}`);
        }
    }

    set(type: DataType, offset: number, value: any): void {
        switch (type.getKind()) {
            case DataTypeKind.Bit:
                return this.setBit(type as Bit, offset, value);
            case DataTypeKind.SignedBit:
                return this.setSignedBit(type as SignedBit, offset, value);
            case DataTypeKind.Float16:
                return this.setFloat16(type as Float16, offset, value);
            case DataTypeKind.Float32:
                return this.setFloat32(type as Float32, offset, value);
            default:
                throw new Error(`Unsupported type: ${type.getKind()}`);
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
        return float16ToFloat32(bits);
    }

    setFloat16(ui: Float16, offset: number, value: number): void {
        const bits = float32ToFloat16(value);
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

