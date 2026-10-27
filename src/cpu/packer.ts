import { InferCPUType } from "../inference";
import { Bit, Float16, Float32, SignedBit } from "../types/bit";
import { Struct } from "../types/struct";
import { ArrayType, DataType, DataTypeKind } from "../types/type";
import { $baseOffset, $packer, createCPUStructView } from "./view";

export type CPUFieldGetter = (this: any) => number;
export type CPUFieldSetter = (this: any, value: number) => void;
export type CPUArrayGetter = (this: any, index: number) => number;
export type CPUArraySetter = (this: any, index: number, value: number) => void;
export type CPUGetter = CPUFieldGetter | CPUArrayGetter;
export type CPUSetter = CPUFieldSetter | CPUArraySetter;

// Shared temporary buffer to cast float/uint bit patterns at zero allocation cost
const tempBuffer = new ArrayBuffer(8);
const tempView = new DataView(tempBuffer);
const tempFloat32 = new Float32Array(tempBuffer);
const tempUint32 = new Uint32Array(tempBuffer);

export function float32ToFloat16(val: number): number {
    (tempView as any).setFloat16(0, val, true);
    return tempView.getUint16(0, true);
}

export function float16ToFloat32(bits: number): number {
    tempView.setUint16(0, bits, true);
    return (tempView as any).getFloat16(0, true);
}

export class DataViewPacker<T extends Struct<any> = Struct<any>> {
    public dataView!: DataView;
    public byteOffset: number = 0;
    public view: InferCPUType<T>;

    constructor(
        public struct: T,
        public packMsbFirst = true,
        public littleEndian = true
    ) {
        const ViewClass = createCPUStructView(this.struct, this);
        this.view = new ViewClass(this, 0);
    }

    getCacheKey(): string {
        return `${this.constructor.name}:${this.packMsbFirst}:${this.littleEndian}`;
    }

    setBuffer(buffer?: ArrayBuffer, byteOffset = 0): ArrayBuffer {
        buffer ??= new ArrayBuffer(Math.ceil(this.struct.SIZE / 32) * 4);
        this.dataView = new DataView(buffer);
        this.setBaseOffset(byteOffset);
        return buffer;
    }

    setBaseOffset(byteOffset: number): void {
        this.byteOffset = byteOffset;
    }

    getArrayElementOffset(array: ArrayType, index: number): number {
        const elemSize = array.elementType.SIZE;
        const elementsPerBucket = array.elementsPerBucket;
        const leftOverInBucket = array.leftOverInBucket;
        const firstBucketCount = array.firstBucketCount;
        const alignedIndex = index - firstBucketCount;

        return (alignedIndex * elemSize) + Math.floor(alignedIndex / elementsPerBucket) * leftOverInBucket;
    }

    // --- Memory Access Hooks ---

    readWord(offsetExpr: string): string {
        return `p.dataView.getUint32(p.byteOffset + ((${offsetExpr} >> 5) << 2), ${this.littleEndian})`;
    }

    writeWord(offsetExpr: string, valueExpr: string): string {
        return `p.dataView.setUint32(p.byteOffset + ((${offsetExpr} >> 5) << 2), (${valueExpr}) >>> 0, ${this.littleEndian})`;
    }

    readInt32(offsetExpr: string): string {
        return `p.dataView.getInt32(p.byteOffset + ((${offsetExpr} >> 5) << 2), ${this.littleEndian})`;
    }

    writeInt32(offsetExpr: string, valueExpr: string): string {
        return `p.dataView.setInt32(p.byteOffset + ((${offsetExpr} >> 5) << 2), (${valueExpr}) | 0, ${this.littleEndian})`;
    }

    readFloat32(offsetExpr: string): string {
        return `return p.dataView.getFloat32(p.byteOffset + ((${offsetExpr} >> 5) << 2), ${this.littleEndian});`;
    }

    writeFloat32(offsetExpr: string, valueExpr: string): string {
        return `p.dataView.setFloat32(p.byteOffset + ((${offsetExpr} >> 5) << 2), ${valueExpr}, ${this.littleEndian});`;
    }

    // --- Common Code Emitters ---

    emitGetterBody(ui: DataType, offsetExpr: string): string {
        const kind = ui.getKind();
        const SIZE = ui.SIZE;
        const mask = ui.mask;

        if (kind === DataTypeKind.Float32) {
            return this.readFloat32(offsetExpr);
        }

        if (SIZE === 32) {
            if (kind === DataTypeKind.SignedBit) {
                return `return ${this.readInt32(offsetExpr)};`;
            }
            return `return ${this.readWord(offsetExpr)} >>> 0;`;
        }

        const shiftExpr = this.packMsbFirst ? `${32 - SIZE} - (offset & 31)` : `offset & 31`;

        if (kind === DataTypeKind.Float16) {
            return `
                const offset = ${offsetExpr};
                const shift = ${shiftExpr};
                const bits = (${this.readWord("offset")} >>> shift) & 0xFFFF;
                return float16ToFloat32(bits);
            `;
        }

        if (kind === DataTypeKind.SignedBit) {
            const signShift = 32 - SIZE;
            return `
                const offset = ${offsetExpr};
                const shift = ${shiftExpr};
                const val = (${this.readWord("offset")} >>> shift) & ${mask};
                return (val << ${signShift}) >> ${signShift};
            `;
        }

        return `
            const offset = ${offsetExpr};
            const shift = ${shiftExpr};
            return (${this.readWord("offset")} >>> shift) & ${mask};
        `;
    }

    emitSetterBody(ui: DataType, offsetExpr: string, valueExpr: string): string {
        const kind = ui.getKind();
        const SIZE = ui.SIZE;
        const mask = ui.mask;

        if (kind === DataTypeKind.Float32) {
            return this.writeFloat32(offsetExpr, valueExpr);
        }

        if (SIZE === 32) {
            if (kind === DataTypeKind.SignedBit) {
                return `${this.writeInt32(offsetExpr, valueExpr)};`;
            }
            return `${this.writeWord(offsetExpr, valueExpr)};`;
        }

        const shiftExpr = this.packMsbFirst ? `${32 - SIZE} - (offset & 31)` : `offset & 31`;

        if (kind === DataTypeKind.Float16) {
            return `
                const offset = ${offsetExpr};
                const shift = ${shiftExpr};
                const bits = float32ToFloat16(${valueExpr});
                const data = ${this.readWord("offset")};
                ${this.writeWord("offset", `(data & ~(0xFFFF << shift)) | ((bits & 0xFFFF) << shift)`)};
            `;
        }

        return `
            const offset = ${offsetExpr};
            const shift = ${shiftExpr};
            const data = ${this.readWord("offset")};
            ${this.writeWord("offset", `(data & ~(${mask} << shift)) | ((${valueExpr} & ${mask}) << shift)`)};
        `;
    }

    // --- Accessor Generators ---

    get(type: ArrayType): CPUArrayGetter;
    get(type: DataType, relativeOffset?: number): CPUFieldGetter;
    get(type: DataType, relativeOffset = 0): CPUGetter {
        switch (type.getKind()) {
            case DataTypeKind.Bit:
                return this.getBit(type as Bit, relativeOffset);
            case DataTypeKind.SignedBit:
                return this.getSignedBit(type as SignedBit, relativeOffset);
            case DataTypeKind.Float16:
                return this.getFloat16(type as Float16, relativeOffset);
            case DataTypeKind.Float32:
                return this.getFloat32(type as Float32, relativeOffset);
            case DataTypeKind.Array:
                return this.getArrayElement(type as ArrayType);
            default:
                throw new Error(`Unsupported type: ${type.getKind()}`);
        }
    }

    set(type: ArrayType): CPUArraySetter;
    set(type: DataType, relativeOffset?: number): CPUFieldSetter;
    set(type: DataType, relativeOffset = 0): CPUSetter {
        switch (type.getKind()) {
            case DataTypeKind.Bit:
                return this.setBit(type as Bit, relativeOffset);
            case DataTypeKind.SignedBit:
                return this.setSignedBit(type as SignedBit, relativeOffset);
            case DataTypeKind.Float16:
                return this.setFloat16(type as Float16, relativeOffset);
            case DataTypeKind.Float32:
                return this.setFloat32(type as Float32, relativeOffset);
            case DataTypeKind.Array:
                return this.setArrayElement(type as ArrayType);
            default:
                throw new Error(`Unsupported type: ${type.getKind()}`);
        }
    }

    getBit(ui: Bit, relativeOffset = 0): CPUFieldGetter {
        const offsetExpr = relativeOffset > 0 ? `this[$baseOffset] + ${relativeOffset}` : `this[$baseOffset]`;
        return new Function("$packer", "$baseOffset", `
            return function() {
                const p = this[$packer];
                ${this.emitGetterBody(ui, offsetExpr)}
            };
        `)($packer, $baseOffset);
    }

    setBit(ui: Bit, relativeOffset = 0): CPUFieldSetter {
        const offsetExpr = relativeOffset > 0 ? `this[$baseOffset] + ${relativeOffset}` : `this[$baseOffset]`;
        return new Function("$packer", "$baseOffset", `
            return function(value) {
                const p = this[$packer];
                ${this.emitSetterBody(ui, offsetExpr, "value")}
            };
        `)($packer, $baseOffset);
    }

    getSignedBit(ui: SignedBit, relativeOffset = 0): CPUFieldGetter {
        const offsetExpr = relativeOffset > 0 ? `this[$baseOffset] + ${relativeOffset}` : `this[$baseOffset]`;
        return new Function("$packer", "$baseOffset", `
            return function() {
                const p = this[$packer];
                ${this.emitGetterBody(ui, offsetExpr)}
            };
        `)($packer, $baseOffset);
    }

    setSignedBit(ui: SignedBit, relativeOffset = 0): CPUFieldSetter {
        const offsetExpr = relativeOffset > 0 ? `this[$baseOffset] + ${relativeOffset}` : `this[$baseOffset]`;
        return new Function("$packer", "$baseOffset", `
            return function(value) {
                const p = this[$packer];
                ${this.emitSetterBody(ui, offsetExpr, "value")}
            };
        `)($packer, $baseOffset);
    }

    getFloat16(ui: Float16, relativeOffset = 0): CPUFieldGetter {
        const offsetExpr = relativeOffset > 0 ? `this[$baseOffset] + ${relativeOffset}` : `this[$baseOffset]`;
        return new Function("$packer", "$baseOffset", "float16ToFloat32", `
            return function() {
                const p = this[$packer];
                ${this.emitGetterBody(ui, offsetExpr)}
            };
        `)($packer, $baseOffset, float16ToFloat32);
    }

    setFloat16(ui: Float16, relativeOffset = 0): CPUFieldSetter {
        const offsetExpr = relativeOffset > 0 ? `this[$baseOffset] + ${relativeOffset}` : `this[$baseOffset]`;
        return new Function("$packer", "$baseOffset", "float32ToFloat16", `
            return function(value) {
                const p = this[$packer];
                ${this.emitSetterBody(ui, offsetExpr, "value")}
            };
        `)($packer, $baseOffset, float32ToFloat16);
    }

    getFloat32(ui: Float32, relativeOffset = 0): CPUFieldGetter {
        const offsetExpr = relativeOffset > 0 ? `this[$baseOffset] + ${relativeOffset}` : `this[$baseOffset]`;
        return new Function("$packer", "$baseOffset", "tempFloat32", "tempUint32", `
            return function() {
                const p = this[$packer];
                ${this.emitGetterBody(ui, offsetExpr)}
            };
        `)($packer, $baseOffset, tempFloat32, tempUint32);
    }

    setFloat32(ui: Float32, relativeOffset = 0): CPUFieldSetter {
        const offsetExpr = relativeOffset > 0 ? `this[$baseOffset] + ${relativeOffset}` : `this[$baseOffset]`;
        return new Function("$packer", "$baseOffset", "tempFloat32", "tempUint32", `
            return function(value) {
                const p = this[$packer];
                ${this.emitSetterBody(ui, offsetExpr, "value")}
            };
        `)($packer, $baseOffset, tempFloat32, tempUint32);
    }

    private getArrayOffsetExpr(array: ArrayType): string {
        const elemSize = array.elementType.SIZE;
        if (array.leftOverInBucket === 0 && array.firstBucketCount === 0) {
            return `this[$baseOffset] + (index * ${elemSize})`;
        }
        return `this[$baseOffset] + ((index - ${array.firstBucketCount}) * ${elemSize}) + (Math.floor((index - ${array.firstBucketCount}) / ${array.elementsPerBucket}) * ${array.leftOverInBucket})`;
    }

    getArrayElement(array: ArrayType): CPUArrayGetter {
        const elem = array.elementType;
        const offsetExpr = this.getArrayOffsetExpr(array);
        return new Function("$packer", "$baseOffset", "float16ToFloat32", "tempFloat32", "tempUint32", `
            return function(index) {
                const p = this[$packer];
                ${this.emitGetterBody(elem, offsetExpr)}
            };
        `)($packer, $baseOffset, float16ToFloat32, tempFloat32, tempUint32);
    }

    setArrayElement(array: ArrayType): CPUArraySetter {
        const elem = array.elementType;
        const offsetExpr = this.getArrayOffsetExpr(array);
        return new Function("$packer", "$baseOffset", "float32ToFloat16", "tempFloat32", "tempUint32", `
            return function(index, value) {
                const p = this[$packer];
                ${this.emitSetterBody(elem, offsetExpr, "value")}
            };
        `)($packer, $baseOffset, float32ToFloat16, tempFloat32, tempUint32);
    }
}

export class Uint32Packer<T extends Struct<any> = Struct<any>> extends DataViewPacker<T> {
    public uint32Array!: Uint32Array;
    public wordOffset: number = 0;

    constructor(
        struct: T,
        packMsbFirst = true
    ) {
        super(struct, packMsbFirst, true);
    }

    override getCacheKey(): string {
        return `${this.constructor.name}:${this.packMsbFirst}`;
    }

    override setBuffer(buffer?: ArrayBuffer, byteOffset = 0): ArrayBuffer {
        buffer ??= new ArrayBuffer(Math.ceil(this.struct.SIZE / 32) * 4);
        this.uint32Array = new Uint32Array(buffer);
        this.setBaseOffset(byteOffset);
        return buffer;
    }

    override setBaseOffset(byteOffset: number): void {
        this.byteOffset = byteOffset;
        this.wordOffset = byteOffset >>> 2;
    }

    override readWord(offsetExpr: string): string {
        return `p.uint32Array[p.wordOffset + (${offsetExpr} >> 5)]`;
    }

    override writeWord(offsetExpr: string, valueExpr: string): string {
        return `p.uint32Array[p.wordOffset + (${offsetExpr} >> 5)] = (${valueExpr})`;
    }

    override readInt32(offsetExpr: string): string {
        return `(p.uint32Array[p.wordOffset + (${offsetExpr} >> 5)] | 0)`;
    }

    override writeInt32(offsetExpr: string, valueExpr: string): string {
        return `p.uint32Array[p.wordOffset + (${offsetExpr} >> 5)] = (${valueExpr}) | 0`;
    }

    override readFloat32(offsetExpr: string): string {
        return `
            tempUint32[0] = p.uint32Array[p.wordOffset + (${offsetExpr} >> 5)];
            return tempFloat32[0];
        `;
    }

    override writeFloat32(offsetExpr: string, valueExpr: string): string {
        return `
            tempFloat32[0] = ${valueExpr};
            p.uint32Array[p.wordOffset + (${offsetExpr} >> 5)] = tempUint32[0];
        `;
    }
}
