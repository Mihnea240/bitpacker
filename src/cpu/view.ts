import type { Bit, Float16, Float32, SignedBit } from "../types/bit";
import type { Struct } from "../types/struct";
import { ArrayType, DataTypeKind } from "../types/type";
import type { DataViewPacker } from "./packer";

const cpuStructViewCache = new WeakMap<Struct, any>();
const cpuArrayViewCache = new WeakMap<ArrayType, any>();

const $packer = Symbol("packer");
const $baseOffset = Symbol("baseOffset");
const $elementView = Symbol("elementView");

export function createCPUStructView<T extends Struct<any> = Struct<any>>(struct: T) {
    let cached = cpuStructViewCache.get(struct);
    if (cached) return cached;

    const viewClass = class {
        [$packer]: DataViewPacker;
        [$baseOffset]: number;
        [key: string]: any;

        constructor(packer: DataViewPacker, baseOffset: number = 0) {
            this[$packer] = packer;
            this[$baseOffset] = baseOffset;

            for (const fieldName in struct.fields) {
                const field = struct.fields[fieldName];
                const kind = field.getKind();
                const relativeOffset = field.offset - struct.offset;

                if (kind === DataTypeKind.Struct) {
                    const FieldViewClass = createCPUStructView(field as Struct);
                    this[fieldName] = new FieldViewClass(packer, baseOffset + relativeOffset);
                } else if (kind === DataTypeKind.Array) {
                    const FieldViewClass = createCPUArrayView(field as ArrayType);
                    this[fieldName] = new FieldViewClass(packer, baseOffset + relativeOffset);
                }
            }
        }

        updateBaseOffset(newOffset: number) {
            this[$baseOffset] = newOffset;
            for (const fieldName in struct.fields) {
                const field = struct.fields[fieldName];
                const kind = field.getKind();
                const relativeOffset = field.offset - struct.offset;

                if (kind === DataTypeKind.Struct || kind === DataTypeKind.Array) {
                    const child = this[fieldName];
                    if (child) {
                        child.updateBaseOffset(newOffset + relativeOffset);
                    }
                }
            }
        }

        static {
            for (const fieldName in struct.fields) {
                const field = struct.fields[fieldName];
                const kind = field.getKind();

                if (kind === DataTypeKind.Struct || kind === DataTypeKind.Array) continue;

                const relativeOffset = field.offset - struct.offset;
                let get: () => number;
                let set: (value: number) => void;

                switch (kind) {
                    case DataTypeKind.Bit: {
                        const bitField = field as Bit;
                        get = function (this: any) {
                            return this[$packer].getBit(bitField, this[$baseOffset] + relativeOffset);
                        };
                        set = function (this: any, value: number) {
                            this[$packer].setBit(bitField, this[$baseOffset] + relativeOffset, value);
                        };
                        break;
                    }
                    case DataTypeKind.SignedBit: {
                        const signedField = field as SignedBit;
                        get = function (this: any) {
                            return this[$packer].getSignedBit(signedField, this[$baseOffset] + relativeOffset);
                        };
                        set = function (this: any, value: number) {
                            this[$packer].setSignedBit(signedField, this[$baseOffset] + relativeOffset, value);
                        };
                        break;
                    }
                    case DataTypeKind.Float16: {
                        const f16Field = field as Float16;
                        get = function (this: any) {
                            return this[$packer].getFloat16(f16Field, this[$baseOffset] + relativeOffset);
                        };
                        set = function (this: any, value: number) {
                            this[$packer].setFloat16(f16Field, this[$baseOffset] + relativeOffset, value);
                        };
                        break;
                    }
                    case DataTypeKind.Float32: {
                        const f32Field = field as Float32;
                        get = function (this: any) {
                            return this[$packer].getFloat32(f32Field, this[$baseOffset] + relativeOffset);
                        };
                        set = function (this: any, value: number) {
                            this[$packer].setFloat32(f32Field, this[$baseOffset] + relativeOffset, value);
                        };
                        break;
                    }
                    default:
                        throw new Error(`Unsupported type: ${kind}`);
                }

                Object.defineProperty(this.prototype, fieldName, {
                    get,
                    set,
                    enumerable: true,
                    configurable: true
                });
            }
        }
    };

    cpuStructViewCache.set(struct, viewClass);
    return viewClass;
}

export function createCPUArrayView(arrayType: ArrayType) {
    let cached = cpuArrayViewCache.get(arrayType);
    if (cached) return cached;

    const subtype = arrayType.elementType;
    const kind = subtype.getKind();

    if (kind === DataTypeKind.Array || kind === DataTypeKind.Struct) {
        const ElementViewClass = kind === DataTypeKind.Array ?
            createCPUArrayView(subtype as ArrayType) :
            createCPUStructView(subtype as Struct);

        const ComplexClass = class CPUComplexArrayView {
            [$elementView]: any;
            [$packer]: DataViewPacker;
            [$baseOffset]: number;

            constructor(packer: DataViewPacker, baseOffset: number = 0) {
                this[$packer] = packer;
                this[$baseOffset] = baseOffset;
                this[$elementView] = new ElementViewClass(packer, baseOffset);
            }

            get length(): number {
                return arrayType.length;
            }

            get(index: number) {
                const elementOffset = this[$packer].getArrayElementOffset(arrayType, index);
                this[$elementView].updateBaseOffset(this[$baseOffset] + elementOffset);
                return this[$elementView];
            }

            set(index: number, value: never) {
                throw new Error("Cannot set value on an entire struct or array element directly");
            }

            updateBaseOffset(newOffset: number) {
                this[$baseOffset] = newOffset;
                this[$elementView].updateBaseOffset(newOffset);
            }

            /**
             * Iterates through struct elements.
             * 
             * @note Uses a reusable flyweight cursor whose offset is updated on each iteration.
             * Read or write element properties during that iteration loop. Eager collection
             * (e.g. `[...view]`) will yield an array of identical cursor references pointing
             * to the last element.
             */
            *[Symbol.iterator](): IterableIterator<any> {
                for (let i = 0; i < arrayType.length; i++) {
                    yield this.get(i);
                }
            }

            values(): IterableIterator<any> {
                return this[Symbol.iterator]();
            }

            *keys(): IterableIterator<number> {
                for (let i = 0; i < arrayType.length; i++) {
                    yield i;
                }
            }

            *entries(): IterableIterator<[number, any]> {
                for (let i = 0; i < arrayType.length; i++) {
                    yield [i, this.get(i)];
                }
            }
        };

        cpuArrayViewCache.set(arrayType, ComplexClass);
        return ComplexClass;
    }

    const PrimitiveClass = class CPUPrimitiveArrayView {
        [$packer]: DataViewPacker;
        [$baseOffset]: number;
        declare get: (index: number) => number;
        declare set: (index: number, value: number) => void;

        constructor(packer: DataViewPacker, baseOffset: number = 0) {
            this[$packer] = packer;
            this[$baseOffset] = baseOffset;
        }

        get length(): number {
            return arrayType.length;
        }

        updateBaseOffset(newOffset: number) {
            this[$baseOffset] = newOffset;
        }

        *[Symbol.iterator](): IterableIterator<number> {
            for (let i = 0; i < arrayType.length; i++) {
                yield this.get(i);
            }
        }

        values(): IterableIterator<number> {
            return this[Symbol.iterator]();
        }

        *keys(): IterableIterator<number> {
            for (let i = 0; i < arrayType.length; i++) {
                yield i;
            }
        }

        *entries(): IterableIterator<[number, number]> {
            for (let i = 0; i < arrayType.length; i++) {
                yield [i, this.get(i)];
            }
        }

        static {
            switch (kind) {
                case DataTypeKind.Bit: {
                    const elem = subtype as Bit;
                    this.prototype.get = function (index: number): number {
                        const elementOffset = this[$packer].getArrayElementOffset(arrayType, index);
                        return this[$packer].getBit(elem, this[$baseOffset] + elementOffset);
                    };
                    this.prototype.set = function (index: number, value: number): void {
                        const elementOffset = this[$packer].getArrayElementOffset(arrayType, index);
                        this[$packer].setBit(elem, this[$baseOffset] + elementOffset, value);
                    };
                    break;
                }
                case DataTypeKind.SignedBit: {
                    const elem = subtype as SignedBit;
                    this.prototype.get = function (index: number): number {
                        const elementOffset = this[$packer].getArrayElementOffset(arrayType, index);
                        return this[$packer].getSignedBit(elem, this[$baseOffset] + elementOffset);
                    };
                    this.prototype.set = function (index: number, value: number): void {
                        const elementOffset = this[$packer].getArrayElementOffset(arrayType, index);
                        this[$packer].setSignedBit(elem, this[$baseOffset] + elementOffset, value);
                    };
                    break;
                }
                case DataTypeKind.Float16: {
                    const elem = subtype as Float16;
                    this.prototype.get = function (index: number): number {
                        const elementOffset = this[$packer].getArrayElementOffset(arrayType, index);
                        return this[$packer].getFloat16(elem, this[$baseOffset] + elementOffset);
                    };
                    this.prototype.set = function (index: number, value: number): void {
                        const elementOffset = this[$packer].getArrayElementOffset(arrayType, index);
                        this[$packer].setFloat16(elem, this[$baseOffset] + elementOffset, value);
                    };
                    break;
                }
                case DataTypeKind.Float32: {
                    const elem = subtype as Float32;
                    this.prototype.get = function (index: number): number {
                        const elementOffset = this[$packer].getArrayElementOffset(arrayType, index);
                        return this[$packer].getFloat32(elem, this[$baseOffset] + elementOffset);
                    };
                    this.prototype.set = function (index: number, value: number): void {
                        const elementOffset = this[$packer].getArrayElementOffset(arrayType, index);
                        this[$packer].setFloat32(elem, this[$baseOffset] + elementOffset, value);
                    };
                    break;
                }
                default:
                    throw new Error(`Unsupported array element type: ${kind}`);
            }
        }
    };

    cpuArrayViewCache.set(arrayType, PrimitiveClass);
    return PrimitiveClass;
}
