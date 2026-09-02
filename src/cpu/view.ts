import type { Struct } from "../types/struct";
import { ArrayType, DataType, DataTypeKind } from "../types/type";
import type { DataViewPacker } from "./packer";

const cpuStructViewCache = new WeakMap<Struct, any>();
const cpuArrayViewCache = new WeakMap<ArrayType, any>();

const $get = Symbol("get");
const $set = Symbol("set");

export function createCPUStructView<T extends Struct<any> = Struct<any>>(struct: T) {
    let cached = cpuStructViewCache.get(struct);
    if (cached) return cached;

    const viewClass = class {
        #packer: DataViewPacker;
        #baseOffset: number;
        [key: string]: any;

        constructor(packer: DataViewPacker, baseOffset: number = 0) {
            this.#packer = packer;
            this.#baseOffset = baseOffset;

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

        [$get](field: DataType, relativeOffset: number): number {
            return this.#packer.get(field, this.#baseOffset + relativeOffset);
        }

        [$set](field: DataType, relativeOffset: number, value: number): void {
            this.#packer.set(field, this.#baseOffset + relativeOffset, value);
        }

        updateBaseOffset(newOffset: number) {
            this.#baseOffset = newOffset;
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
    };

    for (const fieldName in struct.fields) {
        const field = struct.fields[fieldName];
        const kind = field.getKind();

        if (kind === DataTypeKind.Struct || kind === DataTypeKind.Array) continue;

        const relativeOffset = field.offset - struct.offset;

        Object.defineProperty(viewClass.prototype, fieldName, {
            get: function () {
                if (!this[$get]) return undefined;
                return this[$get](field, relativeOffset);
            },
            set: function (value: number) {
                if (!this[$set]) return;
                this[$set](field, relativeOffset, value);
            },
            enumerable: true,
            configurable: true
        });
    }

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
            #elementView: any;
            #packer: DataViewPacker;
            #baseOffset: number;

            constructor(packer: DataViewPacker, baseOffset: number = 0) {
                this.#packer = packer;
                this.#baseOffset = baseOffset;
                this.#elementView = new ElementViewClass(packer, baseOffset);
            }

            get length(): number {
                return arrayType.length;
            }

            get(index: number) {
                const elementOffset = this.#packer.getArrayElementOffset(arrayType, index);
                this.#elementView.updateBaseOffset(this.#baseOffset + elementOffset);
                return this.#elementView;
            }

            set(index: number, value: never) {
                throw new Error("Cannot set value on an entire struct or array element directly");
            }

            updateBaseOffset(newOffset: number) {
                this.#baseOffset = newOffset;
                this.#elementView.updateBaseOffset(newOffset);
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
        #packer: DataViewPacker;
        #baseOffset: number;

        constructor(packer: DataViewPacker, baseOffset: number = 0) {
            this.#packer = packer;
            this.#baseOffset = baseOffset;
        }

        get length(): number {
            return arrayType.length;
        }

        get(index: number): number {
            const elementOffset = this.#packer.getArrayElementOffset(arrayType, index);
            return this.#packer.get(arrayType.elementType, this.#baseOffset + elementOffset);
        }

        set(index: number, value: number): void {
            const elementOffset = this.#packer.getArrayElementOffset(arrayType, index);
            this.#packer.set(arrayType.elementType, this.#baseOffset + elementOffset, value);
        }

        updateBaseOffset(newOffset: number) {
            this.#baseOffset = newOffset;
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
    };

    cpuArrayViewCache.set(arrayType, PrimitiveClass);
    return PrimitiveClass;
}

