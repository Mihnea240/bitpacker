import { Struct } from "../types/struct";
import { ArrayType, DataTypeKind } from "../types/type";
import { DataViewPacker } from "./packer";

const cpuStructViewCache = new WeakMap<Struct, Map<string, any>>();
const cpuArrayViewCache = new WeakMap<ArrayType, Map<string, any>>();

export const $packer = Symbol("packer");
export const $baseOffset = Symbol("baseOffset");
export const $elementView = Symbol("elementView");

export function createCPUStructView<T extends Struct<any> = Struct<any>>(struct: T, packer?: DataViewPacker) {
    packer ??= new DataViewPacker(struct);

    const key = packer.getCacheKey();
    let classMap = cpuStructViewCache.get(struct);
    if (!classMap) {
        classMap = new Map();
        cpuStructViewCache.set(struct, classMap);
    }
    let cached = classMap.get(key);
    if (cached) return cached;

    const viewClass = class {
        [$packer]: DataViewPacker;
        [$baseOffset]: number;
        [key: string]: any;

        constructor(p: DataViewPacker, baseOffset: number = 0) {
            this[$packer] = p;
            this[$baseOffset] = baseOffset;

            for (const fieldName in struct.fields) {
                const field = struct.fields[fieldName];
                const kind = field.getKind();
                const relativeOffset = field.offset - struct.offset;

                if (kind === DataTypeKind.Struct) {
                    const FieldViewClass = createCPUStructView(field as Struct, p);
                    this[fieldName] = new FieldViewClass(p, baseOffset + relativeOffset);
                } else if (kind === DataTypeKind.Array) {
                    const FieldViewClass = createCPUArrayView(field as ArrayType, p);
                    this[fieldName] = new FieldViewClass(p, baseOffset + relativeOffset);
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
    };

    for (const fieldName in struct.fields) {
        const field = struct.fields[fieldName];
        const kind = field.getKind();

        if (kind === DataTypeKind.Struct || kind === DataTypeKind.Array) continue;

        const relativeOffset = field.offset - struct.offset;
        const get = packer.get(field, relativeOffset);
        const set = packer.set(field, relativeOffset);

        Object.defineProperty(viewClass.prototype, fieldName, {
            get,
            set,
            enumerable: true,
            configurable: true
        });
    }

    classMap.set(key, viewClass);
    return viewClass;
}

export function createCPUArrayView(arrayType: ArrayType, packer?: DataViewPacker) {
    packer ??= new DataViewPacker(new Struct({ arr: arrayType }));

    const key = packer.getCacheKey();
    let classMap = cpuArrayViewCache.get(arrayType);
    if (!classMap) {
        classMap = new Map();
        cpuArrayViewCache.set(arrayType, classMap);
    }
    let cached = classMap.get(key);
    if (cached) return cached;

    const subtype = arrayType.elementType;
    const kind = subtype.getKind();

    if (kind === DataTypeKind.Array || kind === DataTypeKind.Struct) {
        const ElementViewClass = kind === DataTypeKind.Array ?
            createCPUArrayView(subtype as ArrayType, packer) :
            createCPUStructView(subtype as Struct, packer);

        const ComplexClass = class CPUComplexArrayView {
            [$elementView]: any;
            [$packer]: DataViewPacker;
            [$baseOffset]: number;

            constructor(p: DataViewPacker, baseOffset: number = 0) {
                this[$packer] = p;
                this[$baseOffset] = baseOffset;
                this[$elementView] = new ElementViewClass(p, baseOffset);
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

        classMap.set(key, ComplexClass);
        return ComplexClass;
    }

    const PrimitiveClass = class CPUPrimitiveArrayView {
        [$packer]: DataViewPacker;
        [$baseOffset]: number;
        declare get: (index: number) => number;
        declare set: (index: number, value: number) => void;

        constructor(p: DataViewPacker, baseOffset: number = 0) {
            this[$packer] = p;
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
    };

    PrimitiveClass.prototype.get = packer.get(arrayType);
    PrimitiveClass.prototype.set = packer.set(arrayType);

    classMap.set(key, PrimitiveClass);
    return PrimitiveClass;
}
 