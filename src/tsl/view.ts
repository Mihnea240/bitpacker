import type { Node } from "three/webgpu";
import type { Struct } from "../types/struct";
import { ArrayType, DataType, DataTypeKind } from "../types/type";
import type { TSLPacker } from "./packer";

const tslStructViewCache = new WeakMap<Struct, any>();
const tslArrayViewCache = new WeakMap<ArrayType, any>();

export type NumberNode = Node<"uint"> | number;

export function add(a: NumberNode, b: NumberNode): NumberNode {
    if (typeof a === "number" && typeof b === "number") {
        return a + b;
    }
    if (typeof a === "number") {
        if (a === 0) return b;
        return (b as Node<"uint">).add(a);
    }
    if (typeof b === "number") {
        if (b === 0) return a;
        return (a as Node<"uint">).add(b);
    }
    return a.add(b);
}

const $get = Symbol("get");

export function createTSLStructView<T extends Struct<any> = Struct<any>>(struct: T) {
    let cached = tslStructViewCache.get(struct);
    if (cached) return cached;

    const viewClass = class {
        #packer: TSLPacker;
        #baseOffset: NumberNode;
        [key: string]: any;

        constructor(packer: TSLPacker, baseOffset: NumberNode = 0) {
            this.#packer = packer;
            this.#baseOffset = baseOffset;

            for (const fieldName in struct.fields) {
                const field = struct.fields[fieldName];
                const kind = field.getKind();
                const relativeOffset = field.offset - struct.offset;

                if (kind === DataTypeKind.Struct) {
                    const FieldViewClass = createTSLStructView(field as Struct);
                    this[fieldName] = new FieldViewClass(packer, add(baseOffset, relativeOffset));
                } else if (kind === DataTypeKind.Array) {
                    const FieldViewClass = createTSLArrayView(field as ArrayType);
                    this[fieldName] = new FieldViewClass(packer, add(baseOffset, relativeOffset));
                }
            }
        }

        [$get](field: DataType, relativeOffset: number): Node<any> {
            const offset = add(this.#baseOffset, relativeOffset);
            return this.#packer.get(field, offset);
        }

        updateBaseOffset(newOffset: NumberNode) {
            this.#baseOffset = newOffset;
            for (const fieldName in struct.fields) {
                const field = struct.fields[fieldName];
                const kind = field.getKind();
                const relativeOffset = field.offset - struct.offset;

                if (kind === DataTypeKind.Struct || kind === DataTypeKind.Array) {
                    const child = this[fieldName];
                    if (child) {
                        child.updateBaseOffset(add(newOffset, relativeOffset));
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
            enumerable: true,
            configurable: true
        });
    }

    tslStructViewCache.set(struct, viewClass);
    return viewClass;
}

export function createTSLArrayView(arrayType: ArrayType) {
    let cached = tslArrayViewCache.get(arrayType);
    if (cached) return cached;

    const subtype = arrayType.elementType;
    const kind = subtype.getKind();

    if (kind === DataTypeKind.Array || kind === DataTypeKind.Struct) {
        const ElementViewClass = kind === DataTypeKind.Array ?
            createTSLArrayView(subtype as ArrayType) :
            createTSLStructView(subtype as Struct);

        const ComplexClass = class TSLComplexArrayView {
            #elementView: any;
            #packer: TSLPacker;
            #baseOffset: NumberNode;

            constructor(packer: TSLPacker, baseOffset: NumberNode = 0) {
                this.#packer = packer;
                this.#baseOffset = baseOffset;
                this.#elementView = new ElementViewClass(packer, baseOffset);
            }

            get length(): number {
                return arrayType.length;
            }

            get(index: NumberNode) {
                const elementOffset = this.#packer.getArrayElementOffset(arrayType, index);
                this.#elementView.updateBaseOffset(add(this.#baseOffset, elementOffset));
                return this.#elementView;
            }

            updateBaseOffset(newOffset: NumberNode) {
                this.#baseOffset = newOffset;
                this.#elementView.updateBaseOffset(newOffset);
            }
        };

        tslArrayViewCache.set(arrayType, ComplexClass);
        return ComplexClass;
    }

    const PrimitiveClass = class TSLPrimitiveArrayView {
        #packer: TSLPacker;
        #baseOffset: NumberNode;

        constructor(packer: TSLPacker, baseOffset: NumberNode = 0) {
            this.#packer = packer;
            this.#baseOffset = baseOffset;
        }

        get length(): number {
            return arrayType.length;
        }

        get(index: NumberNode): Node<any> {
            const elementOffset = this.#packer.getArrayElementOffset(arrayType, index);
            const offset = add(this.#baseOffset, elementOffset);
            return this.#packer.get(arrayType.elementType, offset);
        }

        updateBaseOffset(newOffset: NumberNode) {
            this.#baseOffset = newOffset;
        }
    };

    tslArrayViewCache.set(arrayType, PrimitiveClass);
    return PrimitiveClass;
}
