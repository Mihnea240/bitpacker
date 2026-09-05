import type { Node } from "three/webgpu";
import type { Bit, Float16, Float32, SignedBit } from "./types/bit";
import { DataType } from "./types/type";

export interface CPUArrayView<T> extends Iterable<T> {
    readonly length: number;
    get(index: number): T;
    set(index: number, value: T extends number ? number : never): void;
    /**
     * Iterates over array elements.
     * 
     * @note For struct/complex elements, the iterator yields a shared flyweight cursor
     * that updates its offset on each iteration step. Do not store the yielded reference
     * across iterations; copy property values if eager collection is needed.
     */
    [Symbol.iterator](): IterableIterator<T>;
    values(): IterableIterator<T>;
    keys(): IterableIterator<number>;
    entries(): IterableIterator<[number, T]>;
}

export interface TSLArrayView<T> {
    readonly length: number;
    get(index: number | Node<"uint">): T;
}

export type InferCPUType<T> = 
    T extends { fields: infer TFields }
        ? { -readonly [K in keyof TFields]: InferCPUType<TFields[K]> }
        : T extends { elementType: infer TElem }
            ? CPUArrayView<InferCPUType<TElem>>
            : T extends Bit | Float16 | Float32
                ? number
                : any;

export type InferCPUStruct<TFields extends Record<string, DataType>> = {
    -readonly [K in keyof TFields]: InferCPUType<TFields[K]>;
};

export type InferTSLType<T> = 
    T extends { fields: infer TFields }
        ? { -readonly [K in keyof TFields]: InferTSLType<TFields[K]> }
        : T extends { elementType: infer TElem }
            ? TSLArrayView<InferTSLType<TElem>>
            : T extends SignedBit
                ? Node<"int">
                : T extends Bit
                    ? Node<"uint">
                    : T extends Float16 | Float32
                        ? Node<"float">
                        : Node<"uint">;

export type InferTSLStruct<TFields extends Record<string, DataType>> = {
    -readonly [K in keyof TFields]: InferTSLType<TFields[K]>;
};
