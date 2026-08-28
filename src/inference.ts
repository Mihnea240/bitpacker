import type { Node } from "three/webgpu";
import { DataType } from "./types/type";

export interface CPUArrayView<T> {
    readonly length: number;
    get(index: number): T;
    set(index: number, value: T extends number ? number : never): void;
}

export interface TSLArrayView<T> {
    readonly length: number;
    get(index: number | Node<"uint">): T;
}

export type InferCPUType<T> = 
    T extends { fields: infer TFields }
        ? (TFields extends Record<string, DataType> ? { [K in keyof TFields]: InferCPUType<TFields[K]> } : never)
        : T extends { elementType: infer TElem }
            ? CPUArrayView<InferCPUType<TElem>>
            : number;

export type InferCPUStruct<TFields extends Record<string, DataType>> = {
    [K in keyof TFields]: InferCPUType<TFields[K]>;
};

export type InferTSLType<T> = 
    T extends { fields: infer TFields }
        ? (TFields extends Record<string, DataType> ? { [K in keyof TFields]: InferTSLType<TFields[K]> } : never)
        : T extends { elementType: infer TElem }
            ? TSLArrayView<InferTSLType<TElem>>
            : Node<any>;

export type InferTSLStruct<TFields extends Record<string, DataType>> = {
    [K in keyof TFields]: InferTSLType<TFields[K]>;
};
