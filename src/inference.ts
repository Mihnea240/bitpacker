import type Node from "three/src/nodes/core/Node.js";
import { DataType } from "./types/type.js";

export type InferCPUType<T> = 
    T extends { fields: infer TFields }
        ? (TFields extends Record<string, DataType> ? { [K in keyof TFields]: InferCPUType<TFields[K]> } : never)
        : T extends { elementType: infer TElem }
            ? Array<InferCPUType<TElem>>
            : number;

export type InferCPUStruct<TFields extends Record<string, DataType>> = {
    [K in keyof TFields]: InferCPUType<TFields[K]>;
};

export type InferTSLType<T> = 
    T extends { fields: infer TFields }
        ? (TFields extends Record<string, DataType> ? { [K in keyof TFields]: InferTSLType<TFields[K]> } : never)
        : T extends { elementType: infer TElem }
            ? TSLArrayProxy<InferTSLType<TElem>>
            : Node<any>;

export type InferTSLStruct<TFields extends Record<string, DataType>> = {
    [K in keyof TFields]: InferTSLType<TFields[K]>;
};

export interface TSLArrayProxy<T> extends Array<T> {
    element(index: number | Node<any>): T;
}

export type InferTSLArray<TElem extends DataType> = TSLArrayProxy<InferTSLType<TElem>>;
