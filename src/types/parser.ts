import { ArrayType, DataType } from "./type";
import { Bit, Float16, Float32, SignedBit } from "./bit";
import { Struct } from "./struct";

export function parseType(input: any): DataType {
    if (input instanceof DataType) {
        return input;
    }

    if (typeof input === "string") {
        const trimmed = input.trim();

        if (trimmed === "f16") {
            return new Float16();
        }

        if (trimmed === "f32") {
            return new Float32();
        }

        // Unsigned bit: uN (e.g. u4, u8, u10, u16, u32)
        const uMatch = trimmed.match(/^u(\d+)$/);
        if (uMatch) {
            return new Bit(parseInt(uMatch[1], 10));
        }

        // Signed bit: iN (e.g. i4, i8, i12, i16, i32)
        const iMatch = trimmed.match(/^i(\d+)$/);
        if (iMatch) {
            return new SignedBit(parseInt(iMatch[1], 10));
        }

        throw new Error(`Unknown type descriptor: "${input}"`);
    }

    // Array tuple format: [ElementType, Length]
    if (Array.isArray(input)) {
        if (input.length !== 2 || typeof input[1] !== "number") {
            throw new Error(`Invalid array descriptor tuple, expected [ElementType, length]: ${JSON.stringify(input)}`);
        }
        const elemType = parseType(input[0]);
        return new ArrayType(elemType, input[1]);
    }

    // Object format -> Struct
    if (typeof input === "object" && input !== null) {
        const fields: Record<string, DataType> = {};
        for (const key in input) {
            fields[key] = parseType(input[key]);
        }
        return new Struct(fields);
    }

    throw new Error(`Invalid schema input: ${input}`);
}

export function parseStruct(input: Record<string, any>): Struct {
    const fields: Record<string, DataType> = {};
    for (const key in input) {
        fields[key] = parseType(input[key]);
    }
    return new Struct(fields);
}
