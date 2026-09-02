import { parseStruct } from "./parser";
import { DataType, DataTypeKind } from "./type";

export class Struct<TFields extends Record<string, DataType> = Record<string, DataType>> extends DataType {
    override getKind(): DataTypeKind {
        return DataTypeKind.Struct;
    }
    SIZE: number = 0;
    offset: number = 0;
    fields: TFields;

    constructor(fields: TFields) {
        super();
        this.fields = fields;
        this.updateOffsets();
    }

    override updateOffsets(baseOffset: number = 0) {
        let currentOffset = baseOffset;
        let firstOffset = null;

        for (const field of Object.values(this.fields)) {
            field.updateOffsets(currentOffset);
            currentOffset = field.offset + field.SIZE;
            firstOffset ??= field.offset;
        }

        this.offset = firstOffset ?? baseOffset;
        this.SIZE = currentOffset - this.offset;
        this.mask = 0;
    }

    override clone(): this {
        const copy = Object.create(this.constructor.prototype);
        Object.assign(copy, this);
        copy.fields = {} as TFields;

        for (const [key, field] of Object.entries(this.fields)) {
            copy.fields[key] = field.clone();
        }

        return copy;
    }

    override toJSON(): Record<string, any> {
        const result: Record<string, any> = {};
        for (const key in this.fields) {
            result[key] = this.fields[key].toJSON();
        }
        return result;
    }

    static fromJSON(json: Record<string, any>): Struct {
        return parseStruct(json);
    }
}
