import { DataType } from "./type.js";

export class Align extends DataType {
    override updateOffsets(baseOffset: number) {
        this.offset = Math.ceil(baseOffset / 32) * 32;
    }
}