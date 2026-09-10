import { struct } from "three/tsl";
import type { ArrayNode, Node } from "three/webgpu";
import type { Struct } from "../types/struct";
import type { DataType } from "../types/type";
import type { NumberNode } from "./view";

export type WordTypes = "uvec2" | "uvec3" | "uvec4" | "uint";
export type ArrayWordTypes = "uvec2" | "uvec4" | "uint";

export type StorageLayout = WordTypes | `array<${ArrayWordTypes}, ${number}>`;

export class TSLStorageAccessor {
    public node?: Node;
    private dataNode?: Node;

    public vectorCount: number = 0;
    public vectorWidth: number = 0;

    private vectorCache = new Map<number, Node>();
    private wordCache = new Map<number | string, Node>();

    get isVector(): boolean {
        return !this.usesArray && this.vectorWidth > 1;
    }

    get isArray(): boolean {
        return this.vectorCount > 1 || this.vectorCount === 0;
    }

    static fromStruct(struct: Struct<Record<string, DataType>>, useArray = false) {
        const totalWords = struct.bucketStride;
        const instance = new TSLStorageAccessor();

        if (useArray) {
            instance.vectorWidth = totalWords;
            instance.vectorCount = 0;
        } else {
            instance.vectorWidth = totalWords > 0 && totalWords <= 4 ? totalWords : 4;
            instance.vectorCount = Math.max(1, Math.ceil(totalWords / 4));
        }

        return instance;
    }

    constructor(layout?: StorageLayout) {
        if (!layout) return;

        if (layout.includes("array<")) {
            const match = layout.match(/array<([^,]+),\s*(\d+)>/)!;

            if (match[1].trim() === "uint") {
                this.vectorWidth = parseInt(match[2]);
                this.vectorCount = 0;
            } else {
                const vectorMatch = match[1].match(/(u?vec)(\d+)/);
                const width = parseInt(vectorMatch![2]);
                if (width === 3) {
                    throw new Error("Arrays of uvec3 are not supported due to WGSL 16-byte alignment requirements");
                }
                this.vectorWidth = width;
                this.vectorCount = parseInt(match[2]);
            }
        } else if (layout === "uint") {
            this.vectorWidth = 1;
            this.vectorCount = 1;
        } else {
            const vectorMatch = layout.match(/(u?vec)(\d+)/);
            this.vectorWidth = vectorMatch && vectorMatch[2] ? parseInt(vectorMatch[2]) : 1;
            this.vectorCount = 1;
        }
    }

    get usesArray(): boolean {
        return this.vectorCount == 0;
    }

    toTSLStruct(name: string) {
        return struct({
            data: this.usesArray
                ? `array<uint, ${this.vectorWidth}>`
                : this.vectorCount > 1
                    ? `array<uvec${this.vectorWidth}, ${this.vectorCount}>`
                    : this.vectorWidth === 1
                        ? "uint"
                        : `uvec${this.vectorWidth}`,
        }, name);
    }

    setNode(node: Node): this {
        this.node = node;
        this.clearCache();
        return this;
    }

    clearCache() {
        this.dataNode = undefined;
        this.vectorCache.clear();
        this.wordCache.clear();
    }

    private getDataNode() {
        return this.dataNode ??= this.node!.get("data");
    }

    //Assume usesArray to be false
    getVector(vIdx: NumberNode) {
        if (typeof vIdx === "number") {
            const cached = this.vectorCache.get(vIdx);
            if (cached) return cached;

            const dataNode = this.getDataNode();
            const vector = this.vectorCount === 1
                ? dataNode
                : (dataNode as ArrayNode<"uvec2" | "uvec4">).element(vIdx).toConst();

            this.vectorCache.set(vIdx, vector);
            return vector;
        }

        const dataNode = this.getDataNode();
        if (this.vectorCount === 1) {
            return dataNode;
        }

        return (dataNode as ArrayNode<"uvec2" | "uvec4">).element(vIdx);
    }

    getBucket(bucketIndex: NumberNode) {
        if (this.usesArray) {
            const dataNode = this.getDataNode();
            if (typeof bucketIndex === "number") {
                const cached = this.wordCache.get(bucketIndex);
                if (cached) return cached;

                const word = (dataNode as ArrayNode<"uint">).element(bucketIndex).toConst();
                this.wordCache.set(bucketIndex, word);
                return word;
            }

            return (dataNode as ArrayNode<"uint">).element(bucketIndex);
        }

        if (typeof bucketIndex === "number") {
            const vector = this.getVector(Math.floor(bucketIndex / this.vectorWidth));
            const wordIndex = bucketIndex % this.vectorWidth;

            if (this.vectorWidth === 1) {
                return vector;
            }

            return (vector as any).element(wordIndex);
        }

        switch (this.vectorWidth) {
            case 1:
                return this.getVector(bucketIndex);
            case 2: case 4: {

                const shift = this.vectorWidth / 2;
                const and = this.vectorWidth - 1;

                const vectorIndex = bucketIndex.shiftRight(shift);
                const bucketNode = bucketIndex.bitAnd(and);

                const vector = this.getVector(vectorIndex);
                return (vector as any).element(bucketNode);
            }

            case 3: {
                const vectorIndex = bucketIndex.div(3);
                const bucketNode = bucketIndex.mod(3);

                const vector = this.getVector(vectorIndex);
                return (vector as any).element(bucketNode);
            }
        }
    }
}
