import type { ArrayNode, Node } from "three/webgpu";
import type { Struct } from "../types/struct";
import type { DataType } from "../types/type";
import type { NumberNode } from "./view";

export type WordTypes = "uvec2" | "uvec4" | "uint" | "u32" | "vec2<u32>" | "vec4<u32>";

export type StorageLayout = WordTypes | `array<${WordTypes}, ${number}>`;

export class TSLStorageAccessor {
    public node?: Node;

    public vectorCount: number = 0;
    public vectorWidth: number = 0;

    private vectorCache = new Map<number, Node>();
    private wordCache = new Map<number, Node>();

    getStorageBufferType(): StorageLayout {
        if (this.usesArray) {
            return `array<uint, ${this.vectorWidth}>`;
        }
        if (this.vectorCount > 1) {
            return `array<uvec${this.vectorWidth}, ${this.vectorCount}>` as StorageLayout;
        }
        return (this.vectorWidth === 1 ? "uint" : `uvec${this.vectorWidth}`) as StorageLayout;
    }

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
            instance.vectorWidth = totalWords === 1 || totalWords === 2 ? totalWords : 4;
            instance.vectorCount = Math.max(1, Math.ceil(totalWords / 4));
        }

        return instance;
    }

    constructor(layout?: StorageLayout) {
        if (!layout) return;

        if (layout.includes("array<")) {
            const match = layout.match(/array<([^,]+),\s*(\d+)>/)!;
            const innerType = match[1].trim();

            if (innerType === "uint" || innerType === "u32") {
                this.vectorWidth = parseInt(match[2]);
                this.vectorCount = 0;
            } else {
                const vectorMatch = innerType.match(/(?:u?vec)(\d+)/);
                this.vectorWidth = vectorMatch ? parseInt(vectorMatch[1]) : 4;
                this.vectorCount = parseInt(match[2]);
            }
        } else if (layout === "uint" || layout === "u32") {
            this.vectorWidth = 1;
            this.vectorCount = 1;
        } else {
            const vectorMatch = layout.match(/(?:u?vec)(\d+)/);
            this.vectorWidth = vectorMatch && vectorMatch[1] ? parseInt(vectorMatch[1]) : 1;
            this.vectorCount = 1;
        }
    }

    get usesArray(): boolean {
        return this.vectorCount == 0;
    }

    setNode(node: Node): this {
        this.node = node;
        this.clearCache();
        return this;
    }

    clearCache() {
        this.vectorCache.clear();
        this.wordCache.clear();
    }

    //Assume usesArray to be false
    getVector(vIdx: NumberNode) {
        if (typeof vIdx === "number") {
            const cached = this.vectorCache.get(vIdx);
            if (cached) return cached;

            const vector = this.vectorCount === 1
                ? this.node!
                : (this.node as ArrayNode<"uvec2" | "uvec4">).element(vIdx).toConst();

            this.vectorCache.set(vIdx, vector);
            return vector;
        }

        if (this.vectorCount === 1) {
            return this.node!;
        }

        return (this.node as ArrayNode<"uvec2" | "uvec4">).element(vIdx);
    }

    getBucket(bucketIndex: NumberNode) {
        if (this.usesArray) {
            if (typeof bucketIndex === "number") {
                const cached = this.wordCache.get(bucketIndex);
                if (cached) return cached;

                const word = (this.node as ArrayNode<"uint">).element(bucketIndex).toConst();
                this.wordCache.set(bucketIndex, word);
                return word;
            }

            return (this.node as ArrayNode<"uint">).element(bucketIndex);
        }

        if (typeof bucketIndex === "number") {
            const cached = this.wordCache.get(bucketIndex);
            if (cached) return cached;

            const vector = this.getVector(Math.floor(bucketIndex / this.vectorWidth));
            const wordIndex = bucketIndex % this.vectorWidth;

            if (this.vectorWidth === 1) {
                this.wordCache.set(bucketIndex, vector);
                return vector;
            }

            const word = (vector as any).element(wordIndex);
            this.wordCache.set(bucketIndex, word);
            return word;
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
        }
    }
}
