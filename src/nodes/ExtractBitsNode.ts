import type Node from 'three/src/nodes/core/Node.js';
import type NodeBuilder from 'three/src/nodes/core/NodeBuilder.js';
import TempNode from 'three/src/nodes/core/TempNode.js';
import { uint } from 'three/src/nodes/TSL.js';

export class ExtractBitsNode extends TempNode {
    public valNode: Node;
    public offsetNode: Node;
    public countNode: Node;
    public isSigned: boolean;

    static get type() {
        return 'ExtractBitsNode';
    }

    constructor(valNode: Node, offsetNode: Node, countNode: Node, isSigned = false) {
        super();
        this.valNode = valNode;
        this.offsetNode = offsetNode;
        this.countNode = countNode;
        this.isSigned = isSigned;
    }

    override generateNodeType(builder: NodeBuilder): string {
        return this.isSigned ? 'int' : 'uint';
    }

    override generate(builder: NodeBuilder): string {
        const isWebGL = (builder.renderer.backend as any).isWebGLBackend === true;

        const valSnippet = this.valNode.build(builder, 'uint');
        const offsetSnippet = this.offsetNode.build(builder, 'uint');
        const countSnippet = this.countNode.build(builder, 'uint');

        if (isWebGL) {
            if (this.isSigned) {
                return `( ( int( ${valSnippet} ) << ( 32u - ${offsetSnippet} - ${countSnippet} ) ) >> ( 32u - ${countSnippet} ) )`;
            } else {
                const mask = `( ( 1u << ${countSnippet} ) - 1u )`;
                return `( ( ${valSnippet} >> ${offsetSnippet} ) & ${mask} )`;
            }
        } else {
            if (this.isSigned) {
                return `extractBits( bitcast<i32>( ${valSnippet} ), ${offsetSnippet}, ${countSnippet} )`;
            } else {
                return `extractBits( ${valSnippet}, ${offsetSnippet}, ${countSnippet} )`;
            }
        }
    }
}

export const extractBits = (
    valNode: Node,
    offsetNode: Node | number,
    countNode: Node | number,
    isSigned = false
): ExtractBitsNode => {
    const offset = typeof offsetNode === 'number' ? uint(offsetNode) : offsetNode;
    const count = typeof countNode === 'number' ? uint(countNode) : countNode;
    return new ExtractBitsNode(valNode, offset, count, isSigned);
};
