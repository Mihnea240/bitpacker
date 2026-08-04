import { DataType } from "./type.js";

export class Bit extends DataType {
    static readonly kind: string = 'bit';
    override getKind(): string {
        return Bit.kind;
    }

    readonly signed: boolean;

    constructor(length: number, signed = false) {
        super();
        this.SIZE = length;
        this.signed = signed;
        
        if (length < 1 || length > 32) {
            throw new Error("Bit length must be between 1 and 32");
        }
    }
}

export class SignedBit extends Bit {
    static readonly kind: string = 'signed-bit';
    override getKind(): string {
        return SignedBit.kind;
    }

    constructor(length: number) {
        super(length, true);
    }
}

export class Uint8 extends Bit {
   constructor() {
        super(8);
    }
}

export class Uint16 extends Bit {
    constructor() {
        super(16);
    }
}

export class Uint32 extends Bit {
    constructor() {
        super(32);
    }
}

export class Int8 extends SignedBit {
    constructor() {
        super(8);
    }
}

export class Int16 extends SignedBit {
    constructor() {
        super(16);
    }
}

export class Int32 extends SignedBit {
    constructor() {
        super(32);
    }
}

export class Float16 extends DataType {
    static readonly kind: string = 'float16';
    override getKind(): string {
        return Float16.kind;
    }

    constructor() {
        super();
        this.SIZE = 16;
    }
}

export class Float32 extends DataType {
    static readonly kind: string = 'float32';
    override getKind(): string {
        return Float32.kind;
    }

    constructor() {
        super();
        this.SIZE = 32;
    }
}