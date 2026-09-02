import { DataType, DataTypeKind } from "./type";

export class Bit extends DataType {
    override getKind(): DataTypeKind {
        return DataTypeKind.Bit;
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

    override toJSON(): string {
        return this.signed ? `i${this.SIZE}` : `u${this.SIZE}`;
    }
}

export class SignedBit extends Bit {
    override getKind(): DataTypeKind {
        return DataTypeKind.SignedBit;
    }

    constructor(length: number) {
        super(length, true);
    }

    override toJSON(): string {
        return `i${this.SIZE}`;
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
    override getKind(): DataTypeKind {
        return DataTypeKind.Float16;
    }

    constructor() {
        super();
        this.SIZE = 16;
    }

    override toJSON(): string {
        return "f16";
    }
}

export class Float32 extends DataType {
    override getKind(): DataTypeKind {
        return DataTypeKind.Float32;
    }

    constructor() {
        super();
        this.SIZE = 32;
    }

    override toJSON(): string {
        return "f32";
    }
}