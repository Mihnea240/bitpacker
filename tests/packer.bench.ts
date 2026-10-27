import { bench, describe } from "vitest";
import { ArrayType, Bit, DataViewPacker, Float32, SignedBit, Struct, Uint16, Uint32Packer } from "../src";

describe("Single Struct Read/Write Throughput", () => {
    const dvSchema = new Struct({
        id: new Bit(10),
        flags: new Bit(6),
        health: new Uint16(),
        pos: new Float32(),
    });
    const u32Schema = dvSchema.clone();

    const dvPacker = new DataViewPacker(dvSchema);
    dvPacker.setBuffer();
    const dvView = dvPacker.view;

    const u32Packer = new Uint32Packer(u32Schema);
    u32Packer.setBuffer();
    const u32View = u32Packer.view;

    let sink = 0;

    bench("Uint32Packer (1,000 cycles = 8,000 ops)", () => {
        for (let i = 0; i < 1000; i++) {
            u32View.id = i;
            u32View.flags = i;
            u32View.health = i;
            u32View.pos = 3.14;
            sink = (sink + u32View.id + u32View.flags + u32View.health + (u32View.pos | 0)) | 0;
        }
    });

    bench("DataViewPacker (1,000 cycles = 8,000 ops)", () => {
        for (let i = 0; i < 1000; i++) {
            dvView.id = i;
            dvView.flags = i;
            dvView.health = i;
            dvView.pos = 3.14;
            sink = (sink + dvView.id + dvView.flags + dvView.health + (dvView.pos | 0)) | 0;
        }
    });
});

describe("Sequential Buffer Scan (1,000 Structs in Contiguous Buffer)", () => {
    const COUNT = 1000;

    const dvSchema = new Struct({
        x: new SignedBit(12),
        y: new SignedBit(12),
        flags: new Bit(8),
        energy: new Float32(),
    });
    const u32Schema = dvSchema.clone();

    const stride = dvSchema.bucketStride * 4;
    const dvBuffer = new ArrayBuffer(COUNT * stride);
    const u32Buffer = new ArrayBuffer(COUNT * stride);

    const dvPacker = new DataViewPacker(dvSchema);
    dvPacker.setBuffer(dvBuffer);
    const dvView = dvPacker.view;

    const u32Packer = new Uint32Packer(u32Schema);
    u32Packer.setBuffer(u32Buffer);
    const u32View = u32Packer.view;

    let sink = 0;

    bench("DataViewPacker (1,000 structs scan)", () => {
        for (let i = 0; i < COUNT; i++) {
            dvPacker.setBaseOffset(i * stride);
            dvView.x = i;
            dvView.y = -i;
            dvView.flags = i & 255;
            dvView.energy = i * 0.5;
            sink = (sink + dvView.x + dvView.y + dvView.flags + (dvView.energy | 0)) | 0;
        }
    });

    bench("Uint32Packer (1,000 structs scan)", () => {
        for (let i = 0; i < COUNT; i++) {
            u32Packer.setBaseOffset(i * stride);
            u32View.x = i;
            u32View.y = -i;
            u32View.flags = i & 255;
            u32View.energy = i * 0.5;
            sink = (sink + u32View.x + u32View.y + u32View.flags + (u32View.energy | 0)) | 0;
        }
    });
});

describe("Nested Struct Array Iteration (64 Elements)", () => {
    const Particle = new Struct({
        x: new Bit(10),
        y: new Bit(10),
        life: new Bit(12),
    });

    const dvSchema = new Struct({
        particles: new ArrayType(Particle.clone(), 64),
    });
    const u32Schema = dvSchema.clone();

    const dvPacker = new DataViewPacker(dvSchema);
    dvPacker.setBuffer();
    const dvView = dvPacker.view;

    const u32Packer = new Uint32Packer(u32Schema);
    u32Packer.setBuffer();
    const u32View = u32Packer.view;

    let sink = 0;

    bench("DataViewPacker (iterate & update 64 structs)", () => {
        for (const p of dvView.particles) {
            p.life = (p.life + 1) & 0xfff;
            sink = (sink + p.x + p.y + p.life) | 0;
        }
    });

    bench("Uint32Packer (iterate & update 64 structs)", () => {
        for (const p of u32View.particles) {
            p.life = (p.life + 1) & 0xfff;
            sink = (sink + p.x + p.y + p.life) | 0;
        }
    });
});

