# bitpacker

A composable, zero-allocation bit-packing engine for **CPU DataViews** and **GPU WebGPU / Three Shading Language (TSL)** nodes with full TypeScript type inference. It allows you to pack nested structures and custom bitfields tightly into contiguous buffers with full type safety and maximum runtime throughput.

---

## Quick Example

### 1. Define the Schema
```ts
import { Struct, ArrayType, Bit, Uint16, Uint32, Float16 } from "bitpacker";

// Sub-struct
const Vector3D = new Struct({
    x: new Bit(10), // 10 bits
    y: new Bit(10), // 10 bits
    z: new Bit(12)  // 12 bits -> 32 bits total (1 bucket)
});

// Root Schema (MSB-packed by default)
const ParticleSchema = new Struct({
    id: new Uint16(),
    velocity: Vector3D,
    colors: new ArrayType(new Bit(8), 3), // Array of 3 elements of 8 bits each
    flags: new Bit(4),
    energy: new Uint32()
});
```

Or construct directly from a compact JSON descriptor:
```ts
const schema = Struct.fromJSON({
    id: "u16",
    velocity: {
        x: "u10",
        y: "u10",
        z: "u12"
    },
    colors: ["u8", 3],
    flags: "u4",
    energy: "u32"
});
```

---

### 2. Read & Write on the CPU (`DataViewPacker`)
```ts
import { DataViewPacker } from "bitpacker";

const packer = new DataViewPacker(ParticleSchema);
const buffer = packer.setBuffer(); // Allocates matching ArrayBuffer (or pass existing)
const view = packer.view;          // Fully typed view (zero allocation on re-bind)

// Write properties
view.id = 42;
view.velocity.x = 512;
view.colors.set(0, 255);
view.flags = 0xF;

// Read properties
console.log(view.velocity.x); // 512
console.log(view.colors.get(0));  // 255
```

---

### 3. Iterating Array Views (CPU)

All CPU array views implement standard JavaScript iterables (`Iterable<T>`):

```ts
// Primitive arrays:
for (const color of view.colors) {
    console.log(color);
}
const allColors = [...view.colors]; // [255, 0, 0]

// Struct arrays:
for (const [index, particle] of view.particles.entries()) {
    particle.life += 1;
    particle.size = 10;
}
```

> [!NOTE]
> **Flyweight Cursor Behavior for Struct Arrays**:
> For complex struct arrays, iteration yields a shared flyweight cursor whose internal bit offset updates on each step. Read or mutate fields *during* each loop iteration.
>
> If you need to eagerly collect snapshots of all elements into a JavaScript array, map out the fields:
> ```ts
> const snapshots = Array.from(view.particles, p => ({
>     life: p.life,
>     size: p.size
> }));
> ```

---

### 4. Build Shader Logic on the GPU (`TSLPacker`)
```ts
import { storage } from "three/tsl";
import { TSLPacker } from "bitpacker";

// Wrap a storage buffer uint array node
const storageNode = storage(bufferAttribute, "uint", count);
const tslPacker = new TSLPacker(ParticleSchema, storageNode);
const tslView = tslPacker.view;

// Access returns a Three.js Node representing GPU bit-extraction AST
const velocityXNode = tslView.velocity.x; 

// Dynamic array indexing in GPU loops
Loop((i) => {
    const colorNode = tslView.colors.get(i);
});
```

---

## JSON Serialization

Schemas can be serialized and deserialized with zero data loss:

```ts
const json = ParticleSchema.toJSON();
const restored = Struct.fromJSON(json);
```

| Type | Descriptor | Example |
| :--- | :--- | :--- |
| Unsigned Bit | `"u<N>"` | `"u10"`, `"u32"` |
| Signed Bit | `"i<N>"` | `"i8"`, `"i16"` |
| Half Float | `"f16"` | `"f16"` |
| Single Float | `"f32"` | `"f32"` |
| Array | `[type, length]` | `["u8", 4]`, `[Particle, 16]` |
| Struct | `{ field: type, ... }` | `{ x: "f16", y: "f16" }` |
