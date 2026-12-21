# bitpacker

Bit-packing engine for typed binary buffers on the CPU (`Uint32Array`, `DataView`) and GPU (`three/tsl` WebGPU storage buffers) with TypeScript type inference.

---

## Installation

Install directly from GitHub:

```bash
# Pinned version (recommended)
npm install github:<username>/bitpacker#v2.0.0

# Bleeding-edge from main
npm install github:<username>/bitpacker
```

For GPU shader support (`TSLPacker`), `three` is an optional peer dependency:

```bash
npm install three
```

---

## Memory Model & Packing Schema

Memory is divided into contiguous 32-bit words (buckets). Packing operates under deterministic rules:

### 32-Bit Bucket Boundary Rule
No field crosses a 32-bit bucket boundary. Every field read and write is contained entirely within a single 32-bit word.

If a field of `N` bits requires more space than remains in the current bucket (`32 - (offset & 31) < N`), it spills to bit 0 of the next bucket (`(1 + (offset >> 5)) << 5`). Unused bits at the end of the previous bucket become padding.

```
Bucket 0 (32 bits):
[ a (3 bits) | b (29 bits) ] -> fills bucket 0

Bucket 1 (32 bits):
[ c (12 bits) | padding (20 bits) ] -> d needs 25 bits, only 20 left in bucket 1

Bucket 2 (32 bits):
[ d (25 bits) | padding (7 bits) ]
```

### Sequential from-0 Packing
Fields pack sequentially from bit offset `0`. A field's offset is `prev.offset + prev.SIZE` unless bucket spilling advances it to the next boundary.

The `SIZE` (bits), `bucketStride` (32-bit words), and `stride` (bytes) of a struct describe its **0-offset packing variant** (calculated assuming a base offset of 0). When a sub-struct is nested inside another struct at a mid-bucket offset, its fields pack from that relative offset, but its standalone `.SIZE` property always reflects its 0-offset configuration.

### Array Alignment & Bucket Fitting
Arrays (`ArrayType`) follow deterministic alignment rules:
1. **Initial Boundary Check**: If the remaining space in the bucket cannot fit at least one element (`space < elemSize`), the array starts at the next 32-bit boundary.
2. **Bucket Pre-Padding**: If the bucket has room for elements but leaves a remainder that does not divide evenly (`space % elemSize !== 0`), the start offset shifts forward by `space % elemSize`. This guarantees elements pack flush against the bucket boundary without fractional leftover bits.
3. **Element Striding**:
   - `elementsPerBucket = Math.floor(32 / elemSize) || 1`
   - `leftOverInBucket = (bucketsPerElement * 32) - (elemSize * elementsPerBucket)`
   Elements never straddle bucket boundaries. Leftover bits at the end of each bucket are skipped automatically.

---

## Packers

- **`Uint32Packer`**: Generates inlined property accessors targeting a `Uint32Array`. Little-endian native.
- **`DataViewPacker`**: Generates inlined property accessors targeting a `DataView`. Supports configurable endianness (`littleEndian: boolean`).
- **`TSLPacker`**: Emits Three Shading Language AST expression nodes (`three/tsl`) for WebGPU shaders. Binds to vector nodes (`uint`, `uvec2`, `uvec4`), arrays of vectors (`array<uvec4, N>`), or raw uint storage arrays (`array<uint, N>`) via `setNode(node)`.

### TSL Storage Layouts & Node Binding
`TSLPacker` maps bitfields onto GPU register nodes via `TSLStorageAccessor`. A struct can be backed by:
1. **Single Vectors (`uint`, `uvec2`, `uvec4`)**: For structs up to 4 words (128 bits), words are indexed via vector component elements (`[0]`, `[1]`, `[2]`, `[3]`). Suitable for vertex attributes, uniforms, or inline expressions.
2. **Array of Vectors (`array<uvec4, N>`)**: For multi-word structs packed across 128-bit vector chunks.
3. **Flat Uint Arrays (`array<uint, N>`)**: For raw 32-bit unsigned integer storage buffers.

By default, `new TSLPacker(struct)` infers the optimal layout: structs up to 4 words use `uint`, `uvec2`, or `uvec4`; larger structs use `array<uvec4, N>`. Pass `useArray = true` to force a flat uint array.

> [!WARNING]
> **Read-Only GPU Operations**: `TSLPacker` currently only supports **reading** bitfields on the GPU (via WebGPU / WGSL bit extraction). Writing or packing bitfields directly inside shaders (e.g. compute shader bit insertion) is not currently supported. Pack and mutate data on the CPU using `Uint32Packer` or `DataViewPacker` before uploading to GPU storage buffers or vertex attributes.

### Benchmarks
Benchmark suites measuring throughput across single-struct operations, buffer scanning, and array iterations are located in `tests/packer.bench.ts`. They can be run using:

```bash
npm run bench
```

---

## Examples

### 1. Defining a Schema

```ts
import { Struct, ArrayType, Bit, SignedBit, Uint16, Uint32, Float16, Float32 } from "bitpacker";

const Transform = new Struct({
    x: new Float16(),
    y: new Float16(),
    z: new Float16(),
});

const Entity = new Struct({
    id: new Bit(10),
    flags: new Bit(6),
    health: new Uint16(),
    transform: Transform,
    inventory: new ArrayType(new Bit(8), 4),
    energy: new Float32(),
});
```

Using JSON descriptors:
```ts
const Entity = Struct.fromJSON({
    id: "u10",
    flags: "u6",
    health: "u16",
    transform: {
        x: "f16",
        y: "f16",
        z: "f16",
    },
    inventory: ["u8", 4],
    energy: "f32",
});
```

### 2. CPU Read & Write (`Uint32Packer` & `DataViewPacker`)

```ts
import { Uint32Packer } from "bitpacker";

const packer = new Uint32Packer(Entity);
const buffer = packer.setBuffer(); // Allocates matching ArrayBuffer, or pass an existing one
const view = packer.view;

// Property access invokes JIT-compiled accessors directly
view.id = 512;
view.flags = 0b1011;
view.health = 100;
view.transform.x = 1.5;
view.inventory.set(0, 255);

console.log(view.id); // 512
console.log(view.transform.x); // 1.5
console.log(view.inventory.get(0)); // 255
```

For big-endian buffers, use `DataViewPacker`:
```ts
import { DataViewPacker } from "bitpacker";

const packer = new DataViewPacker(Entity, /* packMsbFirst = */ true, /* littleEndian = */ false);
packer.setBuffer(buffer);
```

### 3. Sequential Buffer Scanning

To iterate through multiple packed records in a single contiguous buffer without allocating new view objects, update the base offset on the flyweight view:

```ts
const COUNT = 1000;
const stride = Entity.bucketStride * 4;
const buffer = new ArrayBuffer(COUNT * stride);

const packer = new Uint32Packer(Entity);
packer.setBuffer(buffer);

for (let i = 0; i < COUNT; i++) {
    packer.setBaseOffset(i * stride);
    packer.view.id = i;
    packer.view.transform.x = i * 0.5;
}
```

### 4. Array Iteration

Array views implement `Iterable<T>`:

```ts
// Primitive arrays:
for (const item of view.inventory) {
    console.log(item);
}
const items = [...view.inventory];

// Struct arrays:
for (const [index, particle] of view.particles.entries()) {
    particle.life += 1;
}
```

> [!NOTE]
> For arrays of structs, iteration uses a reusable flyweight cursor whose internal bit offset updates on each step. Read or mutate fields during the loop iteration. To collect snapshots, map the fields:
> ```ts
> const snapshots = Array.from(view.particles, p => ({ life: p.life, size: p.size }));
> ```

### 5. GPU Shader Logic (`TSLPacker`)

> [!NOTE]
> GPU access is read-only. Accessing struct properties or calling array `.get(index)` emits TSL AST expressions that extract bits on the fly.

```ts
import { attribute, storage, uvec4 } from "three/tsl";
import { TSLPacker, TSLStorageAccessor } from "bitpacker";

// 1. Single Vector Node (e.g. vertex attribute or uniform)
const tslPacker = new TSLPacker(Entity); // Inferred layout: uvec4 or array<uvec4, N>
tslPacker.setNode(attribute("packedEntity", "uvec4"));

const tslView = tslPacker.view;
const x = tslView.transform.x; // TSL expression node extracting bits from the vector element ([i])

// Re-bind to a local or computed vector node:
tslPacker.setNode(uvec4(0x12345678, 0x9abcdef0, 0x0000ffff, 0x11223344));

// 2. Multi-word Struct via Array of Vectors
const multiWordPacker = new TSLPacker(Entity, new TSLStorageAccessor("array<uvec4, 3>"));
multiWordPacker.setNode(storageBuffer.element(instanceIndex));

// 3. Flat Uint Storage Buffer
const flatPacker = new TSLPacker(
    Entity,
    TSLStorageAccessor.fromStruct(Entity, /* useArray = */ true)
);
flatPacker.setNode(storage(bufferAttribute, "uint", count));

// Dynamic array indexing in GPU loops:
Loop((i) => {
    const itemNode = flatPacker.view.inventory.get(i);
});
```

### 6. JSON Descriptors

| Type | Descriptor | Example |
| :--- | :--- | :--- |
| Unsigned Bit | `"u<N>"` | `"u10"`, `"u32"` |
| Signed Bit | `"i<N>"` | `"i8"`, `"i16"` |
| Half Float | `"f16"` | `"f16"` |
| Single Float | `"f32"` | `"f32"` |
| Array | `[type, length]` | `["u8", 4]`, `[Particle, 16]` |
| Struct | `{ field: type, ... }` | `{ x: "f16", y: "f16" }` |
