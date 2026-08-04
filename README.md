# bitpacker

A composable, zero-allocation bit-packing engine for **CPU DataViews** and **GPU WebGPU / Three Shading Language (TSL)** nodes with full TypeScript type inference. It allows you to pack nested structures and custom bitfields tightly into contiguous buffers, with full type safety and zero overhead.

---

## Quick Example

### 1. Define the Schema
```ts
import { Struct, ArrayType, Bit, Uint8, Uint16, Uint32, Align } from "typed-bitpacker";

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
    colors: new ArrayType(new Uint8(), 3), // Array of 3 elements of 8 bits each
    flags: new Bit(4),
    _: new Align(),                    // Align to next 32-bit boundary
    energy: new Uint32()
});
```

### 2. Read & Write on the CPU (`DataViewPacker`)
```ts
import { DataViewPacker } from "bitpacker";

const buffer = new ArrayBuffer(ParticleSchema.stride); // Stride calculated in bytes
const packer = new DataViewPacker(ParticleSchema, buffer, 0, true); // littleEndian = true
const view = packer.view; // Fully typed view (zero allocations on re-bind)

// Write
view.id = 42;
view.velocity.x = 512;
view.colors[0] = 255;
view.flags = 0xF;

// Read
console.log(view.velocity.x); // 512
console.log(view.colors[0]);  // 255
```

### 3. Build Shader Logic on the GPU (`TSLPacker`)
```ts
import { storage } from "three/tsl";
import { TSLPacker } from "typed-bitpacker";

// Wrap a storage buffer uint array node (e.g. StorageBufferNode<"uint">)
const storageNode = storage(bufferAttribute, "uint", count);
const tslPacker = new TSLPacker(ParticleSchema, storageNode);
const tslView = tslPacker.view;

// Access returns a Three.js Node representing the GPU bit-extraction logic
const velocityXNode = tslView.velocity.x; 

// Dynamic array indexing in GPU loops via .element()
Loop((i) => {
    const colorNode = tslView.colors.element(i);
});
```

---

## Alignment Rules

To guarantee that read/write operations map to simple, uniform CPU & GPU arithmetic (avoiding slow, boundary-crossing loads), the layout engine enforces the following alignment rules during offset calculation:

### 1. No-Spill Rule
* No field may cross a bucket boundary. A bucket is a 32 bit alligned region of the data buffer. If a field would cross a bucket boundary, it is instead placed at the start of the next bucket.

### 2. Array packing
* In a bucket there are placed as many elements as possible whithout violating the no-spill rule the remaining space is considered padding and is not used for any other field. The size of the array is calculated with this padding in mind and it is assumed the array starts at a bucket boundary.   
If an array is placed at a non-bucket boundary, the array offset will be shifted so there is no padding requiered in the first bucket and the array will be packed as above for the rest of the buckets the array might span. As so, the offset to reach an element is aditive and independant of the array offset.
