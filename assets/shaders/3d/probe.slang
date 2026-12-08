module probe;
import hash_table;

static const Key NUM_BITS = 18;
static const Key MASK = (1 << NUM_BITS) - 1;
static const int OFFSET = 1 << 17;

public Key encode_probe(int3 cell, uint lod) {
    var c = uint64_t3(uint3(cell + OFFSET)) & MASK;
    return (uint64_t(lod) << (NUM_BITS * 3)) | (c.z << (NUM_BITS * 2)) | (c.y << (NUM_BITS)) | c.x;
}

public int4 decode_probe(Key key) {
    let cell = int3(
        uint(key & MASK),
        uint((key >> (NUM_BITS)) & MASK),
        uint((key >> (NUM_BITS * 2)) & MASK)
    ) - OFFSET;
    return int4(cell, int(key >> (NUM_BITS * 3)));
}

public int3 quantize(float3 position, float spacing) {
    return int3(floor(position / spacing));
}

public float3 cell_center(int3 cell, float spacing) {
    return (float3(cell) + 0.5) * spacing;
}

public float calculate_spacing(float base, uint cascade, uint lod) {
    return base * (1u << (cascade + lod));
}
