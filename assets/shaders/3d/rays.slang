import common_3d;
import pbr;
import hash_table;
import probe;

struct CountC0RaysPushConstant {
    HashTable table;
    FrameData* frame_data;
    CascadesSettings* settings;
    Atomic<uint>* num_rays;
    uint depth_id;
    uint width;
    uint height;
}

[[vk::binding(2, 0)]] Texture2D textures[];

[shader("compute")]
[numthreads(8, 8)]
void count_c0_rays(uint3 dispatchThreadID : SV_DispatchThreadID, uniform CountC0RaysPushConstant pc) {
    uint2 local = dispatchThreadID.xy;
    uint2 size = uint2(pc.width, pc.height);
    if (any(local >= size)) return;

    int3 pixel = int3(local, 0);
    float depth = textures[pc.depth_id].Load(pixel).x;

    if (depth == 0.0) return;

    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(pc.frame_data.inv_view_proj, clip);
    world.xyz /= world.w;
    
    float3 distance = abs(world.xyz - pc.frame_data.camera_pos);
    float largest = max(distance.x, max(distance.y, distance.z));
    uint lod = uint(ceil(max(log2(largest / pc.settings.base_lod_radius), 0)));

    float spacing = calculate_spacing(pc.settings.base_spacing, 0, lod);
    Key key = encode_probe(quantize(world.xyz, spacing), lod);

    uint32_t index = pc.table.get(key);
    if (index == uint32_t::maxValue) return;

    pc.num_rays[index].add(1);
}

struct CountRaysPushConstant {
    HashTable lower_table;
    HashTable higher_table;
    uint* lower_num_rays;
    Atomic<uint>* higher_num_rays;
    DispatchCommand* command;
}

[shader("compute")]
[numthreads(PROBE_GROUP)]
void count_rays(uint3 dispatchThreadID : SV_DispatchThreadID, uniform CountRaysPushConstant pc) {
    uint lower_index = dispatchThreadID.x;
    if (lower_index >= pc.command.count) return;

    Key lower_key = pc.lower_table.get_key(lower_index);
    if (lower_key == Key::maxValue) return;
    int4 lower_probe = decode_probe(lower_key);

    Key key = encode_probe(lower_probe.xyz >> 1, lower_probe.w);

    uint32_t higher_index = pc.higher_table.get(key);
    if (higher_index == uint32_t::maxValue) return;

    pc.higher_num_rays[higher_index].add(pc.lower_num_rays[lower_index]);
}

struct OffsetsTopPushConstant {
    DispatchCommand* command;
    uint* num_rays;
    Atomic<uint>* global_offset;
    uint* offsets;
}

[shader("compute")]
[numthreads(PROBE_GROUP)]
void offsets_top(uint3 dispatchThreadID : SV_DispatchThreadID, uniform OffsetsTopPushConstant pc) {
    uint index = dispatchThreadID.x;
    if (index >= pc.command.count) return;

    pc.offsets[index] = pc.global_offset.add(pc.num_rays[index]);
}

struct OffsetsPushConstant {
    HashTable lower_table;
    HashTable higher_table;
    DispatchCommand* command;
    uint* lower_num_rays;
    uint* global_offset;
    uint* higher_offsets;
    uint* lower_offsets;
}

[shader("compute")]
[numthreads(PROBE_GROUP)]
void offsets(uint3 dispatchThreadID : SV_DispatchThreadID, uniform OffsetsPushConstant pc) {
    uint higher_index = dispatchThreadID.x;
    if (higher_index >= pc.command.count) return;

    Key higher_key = pc.higher_table.get_key(higher_index);
    if (higher_key == Key::maxValue) return;
    int4 higher_probe = decode_probe(higher_key);

    uint local_offset = pc.higher_offsets[higher_index];

    int3 base = higher_probe.xyz << 1;
    for (uint i = 0; i < 8; i++) {
        int3 corner = int3(i & 1, (i >> 1) & 1, i >> 2);
        int3 cell = base + corner;
        Key lower_key = encode_probe(cell, higher_probe.w);
        uint lower_index = pc.lower_table.get(lower_key);
        if (lower_index == uint32_t::maxValue) continue;
        pc.lower_offsets[lower_index] = local_offset;
        local_offset += pc.lower_num_rays[lower_index];
    }
}

struct Vertex {
    float3 position;
    float3 normal;
    float2 tex_coord_0;
    float2 tex_coord_1;
    float4 tangent;
}

static const uint VERTEX_FLOATS = 14;

Vertex get_vertex(float* vertices, uint i) {
    Vertex out;
    float* vertex = vertices + i * VERTEX_FLOATS;
    out.position = float3(vertex[0], vertex[1], vertex[2]);
    out.normal = float3(vertex[3], vertex[4], vertex[5]);
    out.tex_coord_0 = float2(vertex[6], vertex[7]);
    out.tex_coord_1 = float2(vertex[8], vertex[9]);
    out.tangent = float4(vertex[10], vertex[11], vertex[12], vertex[13]);
    return out;
}


struct RayGenPushConstant {
    HashTable table;
    FrameData* frame_data;
    CascadesSettings* settings;
    Atomic<uint>* offsets;
    uint64_t tlas_address;
    Geometry* geometries;
    Primitive* primitives;
    uint32_t* indices;
    float* vertex_floats;
    uint depth_id;
    uint normal_id;
    uint width;
    uint height;
}

[shader("compute")]
[numthreads(8, 8)]
void generate(uint3 dispatchThreadID : SV_DispatchThreadID, uniform RayGenPushConstant pc) {
    uint2 local = dispatchThreadID.xy;
    uint2 size = uint2(pc.width, pc.height);
    if (any(local >= size)) return;

    int3 pixel = int3(local, 0);
    float depth = textures[pc.depth_id].Load(pixel).x;

    if (depth == 0.0) return;

    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(pc.frame_data.inv_view_proj, clip);
    world.xyz /= world.w;

    float2 normal_encoded = textures[pc.normal_id].Load(pixel).xy;
    float3 normal = oct_decode(normal_encoded);

    float3 distance = abs(world.xyz - pc.frame_data.camera_pos);
    float largest = max(distance.x, max(distance.y, distance.z));
    uint lod = uint(ceil(max(log2(largest / pc.settings.base_lod_radius), 0)));

    float spacing = calculate_spacing(pc.settings.base_spacing, 0, lod);
    Key key = encode_probe(quantize(world.xyz, spacing), lod);

    uint32_t index = pc.table.get(key);
    if (index == uint32_t::maxValue) return;
    uint offset = pc.offsets[index].add(1);

    float2 r2 = r2(offset);
    float3 dir = decode_dir(r2);
    dir = dir * sign(dir * normal);

    RaytracingAccelerationStructure tlas = RaytracingAccelerationStructure(pc.tlas_address);

    RayDesc ray;
    ray.Origin = world.xyz;
    ray.Direction = dir;
    ray.TMin = 0.0;
    ray.TMax = asfloat(0x7F7FFFFF); // massive

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_NON_OPAQUE> query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, ray);

    while (query.Proceed()) {}

    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float hit_t = query.CommittedRayT();
        float2 hit_bary = query.CommittedRayBarycentrics(); // b1 & b2
        uint hit_inst = query.CommittedInstanceID();
        uint hit_prim = query.CommittedPrimitiveIndex();
        float3x4 hit_world = query.CommittedObjectToWorld3x4();

        Geometry geometry = pc.geometries[hit_inst];
        Primitive primitive = pc.primitives[geometry.primitive];

        uint tri_base = primitive.first_index + 3 * hit_prim;
        uint3 tri = uint3(pc.indices[tri_base], pc.indices[tri_base + 1], pc.indices[tri_base + 2]) + primitive.vertex_offset;

        Vertex v0 = get_vertex(pc.vertex_floats, tri.x);
        Vertex v1 = get_vertex(pc.vertex_floats, tri.y);
        Vertex v2 = get_vertex(pc.vertex_floats, tri.z);

        float3 weights = float3(1.0 - hit_bary.x - hit_bary.y, hit_bary.x, hit_bary.y);
    }
}