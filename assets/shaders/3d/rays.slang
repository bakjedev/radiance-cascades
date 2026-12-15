import common_3d;
import pbr;
import hash_table;
import probe;

struct CountC0RaysPushConstant {
    HashTable table;
    FrameAddresses* frame_addr;
    CascadesSettings* settings;
    Atomic<uint>* num_rays;
    GBuffer* g_buffer;
}

[[vk::binding(2, 0)]] Texture2D textures[];
[[vk::binding(3, 0)]] SamplerState samplers[];

[shader("compute")]
[numthreads(8, 8)]
void count_c0_rays(uint3 dispatchThreadID : SV_DispatchThreadID, uniform CountC0RaysPushConstant pc) {
    uint2 local = dispatchThreadID.xy;
    uint2 size = uint2(pc.frame_addr.frame_data.window_width, pc.frame_addr.frame_data.window_height);
    if (any(local >= size)) return;

    int3 pixel = int3(local, 0);
    float depth = textures[pc.g_buffer.depth].Load(pixel).x;

    if (depth == 0.0) return;

    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(pc.frame_addr.frame_data.inv_view_proj, clip);
    world.xyz /= world.w;
    
    float3 distance = abs(world.xyz - pc.frame_addr.frame_data.camera_pos);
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

struct Attributes {
    float3 pos;
    float3 normal;
    float2 uv;
    float2 uv1;
    float4 tangent;
    Material material;
}

struct RaySurfaceSampler {
    uint textures_id;
    uint samplers_id;
    float4 sample(uint texture_idx, uint sampler_idx, float2 uv) {
        return textures[NonUniformResourceIndex(textures_id + texture_idx)].SampleLevel(samplers[NonUniformResourceIndex(samplers_id + sampler_idx)], uv, 2);
    }
}

Surface create_surface(Attributes att, RaySurfaceSampler sampler) {
    float4 albedo = att.material.base_color;
    Texture albedo_tex;
    if (try_get_texture(att.material.albedo_tex, albedo_tex))
    {
        float2 uv = albedo_tex.uv == 0 ? att.uv : att.uv1;
        albedo *= sampler.sample(albedo_tex.index, albedo_tex.sampler, uv);
    }

    float3 N = normalize(att.normal);
    float3 T = normalize(att.tangent.xyz - N * dot(N, att.tangent.xyz));
    float3 B = cross(N, T) * att.tangent.w;

    float3 normal = float3(0.5, 0.5, 1.0);
    Texture normal_tex;
    if (try_get_texture(att.material.normal_tex, normal_tex))
    {
        float2 uv = normal_tex.uv == 0 ? att.uv : att.uv1;
        normal = sampler.sample(normal_tex.index, normal_tex.sampler, uv).xyz;
    }
    normal = normal * 2.0 - 1.0;
    normal.xy *= att.material.normal_scale;
    float3 normal_ws = normalize(normal.x * T + normal.y * B + normal.z * N);

    float2 metal_roughness = 1.0;
    Texture metal_rough_tex;
    if (try_get_texture(att.material.metal_roughness_tex, metal_rough_tex))
    {
        float2 uv = metal_rough_tex.uv == 0 ? att.uv : att.uv1;
        metal_roughness = sampler.sample(metal_rough_tex.index, metal_rough_tex.sampler, uv).bg;
    }
    metal_roughness.x *= att.material.metallic;
    metal_roughness.y *= att.material.roughness;

    float occlusion = 1.0;
    Texture occlusion_tex;
    if (try_get_texture(att.material.occlusion_tex, occlusion_tex))
    {
        float2 uv = occlusion_tex.uv == 0 ? att.uv : att.uv1;
        float value = sampler.sample(occlusion_tex.index, occlusion_tex.sampler, uv).r;
        occlusion = 1.0 + att.material.occlusion_scale * (value - 1.0);
    }

    float3 emissive = 1.0;
    Texture emissive_tex;
    if (try_get_texture(att.material.emissive_tex, emissive_tex))
    {
        float2 uv = emissive_tex.uv == 0 ? att.uv : att.uv1;
        emissive = sampler.sample(emissive_tex.index, emissive_tex.sampler, uv).rgb;
    }
    emissive *= att.material.emissive_color;

    Surface surface;
    surface.position = att.pos;
    surface.normal = normal_ws;
    surface.color = albedo.xyz;
    surface.metallic = metal_roughness.x;
    surface.roughness = metal_roughness.y;
    surface.ao = occlusion;
    surface.emissive = emissive;

    return surface;
}

struct SceneGeometry {
    Primitive* primitives;
    uint32_t* indices;
    float* vertex_floats;
}

struct RayHit {
    float3 radiance;
    uint probe;
    float2 dir;
    uint cascade;
    uint pad;
}

struct Ray {
    float3 origin;
    uint probe;
    float3 direction;
    uint pixel_lod; // x: 14, y: 14, lod: 4
}

uint pack_pixel_lod(uint2 pixel, uint lod) {
    return pixel.x | (pixel.y << 14) | (lod << 28);
}

uint2 unpack_pixel(uint packed) {
    return uint2(packed & 0x3FFF, (packed >> 14) & 0x3FFF); // 0x3FFF == max number with 14 bits
}

uint unpack_lod(uint packed) {
    return packed >> 28;
}

struct RayGenPushConstant {
    HashTable table;
    FrameAddresses* frame_addr;
    CascadesSettings* settings;
    Atomic<uint>* offsets;
    GBuffer* g_buffer;
    Ray* ray_desc;
    Atomic<uint>* ray_count;
}

[shader("compute")]
[numthreads(8, 8)]
void generate(uint3 dispatchThreadID : SV_DispatchThreadID, uniform RayGenPushConstant pc) {
    uint2 local = dispatchThreadID.xy;
    uint2 size = uint2(pc.frame_addr.frame_data.window_width, pc.frame_addr.frame_data.window_height);
    if (any(local >= size)) return;

    int3 pixel = int3(local, 0);
    float depth = textures[pc.g_buffer.depth].Load(pixel).x;

    if (depth == 0.0) return;

    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(pc.frame_addr.frame_data.inv_view_proj, clip);
    world.xyz /= world.w;

    float2 normal_encoded = textures[pc.g_buffer.normal].Load(pixel).xy;
    float3 normal = oct_decode(normal_encoded);

    float3 camera_pos = pc.frame_addr.frame_data.camera_pos;
    float3 distance = abs(world.xyz - camera_pos);
    float largest = max(distance.x, max(distance.y, distance.z));
    uint lod = uint(ceil(max(log2(largest / pc.settings.base_lod_radius), 0)));

    float spacing = calculate_spacing(pc.settings.base_spacing, 0, lod);
    Key key = encode_probe(quantize(world.xyz, spacing), lod);

    uint32_t index = pc.table.get(key);
    if (index == uint32_t::maxValue) return;
    uint offset = pc.offsets[index].add(1);

    float2 r2 = r2(offset);
    float3 dir = decode_dir(r2);
    dir = dot(dir, normal) < 0.0 ? -dir : dir;

    Ray ray;
    ray.origin = world.xyz + (camera_pos - world.xyz) * 0.0001; // anti self intersection
    ray.direction = dir;
    ray.pixel_lod = pack_pixel_lod(local, lod);
    ray.probe = index;

    uint slot = pc.ray_count.add(1);
    pc.ray_desc[slot] = ray;
}

public static const uint RAY_GROUP = 64;

struct RayIndirectPushConstant {
    DispatchCommand* command;
}

[shader("compute")]
[numthreads(1)]
void set_ray_indirect(uint3 dispatchThreadID : SV_DispatchThreadID, uniform RayIndirectPushConstant pc) {
    uint groups = (pc.command.count + RAY_GROUP - 1) / RAY_GROUP;
    pc.command.x = min(groups, 65535u);
    pc.command.y = 1;
    pc.command.z = 1;
}


struct TracePushConstant {
    DispatchCommand* command;
    Ray* ray_desc;
    FrameAddresses* frame_addr;
    CascadesSettings* settings;
    Light* lights;
    uint64_t tlas_address;
    Geometry* geometries;
    SceneGeometry* scene_geometry;
    Material* materials;
    RayHit* ray_hit;
    uint textures_id;
    uint samplers_id;
}

[shader("compute")]
[numthreads(RAY_GROUP)]
void trace(uint3 dispatchThreadID : SV_DispatchThreadID, uniform TracePushConstant pc) {
    uint index = dispatchThreadID.x;
    if (index >= pc.command.count) return;
    Ray ray = pc.ray_desc[index];
    uint2 pixel = unpack_pixel(ray.pixel_lod);
    uint lod = unpack_lod(ray.pixel_lod);

    float spacing = calculate_spacing(pc.settings.base_spacing, 0, lod);

    RaytracingAccelerationStructure tlas = RaytracingAccelerationStructure(pc.tlas_address);

    RayDesc desc;
    desc.Origin = ray.origin;
    desc.Direction = ray.direction;
    desc.TMin = 0.0;
    desc.TMax = asfloat(0x7F7FFFFF); // massive

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_NON_OPAQUE> query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, desc);

    while (query.Proceed()) {}

    float3 radiance = 0.0;
    uint last_cascade = pc.settings.cascades - 1;
    uint cascade = 0;
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float hit_t = query.CommittedRayT();
        float2 hit_bary = query.CommittedRayBarycentrics(); // b1 & b2
        uint hit_inst = query.CommittedInstanceID();
        uint hit_prim = query.CommittedPrimitiveIndex();
        float3x4 hit_o2w = query.CommittedObjectToWorld3x4();
        float3x4 hit_w2o = query.CommittedWorldToObject3x4();
        float3x3 o2w3 = float3x3(hit_o2w);
        float3x3 w2o3 = float3x3(hit_w2o);

        Geometry geometry = pc.geometries[hit_inst];
        SceneGeometry* scene = pc.scene_geometry;
        Primitive primitive = scene.primitives[geometry.primitive];

        uint tri_base = primitive.first_index + 3 * hit_prim;
        uint3 tri = uint3(scene.indices[tri_base], scene.indices[tri_base + 1], scene.indices[tri_base + 2]) + primitive.vertex_offset;

        Vertex v0 = get_vertex(scene.vertex_floats, tri.x);
        Vertex v1 = get_vertex(scene.vertex_floats, tri.y);
        Vertex v2 = get_vertex(scene.vertex_floats, tri.z);

        Material material = pc.materials[geometry.material];

        float3 weights = float3(1.0 - hit_bary.x - hit_bary.y, hit_bary.x, hit_bary.y);

        float3 pos = v0.position * weights.x + v1.position * weights.y + v2.position * weights.z;
        float3 normal = v0.normal * weights.x + v1.normal * weights.y + v2.normal * weights.z;
        float4 tangent = v0.tangent * weights.x + v1.tangent * weights.y + v2.tangent * weights.z;

        Attributes attributes;
        attributes.uv = v0.tex_coord_0 * weights.x + v1.tex_coord_0 * weights.y + v2.tex_coord_0 * weights.z;
        attributes.uv1 = v0.tex_coord_1 * weights.x + v1.tex_coord_1 * weights.y + v2.tex_coord_1 * weights.z;
        attributes.material = material;

        attributes.pos = mul(hit_o2w, float4(pos, 1.0));
        attributes.normal = normalize(mul(normal, w2o3));
        bool mirrored = determinant(o2w3) < 0.0;
        attributes.tangent = float4(normalize(mul(o2w3, tangent.xyz)), ((tangent.w < 0.0) != mirrored) ? -1.0 : 1.0);

        Surface surface = create_surface(attributes, RaySurfaceSampler(pc.textures_id, pc.samplers_id));
        Shadows shadows = {pc.frame_addr.cascaded_shadows, float2(pixel)};
        radiance = shade(surface, -ray.direction, pc.frame_addr.frame_data, pc.frame_addr.lights_data, pc.lights, TraceBRDF(), shadows);

        // length of c0 interval in cells
        float len = sqrt(float(pc.settings.base_dirs) / (4.0 * PI));
        float end = len * spacing;
        while(cascade < last_cascade && hit_t > end) {
            end *= 4.0;
            cascade += 1;
        }
    } else {
        cascade = last_cascade;
    }

    RayHit* hit = pc.ray_hit + index;
    hit.radiance = radiance;
    hit.probe = ray.probe;
    hit.cascade = cascade;
    hit.dir = encode_dir(ray.direction);
}