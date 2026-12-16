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

    float4 world = get_world_from_depth(depth, pc.frame_addr.frame_data.inv_view_proj, local, size);

    uint lod = get_lod(world.xyz, pc.frame_addr.frame_data.camera_pos, pc.settings.base_lod_radius);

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

uint find_cascade(float t, uint base_dir_res, float spacing, uint last_cascade) {
    uint cascade = 0;
    uint base_dirs = 2 * base_dir_res * base_dir_res;
    float len = sqrt(float(base_dirs) / (4.0 * PI)); // length of c0 interval in cells
    float end = len * spacing;
    while(cascade < last_cascade && t > end) {
        end *= 4.0;
        cascade += 1;
    }
    return cascade;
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

struct RayGenPushConstant {
    HashTable table;
    FrameAddresses* frame_addr;
    CascadesSettings* settings;
    Light* lights;
    Atomic<uint>* offsets;
    uint64_t tlas_address;
    Geometry* geometries;
    SceneGeometry* scene_geometry;
    Material* materials;
    GBuffer* g_buffer;
    RayHit* ray_hit;
    uint textures_id;
    uint samplers_id;
}

[shader("compute")]
[numthreads(8, 8)]
void generate(uint3 dispatchThreadID : SV_DispatchThreadID, uniform RayGenPushConstant pc) {
    uint2 local = dispatchThreadID.xy;
    uint2 size = uint2(pc.frame_addr.frame_data.window_width, pc.frame_addr.frame_data.window_height);
    if (any(local >= size)) return;

    uint pixel_index = local.y * pc.frame_addr.frame_data.window_width + local.x;
    RayHit* hit = pc.ray_hit + pixel_index;
    hit.probe = uint::maxValue;

    int3 pixel = int3(local, 0);
    float depth = textures[pc.g_buffer.depth].Load(pixel).x;

    if (depth == 0.0) return;

    float4 world = get_world_from_depth(depth, pc.frame_addr.frame_data.inv_view_proj, local, size);

    float2 normal_encoded = textures[pc.g_buffer.normal].Load(pixel).xy;
    float3 normal = oct_decode(normal_encoded);

    float3 camera_pos = pc.frame_addr.frame_data.camera_pos;
    uint lod = get_lod(world.xyz, camera_pos, pc.settings.base_lod_radius);

    float spacing = calculate_spacing(pc.settings.base_spacing, 0, lod);
    Key key = encode_probe(quantize(world.xyz, spacing), lod);

    uint32_t index = pc.table.get(key);
    if (index == uint32_t::maxValue) return;
    uint offset = pc.offsets[index].add(1);

    float2 r2 = r2(offset);
    float3 dir = decode_dir(r2);
    dir = dot(dir, normal) < 0.0 ? -dir : dir;

    RaytracingAccelerationStructure tlas = RaytracingAccelerationStructure(pc.tlas_address);

    RayDesc ray;
    ray.Origin = world.xyz + (camera_pos - world.xyz) * 0.0001; // anti self intersection
    ray.Direction = dir;
    ray.TMin = 0.0;
    ray.TMax = asfloat(0x7F7FFFFF); // massive

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_NON_OPAQUE> query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, ray);

    while (query.Proceed()) {}

    float3 radiance = 0.0;
    uint last_cascade = pc.settings.cascades - 1;
    uint cascade;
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
        Shadows shadows = {pc.frame_addr.cascaded_shadows, float2(local)};
        radiance = shade(surface, -dir, pc.frame_addr.frame_data, pc.frame_addr.lights_data, pc.lights, TraceBRDF(), shadows);

        cascade = find_cascade(hit_t, pc.settings.base_dir_res, spacing, last_cascade);
    } else {
        cascade = last_cascade;
    }

    hit.radiance = radiance;
    hit.probe = index;
    hit.cascade = cascade;
    hit.dir = encode_dir(dir);
}

struct Bin {
    Atomic<float> r;
    Atomic<float> g;
    Atomic<float> b;
    Atomic<uint> counts; // transmittance : 16, count : 16
}

struct DepositPushConstant {
    FrameAddresses* frame_addr;
    RayHit* ray_hit;
    CascadesSettings* settings;
    HashTable* tables;
    Bin* bins;
}

[shader("compute")]
[numthreads(64)]
void deposit(uint3 dispatchThreadID : SV_DispatchThreadID, uniform DepositPushConstant pc) {
    uint local = dispatchThreadID.x;
    uint2 size = uint2(pc.frame_addr.frame_data.window_width, pc.frame_addr.frame_data.window_height);
    if (any(local >= size.x * size.y)) return;

    RayHit* hit = pc.ray_hit + local;
    if (hit.probe == uint::maxValue) return;

    uint probe = hit.probe;

    Key c0_key = pc.tables[0].get_key(probe);
    if (c0_key == Key::maxValue) return;
    int4 cell = decode_probe(c0_key);

    for (uint i = 0; i <= hit.cascade; i++) {
        //work
        uint base_dirs = 2 * pc.settings.base_dir_res * pc.settings.base_dir_res;
        uint dirs = base_dirs << (2 * i);
        uint2 size = uint2(2 * pc.settings.base_dir_res, pc.settings.base_dir_res) << i;
        uint dir_index = morton(quantize_dir(hit.dir, size));
        uint bin_index = i * pc.settings.base_probes * base_dirs + probe * dirs + dir_index;
        Bin* bin = pc.bins + bin_index;

        bool final = i == hit.cascade;
        if (final) {
            bin.r.add(hit.radiance.r);
            bin.g.add(hit.radiance.g);
            bin.b.add(hit.radiance.b);
            bin.counts.add(0x00000001); // count += 1
        } else {
            bin.counts.add(0x00010001); // transmittance += 1, count += 1
        }

        // go next
        if (final) break;
        cell = int4(cell.xyz >> 1, cell.w);
        Key key = encode_probe(cell.xyz, cell.w);
        probe = pc.tables[i + 1].get(key);
        if (probe == uint::maxValue) break;
    }
}