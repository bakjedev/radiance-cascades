module common_3d;

public static const float PI = 3.14159265359;

public static const uint PROBE_GROUP = 64;

public struct DispatchCommand {
    public uint x, y, z;
    public uint count;
}

public struct FrameData {
    public float4x4 inv_view_proj;
    public float3 camera_pos;
    public uint window_width;
    public float3 sun_dir;
    public uint window_height;
    public float3 sun_color;
    public float sun_intensity;
    public float3 ambient;
    public float pad_2;
    public float3 ambient_indirect;
    public float pad_3;
}

public struct Primitive {
    public uint first_index;
    public uint index_count;
    public uint vertex_offset;
    uint pad;
    public float4 local_bounds;
}

public struct Geometry {
    public float4x4 transform;
    public float4 bounds;
    public uint primitive;
    public uint material;
    public uint flags;
    public uint pad;
}

public struct CascadedShadows {
    public float4x4 world_to_shadow_clip[4];
    public float4 world_units_per_texel;
    public float4 filter_radius_per_texel;
    public float inv_res;
    public float blend;
    public uint cascaded_shadow_id;
    public uint shadow_sampler_id;
    public uint point_shadow_id;
    public uint spot_shadow_id;
}

public struct CascadesSettings {
    public uint32_t cascades;
    public uint32_t base_probes;
    public float base_spacing;
    public float base_lod_radius;
    public uint base_dir_res;
}

public struct Material {
    public float4 base_color;
    public float3 emissive_color;
    public float metallic;
    public float roughness;
    public float normal_scale;
    public float occlusion_scale;
    public uint albedo_tex;
    public uint metal_roughness_tex;
    public uint normal_tex;
    public uint occlusion_tex;
    public uint emissive_tex;
    public bool alpha_mode;
    public float alpha_cutoff;
    uint pad_0;
    uint pad_1;
}

public struct GBuffer {
    public uint32_t albedo;
    public uint32_t normal;
    public uint32_t pbr;
    public uint32_t emissive;
    public uint32_t depth;
}

public float3 oct_decode(float2 f)
{
    float3 n = float3(f, 1.0 - abs(f.x) - abs(f.y));
    float t = saturate(-n.z);
    n.xy += float2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
    return normalize(n);
}

static const uint MaterialTextureBits = 23u;
static const uint MaterialTextureMask = (1u << MaterialTextureBits) - 1u;
static const uint MaterialSamplerShift  = MaterialTextureBits + 1u;

public struct Texture {
    public uint index;
    public uint uv;
    public uint sampler;
};

public bool try_get_texture(uint packed, out Texture texture) {
  texture.index = packed & MaterialTextureMask;
  texture.uv = (packed >> MaterialTextureBits) & 1u;
  texture.sampler = packed >> MaterialSamplerShift;
  return texture.index != MaterialTextureMask;
}

public struct Surface {
    public float3 position;
    public float3 normal;
    public float3 color;
    public float metallic;
    public float roughness;
    public float ao;
    public float3 emissive;
}

public struct LightsData {
    public float4x4 spot_shadow_view_proj[4];
    public float4 spot_params[4];
    public uint point_lights_base;
    public uint spot_lights_base;
    public uint point_light_count;
    public uint spot_light_count;
    public uint point_shadow_count;
    public uint spot_shadow_count;
    public float2 shadow_near;
}

public struct FrameAddresses {
    public FrameData* frame_data;
    public CascadedShadows* cascaded_shadows;
    public LightsData* lights_data;
}

public float3 id_to_color(uint id) {
    float h = (id * 2654435769u) * (1.0 / (float(uint32_t::maxValue) + 1.0));
    return saturate(abs(frac(h + float3(0, 2, 1) / 3.0) * 6.0 - 3.0) - 1.0) * 0.8 + 0.15;
}

public float3 pair_to_color(uint a, uint b) {
    uint h = (a * 2654435761u) ^ (b * 2246822519u);
    return id_to_color(h);
}

// https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/
public uint pcg_hash(uint input)
{
    uint state = input * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

public uint hash_combine(uint seed, uint v)
{
    return pcg_hash(seed ^ v);
}

float3 hsv2rgb(float3 c)
{
    float3 p = abs(frac(c.xxx + float3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * lerp(float3(1, 1, 1), saturate(p - 1.0), c.y);
}

public float3 hash_to_color(uint h)
{
    float hue = float(h & 0xFFFFu) / 65535.0;
    float sat = 0.65 + 0.30 * float((h >> 16) & 0xFFu) / 255.0;
    float val = 0.85 + 0.15 * float(h >> 24) / 255.0;
    return hsv2rgb(float3(hue, sat, val));
}

static const uint2 R2_A = uint2(3242174889u, 2447445413u); // g * 2^32
static const uint R2_START = 0x80000000u; // 0.5 * 2^32

public float2 r2(uint n) {
    uint2 v = R2_START + R2_A * n;
    return float2(v >> 8) * (1.0 / 16777216.0);
}

public float4 get_world_from_depth(float depth, float4x4 inv_view_proj, uint2 local, uint2 size) {
    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(inv_view_proj, clip);
    world.xyz /= world.w;
    return world;
}

public uint get_lod(float3 pos, float3 cam_pos, float radius) {
    float3 distance = abs(pos - cam_pos);
    float largest = max(distance.x, max(distance.y, distance.z));
    return uint(ceil(max(log2(largest / radius), 0)));
}

public float2 next_float2_down(float2 value) {
    return asfloat(asuint(value) - 1u);
}

//https://fgiesen.wordpress.com/2009/12/13/decoding-morton-codes/
public uint part1by1(uint x) {
    x &= 0x0000FFFF;
    x = (x | (x << 8)) & 0x00FF00FF;
    x = (x | (x << 4)) & 0x0F0F0F0F;
    x = (x | (x << 2)) & 0x33333333;
    x = (x | (x << 1)) & 0x55555555;
    return x;
}

public uint morton(uint2 t) { return part1by1(t.x) | (part1by1(t.y) << 1); }
