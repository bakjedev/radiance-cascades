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
    public float pad_0;
    public float3 sun_dir;
    public float pad_1;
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

public struct Cascades {
    public float4x4 world_to_shadow_clip[4];
    public float4 world_units_per_texel;
    public float4 filter_radius_per_texel;
    public float inv_res;
    public float blend;
    public float2 pad;
}

public struct CascadesSettings {
    public uint32_t cascades;
    public uint32_t base_probes;
    public float base_spacing;
    public float base_lod_radius;
}

public float3 oct_decode(float2 f)
{
    float3 n = float3(f, 1.0 - abs(f.x) - abs(f.y));
    float t = saturate(-n.z);
    n.xy += float2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
    return normalize(n);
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

public float3 decode_dir(float2 uv) {
    float phi = uv.x * 2.0 * PI;
    float z = 2.0 * uv.y - 1.0;
    float r_sq = 1.0 - (z * z);
    float r = r_sq > 0.0 ? sqrt(r_sq) : 0.0;
    return float3(r * cos(phi), r * sin(phi), z);
}