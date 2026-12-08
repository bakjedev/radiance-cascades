module common_3d;

public static const float PI = 3.14159265359;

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

public float3 id_to_color(uint id) {
    float h = (id * 2654435769u) * (1.0 / (float(uint32_t::maxValue) + 1.0));
    return saturate(abs(frac(h + float3(0, 2, 1) / 3.0) * 6.0 - 3.0) - 1.0) * 0.8 + 0.15;
}

public float3 pair_to_color(uint a, uint b) {
    uint h = (a * 2654435761u) ^ (b * 2246822519u);
    return id_to_color(h);
}