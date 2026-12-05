static const float PI = 3.14159265359;

struct FrameData {
    float4x4 inv_view_proj;
    float3 camera_pos;
    float pad_0;
    float3 sun_dir;
    float pad_1;
    float3 sun_color;
    float sun_intensity;
    float3 ambient;
    float pad_2;
    float3 ambient_indirect;
    float pad_3;
}

struct Geometry {
    float4x4 transform;
    float4 bounds;
    uint primitive;
    uint material;
    uint flags;
    uint pad;
}

struct Cascades {
    float4x4 world_to_shadow_clip[4];
    float4 world_units_per_texel;
    float4 filter_radius_per_texel;
    float inv_res;
    float blend;
    float2 pad;
}