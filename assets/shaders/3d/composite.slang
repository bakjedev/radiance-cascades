import common_3d;
import pbr;

struct PushConstant {
    FrameData* frame_data;
    CascadedShadows* cascaded_shadows;
    LightsData* lights_data;
    Light* lights;
    GBuffer* g_buffer;
    uint composite_id;
}

[[vk::binding(0, 0)]] RWTexture2D<float4> storageImagesF[];
[[vk::binding(2, 0)]] Texture2D textures[];

[shader("compute")]
[numthreads(8, 8)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uniform PushConstant pc) {
    int2 local = int2(dispatchThreadID.xy);
    RWTexture2D<float4> img = storageImagesF[pc.composite_id];
    uint2 size;
    img.GetDimensions(size.x, size.y);
    if (any(local >= size)) return;

    int3 pixel = int3(local, 0);

    float depth = textures[pc.g_buffer.depth].Load(pixel).x;

    if (depth == 0.0) {
        img.Store(local, float4(0.01, 0.01, 0.01, 1.0));
        return;
    }

    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(pc.frame_data.inv_view_proj, clip);
    world.xyz /= world.w;

    float4 albedo = textures[pc.g_buffer.albedo].Load(pixel);
    float2 normal_encoded = textures[pc.g_buffer.normal].Load(pixel).xy;
    float3 pbr = textures[pc.g_buffer.pbr].Load(pixel).xyz;
    float3 emissive = textures[pc.g_buffer.emissive].Load(pixel).xyz;

    Surface surface;
    surface.position = world.xyz;
    surface.normal = oct_decode(normal_encoded);
    surface.color = albedo.rgb;
    surface.metallic = pbr.r;
    surface.roughness = clamp(pbr.g, 0.045, 1.0);
    surface.ao = pbr.b;
    surface.emissive = emissive;

    Shadows shadows = {pc.cascaded_shadows, float2(local)};
    float3 dir = normalize(pc.frame_data.camera_pos - surface.position);
    float3 color = shade(surface, dir, pc.frame_data, pc.lights_data, pc.lights, RasterBRDF(), shadows);

    img.Store(local, float4(color, 1.0));
}