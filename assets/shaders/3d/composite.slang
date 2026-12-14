import common_3d;
import pbr;

struct PushConstant {
    FrameData* frame_data;
    Cascades* cascades;
    LightsData* lights_data;
    Light* lights;
    uint composite_id;
    uint cascaded_shadow_id;
    uint shadow_sampler_id;
    uint point_shadow_id;
    uint spot_shadow_id;
    uint albedo_id;
    uint normal_id;
    uint pbr_id;
    uint emissive_id;
    uint depth_id;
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

    float depth = textures[pc.depth_id].Load(pixel).x;

    if (depth == 0.0) {
        img.Store(local, float4(0.01, 0.01, 0.01, 1.0));
        return;
    }

    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(pc.frame_data.inv_view_proj, clip);
    world.xyz /= world.w;

    float4 albedo = textures[pc.albedo_id].Load(pixel);
    float2 normal_encoded = textures[pc.normal_id].Load(pixel).xy;
    float3 pbr_sample = textures[pc.pbr_id].Load(pixel).xyz;
    float3 emissive = textures[pc.emissive_id].Load(pixel).xyz;

    Surface surface;
    surface.position = world.xyz;
    surface.normal = oct_decode(normal_encoded);
    surface.color = albedo.rgb;
    surface.metallic = pbr_sample.r;
    surface.roughness = clamp(pbr_sample.g, 0.045, 1.0);
    surface.ao = pbr_sample.b;
    surface.emissive = emissive;

    Shadows shadows = {pc.cascades, pc.cascaded_shadow_id, pc.shadow_sampler_id, pc.point_shadow_id, pc.spot_shadow_id, float2(local)};
    float3 dir = normalize(pc.frame_data.camera_pos - surface.position);
    float3 color = shade(surface, dir, pc.frame_data, pc.lights_data, pc.lights, RasterBRDF(), shadows);

    img.Store(local, float4(color, 1.0));
}