#include "common.slang"

struct PushConstant {
    uint composite_id;
    uint frame_data_id;
    uint cascades_id;
    uint lights_data_id;
    uint cascaded_shadow_id;
    uint shadow_sampler_id;
    uint point_shadow_id;
    uint spot_shadow_id;
    uint lights_id;
    uint albedo_id;
    uint normal_id;
    uint pbr_id;
    uint emissive_id;
    uint depth_id;
}

struct LightsData {
    float4x4 spot_shadow_view_proj[4];
    float4 spot_params[4];
    uint point_lights_base;
    uint spot_lights_base;
    uint point_light_count;
    uint spot_light_count;
    uint point_shadow_count;
    uint spot_shadow_count;
    float2 shadow_near;
}

struct Light {
    float3 position;
    float inv_range;
    float3 direction;
    float angle_size;
    float3 radiance;
    float angle_offset;
}

struct LightingInfo {
    float3 dir;
    float distance;
    float attenuation;
}

struct Fragment {
    float3 normal;
    float3 dir;
    float3 color;
    float metallic;
    float roughness;
    float ao;
}

[[vk::binding(0, 0)]] RWTexture2D<float4> storageImagesF[];
[[vk::binding(1, 0)]] StructuredBuffer<Light> lightBuffers[];
[[vk::binding(2, 0)]] Texture2D textures[];
[[vk::binding(2, 0)]] Texture2DArray textureArrays[];
[[vk::binding(2, 0)]] TextureCubeArray textureCubeArrays[];
[[vk::binding(4, 0)]] ConstantBuffer<FrameData> frameDataUBOs[];
[[vk::binding(4, 0)]] ConstantBuffer<Cascades> cascadesUBOs[];
[[vk::binding(4, 0)]] ConstantBuffer<LightsData> lightsUBOs[];
[[vk::binding(3, 0)]] SamplerComparisonState shadowSamplers[];

static const uint SHADOW_CASCADE_COUNT = 4;
static const float NORMAL_OFFSET_TEXELS = 1.0;
static const float POINT_SHADOW_RES  = 512.0;
static const float SPOT_SHADOW_RES   = 1024.0;

static const float2 POISSON_DISK[16] = {
    float2(-0.94201624, -0.39906216), float2( 0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870), float2( 0.34495938,  0.29387760),
    float2(-0.91588581,  0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543,  0.27676845), float2( 0.97484398,  0.75648379),
    float2( 0.44323325, -0.97511554), float2( 0.53742981, -0.47373420),
    float2(-0.26496911, -0.41893023), float2( 0.79197514,  0.19090188),
    float2(-0.24188840,  0.99706507), float2(-0.81409955,  0.91437590),
    float2( 0.19984126,  0.78641367), float2( 0.14383161, -0.14100790),
};

float3 oct_decode(float2 f)
{
    float3 n = float3(f, 1.0 - abs(f.x) - abs(f.y));
    float t = saturate(-n.z);
    n.xy += float2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
    return normalize(n);
}

float D_GGX(float NoH, float a) {
    float a2 = a * a;
    float d = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / (PI * d * d);
}

float V_SmithGGXCorrelated(float NoV, float NoL, float a) {
    float a2 = a * a;
    float gv = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float gl = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / (gv + gl);
}

float3 F_Schlick(float VoH, float3 f0) {
    float f = pow(1.0 - VoH, 5.0);
    return f + f0 * (1.0 - f);
}

float Fd_Lambert() { return 1.0 / PI; }

float3 evaluate_brdf(Fragment frag, float3 light) {
    float3 H  = normalize(frag.dir + light);
    float NoV = abs(dot(frag.normal, frag.dir)) + 1e-5;
    float NoL = saturate(dot(frag.normal, light));
    float NoH = saturate(dot(frag.normal, H));
    float VoH = saturate(dot(frag.dir, H));
    if (NoL <= 0.0) return 0.0;

    float a = frag.roughness * frag.roughness;
    float3 f0 = lerp(float3(0.04), frag.color, frag.metallic);

    float  D = D_GGX(NoH, a);
    float  V = V_SmithGGXCorrelated(NoV, NoL, a);
    float3 F = F_Schlick(VoH, f0);

    float3 Fr = D * V * F;
    float3 Fd = frag.color * (1.0 - frag.metallic) * Fd_Lambert();

    return (Fd + Fr) * NoL;
}

// Karis, Physically Based Shading on Mobile
float3 EnvBRDFApprox(float3 f0, float roughness, float NoV) {
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4( 1.0,  0.0425,  1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    float2 AB = float2(-1.04, 1.04) * a004 + r.zw;
    return f0 * AB.x + AB.y;
}

// Lagarde, Moving Frostbite to Physically Based Rendering 2.0
float specular_ao(float NoV, float ao, float roughness) {
    return saturate(pow(NoV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

float3 evaluate_ambient(Fragment frag, float3 sky, float3 ground) {
    float3 N = frag.normal;
    float3 V = frag.dir;
    float NoV = abs(dot(N, V)) + 1e-5;
    float3 R = reflect(-V, N);

    float3 f0 = lerp(float3(0.04), frag.color, frag.metallic);
    float3 spec_brdf = EnvBRDFApprox(f0, frag.roughness, NoV);
    
    float3 Rb = normalize(lerp(R, N, frag.roughness * frag.roughness));

    float3 diffuse_light = lerp(ground, sky, N.y * 0.5 + 0.5);
    float3 specular_light = lerp(ground, sky, Rb.y * 0.5 + 0.5);

    float3 diffuse = frag.color * (1.0 - frag.metallic) * (1.0 - spec_brdf) * diffuse_light * frag.ao;
    float3 specular = spec_brdf * specular_light * specular_ao(NoV, frag.ao, frag.roughness);

    return diffuse + specular;
}

float interleaved_gradient_noise(float2 p) { return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715)))); }

float2x2 poisson_rotation(float2 pixel) {
    float rotation_angle = interleaved_gradient_noise(pixel) * 2.0 * PI;
    float sin_angle, cos_angle;
    sincos(rotation_angle, sin_angle, cos_angle);
    return float2x2(cos_angle, -sin_angle, sin_angle, cos_angle);
}

float pcf_poisson(Texture2DArray shadow_map, SamplerComparisonState shadow_sampler, float2 uv, float layer, float depth, float radius_uv, float2 pixel) {
    float2x2 rotation = poisson_rotation(pixel);

    float sum = 0.0;
    [unroll]
    for (uint i = 0; i < 16; ++i) {
        float2 offset = mul(rotation, POISSON_DISK[i]) * radius_uv;
        sum += shadow_map.SampleCmpLevelZero(shadow_sampler, float3(uv + offset, layer), depth);
    }
    return sum * (1.0 / 16.0);
}

float point_visibility(TextureCubeArray point_shadow_map, SamplerComparisonState shadow_sampler, uint idx, Light light, float3 world, float3 normal, float distance, float near, float2 pixel) {
    float world_units_per_texel = 2.0 * distance / POINT_SHADOW_RES;
    float normal_offset_distance = world_units_per_texel * NORMAL_OFFSET_TEXELS;
    float3 lookup_position = world + normal * normal_offset_distance;

    float3 diff = lookup_position - light.position;
    float face_axis_distance = max(abs(diff.x), max(abs(diff.y), abs(diff.z)));

    float far = 1.0 / light.inv_range;
    float depth = far / (far - near) - (far * near) / ((far - near) * face_axis_distance);

    float3 cube_direction = diff / face_axis_distance;
    float3 dir = normalize(diff);
    float3 up = abs(dir.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 tangent = normalize(cross(up, dir));
    float3 bitangent = cross(dir, tangent);

    float filter_radius = 2.0 * 2.0 / POINT_SHADOW_RES;
    float2x2 disc_rotation = poisson_rotation(pixel);

    float sum = 0.0;
    [unroll]
    for (uint i = 0; i < 16; ++i) {
        float2 offset = mul(disc_rotation, POISSON_DISK[i]) * filter_radius;
        float3 sample_direction = cube_direction + tangent * offset.x + bitangent * offset.y;
        sum += point_shadow_map.SampleCmpLevelZero(shadow_sampler, float4(sample_direction, float(idx)), depth);
    }
    return sum / 16.0;
}

float spot_visibility(Texture2DArray spot_shadow_map, SamplerComparisonState shadow_sampler, uint layer, float4x4 view_proj, float world_units, float3 world, float3 normal, float distance, float2 pixel) {
    float world_units_per_texel = distance * world_units;
    float normal_offset_distance = world_units_per_texel * NORMAL_OFFSET_TEXELS;
    float3 lookup_position = world + normal * normal_offset_distance;

    float4 shadow_clip = mul(view_proj, float4(lookup_position, 1.0));
    if (shadow_clip.w <= 0.0) return 1.0;
    float3 shadow_ndc = shadow_clip.xyz / shadow_clip.w;
    float2 shadow_uv  = shadow_ndc.xy * 0.5 + 0.5;
    
    if (any(shadow_uv < 0.0) || any(shadow_uv > 1.0) || shadow_ndc.z > 1.0) return 1.0;

    float filter_radius_uv = 2.0 / SPOT_SHADOW_RES;

    return pcf_poisson(spot_shadow_map, shadow_sampler, shadow_uv, layer, shadow_ndc.z, filter_radius_uv, pixel);
}

float distance_falloff(float distance_sq, float inv_range) {
    float norm_distance_sq = distance_sq * inv_range * inv_range;
    float window = saturate(1.0 - norm_distance_sq * norm_distance_sq);
    return (window * window) / max(distance_sq, 1e-4);
}

bool evaluate_lighting(Light light, float3 world, float3 normal, bool is_spot, out LightingInfo lighting) {
    lighting = {};
    
    float3 distance = light.position - world;
    float distance_sq = dot(distance, distance);

    lighting.attenuation = distance_falloff(distance_sq, light.inv_range);
    if (lighting.attenuation <= 0.0) return false;

    float inv_distance = rsqrt(distance_sq);
    lighting.dir = distance * inv_distance;
    lighting.distance = distance_sq * inv_distance;

    if (is_spot) {
        float cone = saturate(dot(light.direction, -lighting.dir) * light.angle_size + light.angle_offset);
        lighting.attenuation *= cone * cone;
        if (lighting.attenuation <= 0.0) return false;
    }

    float n_dot_l = saturate(dot(normal, lighting.dir));
    return n_dot_l > 0.0;
}

bool project_cascade(Cascades cascades, uint idx, float3 world, float3 normal, out float3 shadow_coord, out float edge) {
    float normal_offset_distance = cascades.world_units_per_texel[idx] * NORMAL_OFFSET_TEXELS;
    float3 shadow_ndc = mul(cascades.world_to_shadow_clip[idx], float4(world + normal * normal_offset_distance, 1.0)).xyz;
    float2 shadow_uv = shadow_ndc.xy * 0.5 + 0.5;

    float margin_uv = (cascades.filter_radius_per_texel[idx] + 1.0) * cascades.inv_res;
    float2 to_border = min(shadow_uv - margin_uv, (1.0 - margin_uv) - shadow_uv);
    edge = min(to_border.x, to_border.y) / (0.5 - margin_uv);
    shadow_coord = float3(shadow_uv, shadow_ndc.z);
    return edge >= 0.0 && shadow_ndc.z >= 0.0 && shadow_ndc.z <= 1.0;
}

float sample_cascade(Cascades cascades, Texture2DArray shadow_map, SamplerComparisonState shadow_sampler, uint idx, float3 coord, float2 pixel) {
    float radius_uv = cascades.filter_radius_per_texel[idx] * cascades.inv_res;
    return pcf_poisson(shadow_map, shadow_sampler, coord.xy, idx, coord.z, radius_uv, pixel);
}

float cascade_visibility(Cascades cascades, Texture2DArray shadow_map, SamplerComparisonState shadow_sampler, float3 world, float3 normal, float2 pixel) {
    for (uint i = 0; i < SHADOW_CASCADE_COUNT; i++) {
        float3 coord;
        float edge;
        if (!project_cascade(cascades, i, world, normal, coord, edge)) continue;

        float shadow = sample_cascade(cascades, shadow_map, shadow_sampler, i, coord, pixel);
        if (edge >= cascades.blend) return shadow;

        float next_shadow = 1.0;
        if (i + 1 < SHADOW_CASCADE_COUNT) {
            float3 next_coord;
            float next_edge;
            if (!project_cascade(cascades, i + 1, world, normal, next_coord, next_edge))
                return shadow;
            next_shadow = sample_cascade(cascades, shadow_map, shadow_sampler, i + 1, next_coord, pixel);
        }
        return lerp(next_shadow, shadow, smoothstep(0.0, 1.0, edge / cascades.blend));
    }
    return 1.0;
}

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
        storageImagesF[pc.composite_id].Store(local, float4(0.02, 0.02, 0.02, 1.0));
        return;
    }

    FrameData frame_data = frameDataUBOs[pc.frame_data_id];
    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(frame_data.inv_view_proj, clip);
    world.xyz /= world.w;

    float4 albedo = textures[pc.albedo_id].Load(pixel);
    float2 normal_encoded = textures[pc.normal_id].Load(pixel).xy;
    float3 pbr = textures[pc.pbr_id].Load(pixel).xyz;
    float3 emissive = textures[pc.emissive_id].Load(pixel).xyz;

    Fragment fragment;
    fragment.normal = oct_decode(normal_encoded);
    fragment.dir = normalize(frame_data.camera_pos - world.xyz);
    fragment.color = albedo.rgb;
    fragment.metallic = pbr.r;
    fragment.roughness = clamp(pbr.g, 0.045, 1.0);
    fragment.ao = pbr.b;

    float3 color = 0.0;

    float n_dot_l = saturate(dot(fragment.normal, frame_data.sun_dir));
    float visibility = n_dot_l > 0.0 ? cascade_visibility(cascadesUBOs[pc.cascades_id],
                                                 textureArrays[pc.cascaded_shadow_id],
                                                 shadowSamplers[pc.shadow_sampler_id],
                                                 world.xyz, fragment.normal, float2(local)) : 0.0;

    color += evaluate_brdf(fragment, frame_data.sun_dir) * frame_data.sun_color * frame_data.sun_intensity * visibility;

    LightsData lights_data = lightsUBOs[pc.lights_data_id];
    for (uint i = 0; i < lights_data.point_light_count; ++i) {
        Light light = lightBuffers[pc.lights_id][lights_data.point_lights_base + i];

        LightingInfo info;
        if (!evaluate_lighting(light, world.xyz, fragment.normal, false, info)) continue;

        float visibility = 1.0;
        if (i < lights_data.point_shadow_count) {
            visibility = point_visibility(textureCubeArrays[pc.point_shadow_id],
                                            shadowSamplers[pc.shadow_sampler_id],
                                                        i, light, world.xyz,
                                                        fragment.normal,
                                                        info.distance, lights_data.shadow_near.x, float2(local));
        }
        
        color += evaluate_brdf(fragment, info.dir) * light.radiance * info.attenuation * visibility;
    }

    for (uint i = 0; i < lights_data.spot_light_count; ++i){
        Light light = lightBuffers[pc.lights_id][lights_data.spot_lights_base + i];

        LightingInfo info;
        if (!evaluate_lighting(light, world.xyz, fragment.normal, true, info)) continue;

        float visibility = 1.0;
        if (i < lights_data.spot_shadow_count) {
            visibility = spot_visibility(textureArrays[pc.spot_shadow_id],
                                            shadowSamplers[pc.shadow_sampler_id],
                                                        i, lights_data.spot_shadow_view_proj[i], lights_data.spot_params[i].x,
                                                        world.xyz, fragment.normal,
                                                        info.distance, float2(local));
        }

        color += evaluate_brdf(fragment, info.dir) * light.radiance * info.attenuation * visibility;
    }

    color += evaluate_ambient(fragment, frame_data.ambient, frame_data.ambient_indirect);

    color += emissive;

    img.Store(local, float4(color, 1.0));
    // img.Store(local, float4(fragment.normal, 1.0));
    // img.Store(local, float4(fragment.color, 1.0));
    // img.Store(local, float4(fragment.metallic, 0.0, 0.0, 1.0));
    // img.Store(local, float4(0.0, fragment.roughness, 0.0, 1.0));
    // img.Store(local, float4(fragment.ao.xxx, 1.0));
    // img.Store(local, float4(emissive, 1.0));
    // img.Store(local, float4(depth.xxx, 1.0));
    // img.Store(local, world);
    // img.Store(local, float4(visibility.xxx, 1.0));
}