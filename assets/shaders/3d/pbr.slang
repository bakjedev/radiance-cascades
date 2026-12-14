module pbr;
import common_3d;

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

public struct Light {
    public float3 position;
    public float inv_range;
    public float3 direction;
    public float angle_size;
    public float3 radiance;
    public float angle_offset;
}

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

float3 brdf_diffuse(Surface s) {
    return s.color * (1.0 - s.metallic) * Fd_Lambert();
}

float3 brdf_specular(Surface s, float3 dir, float3 light, float NoL) {
    float3 H  = normalize(dir + light);
    float NoV = abs(dot(s.normal, dir)) + 1e-5;
    float NoH = saturate(dot(s.normal, H));
    float VoH = saturate(dot(dir, H));
    float a   = s.roughness * s.roughness;
    float3 f0 = lerp(float3(0.04), s.color, s.metallic);
    return D_GGX(NoH, a) * V_SmithGGXCorrelated(NoV, NoL, a) * F_Schlick(VoH, f0);
}

interface IBRDF {
    float3 eval(Surface surface, float3 dir, float3 light);
}

public struct RasterBRDF : IBRDF {
    float3 eval(Surface surface, float3 dir, float3 light) {
        float NoL = saturate(dot(surface.normal, light));
        if (NoL <= 0.0) return 0.0;
        return (brdf_diffuse(surface) + brdf_specular(surface, dir, light, NoL)) * NoL;
    }
}

public struct TraceBRDF : IBRDF {
    float3 eval(Surface surface, float3 dir, float3 light) {
        float NoL = saturate(dot(surface.normal, light));
        return brdf_diffuse(surface) * NoL;
    }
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

float3 evaluate_ambient(Surface surface, float3 dir, float3 sky, float3 ground) {
    float3 N = surface.normal;
    float3 V = dir;
    float NoV = abs(dot(N, V)) + 1e-5;
    float3 R = reflect(-V, N);

    float3 f0 = lerp(float3(0.04), surface.color, surface.metallic);
    float3 spec_brdf = EnvBRDFApprox(f0, surface.roughness, NoV);

    float3 Rb = normalize(lerp(R, N, surface.roughness * surface.roughness));

    float3 diffuse_light = lerp(ground, sky, N.y * 0.5 + 0.5);
    float3 specular_light = lerp(ground, sky, Rb.y * 0.5 + 0.5);

    float3 diffuse = surface.color * (1.0 - surface.metallic) * (1.0 - spec_brdf) * diffuse_light * surface.ao;
    float3 specular = spec_brdf * specular_light * specular_ao(NoV, surface.ao, surface.roughness);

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

struct LightingInfo {
    float3 dir;
    float distance;
    float attenuation;
}

float distance_falloff(float distance_sq, float inv_range) {
    float norm_distance_sq = distance_sq * inv_range * inv_range;
    float window = saturate(1.0 - norm_distance_sq * norm_distance_sq);
    return (window * window) / max(distance_sq, 1e-4);
}

bool evaluate_lighting(Light light, Surface surface, bool is_spot, out LightingInfo lighting) {
    //lighting = {};

    float3 distance = light.position - surface.position;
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

    float n_dot_l = saturate(dot(surface.normal, lighting.dir));
    return n_dot_l > 0.0;
}

static const uint SHADOW_CASCADE_COUNT = 4;
static const float NORMAL_OFFSET_TEXELS = 1.0;
static const float POINT_SHADOW_RES  = 512.0;
static const float SPOT_SHADOW_RES   = 1024.0;

[[vk::binding(2, 0)]] Texture2DArray textureArrays[];
[[vk::binding(3, 0)]] SamplerComparisonState shadowSamplers[];
[[vk::binding(2, 0)]] TextureCubeArray textureCubeArrays[];

public struct Shadows {
    public Cascades* cascades;
    public uint shadow_map_id;
    public uint shadow_sampler_id;
    public uint point_shadow_id;
    public uint spot_shadow_id;
    public float2 pixel;

    float sample_cascade(Texture2DArray shadow_map, SamplerComparisonState shadow_sampler, uint idx, float3 coord) {
        float radius_uv = cascades.filter_radius_per_texel[idx] * cascades.inv_res;
        return pcf_poisson(shadow_map, shadow_sampler, coord.xy, idx, coord.z, radius_uv, pixel);
    }

    bool project_cascade(uint idx, float3 world, float3 normal, out float3 shadow_coord, out float edge) {
        float normal_offset_distance = cascades.world_units_per_texel[idx] * NORMAL_OFFSET_TEXELS;
        float3 shadow_ndc = mul(cascades.world_to_shadow_clip[idx], float4(world + normal * normal_offset_distance, 1.0)).xyz;
        float2 shadow_uv = shadow_ndc.xy * 0.5 + 0.5;

        float margin_uv = (cascades.filter_radius_per_texel[idx] + 1.0) * cascades.inv_res;
        float2 to_border = min(shadow_uv - margin_uv, (1.0 - margin_uv) - shadow_uv);
        edge = min(to_border.x, to_border.y) / (0.5 - margin_uv);
        shadow_coord = float3(shadow_uv, shadow_ndc.z);
        return edge >= 0.0 && shadow_ndc.z >= 0.0 && shadow_ndc.z <= 1.0;
    }

    float sun_visibility(Surface surface) {
        Texture2DArray shadow_map = textureArrays[shadow_map_id];
        SamplerComparisonState shadow_sampler = shadowSamplers[shadow_sampler_id];
        for (uint i = 0; i < SHADOW_CASCADE_COUNT; i++) {
            float3 coord;
            float edge;
            if (!project_cascade(i, surface.position, surface.normal, coord, edge)) continue;

            float shadow = sample_cascade(shadow_map, shadow_sampler, i, coord);
            if (edge >= cascades.blend) return shadow;

            float next_shadow = 1.0;
            if (i + 1 < SHADOW_CASCADE_COUNT) {
                float3 next_coord;
                float next_edge;
                if (!project_cascade(i + 1, surface.position, surface.normal, next_coord, next_edge))
                    return shadow;
                next_shadow = sample_cascade(shadow_map, shadow_sampler, i + 1, next_coord);
            }
            return lerp(next_shadow, shadow, smoothstep(0.0, 1.0, edge / cascades.blend));
        }
        return 1.0;
    }

    float point_visibility(uint idx, float3 light_pos, float inv_range, Surface surface, float distance, float near) {
        float world_units_per_texel = 2.0 * distance / POINT_SHADOW_RES;
        float normal_offset_distance = world_units_per_texel * NORMAL_OFFSET_TEXELS;
        float3 lookup_position = surface.position + surface.normal * normal_offset_distance;

        float3 diff = lookup_position - light_pos;
        float face_axis_distance = max(abs(diff.x), max(abs(diff.y), abs(diff.z)));

        float far = 1.0 / inv_range;
        float depth = far / (far - near) - (far * near) / ((far - near) * face_axis_distance);

        float3 cube_direction = diff / face_axis_distance;
        float3 dir = normalize(diff);
        float3 up = abs(dir.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 tangent = normalize(cross(up, dir));
        float3 bitangent = cross(dir, tangent);

        float filter_radius = 2.0 * 2.0 / POINT_SHADOW_RES;
        float2x2 disc_rotation = poisson_rotation(pixel);

        SamplerComparisonState shadow_sampler = shadowSamplers[shadow_sampler_id];
        TextureCubeArray point_shadow_map = textureCubeArrays[point_shadow_id];
        float sum = 0.0;
        [unroll]
        for (uint i = 0; i < 16; ++i) {
            float2 offset = mul(disc_rotation, POISSON_DISK[i]) * filter_radius;
            float3 sample_direction = cube_direction + tangent * offset.x + bitangent * offset.y;
            sum += point_shadow_map.SampleCmpLevelZero(shadow_sampler, float4(sample_direction, float(idx)), depth);
        }
        return sum / 16.0;
    }

    float spot_visibility(uint layer, LightsData* lights_data, Surface surface, float distance) {
        float4x4 view_proj = lights_data.spot_shadow_view_proj[layer];
        float world_units = lights_data.spot_params[layer].x;

        float world_units_per_texel = distance * world_units;
        float normal_offset_distance = world_units_per_texel * NORMAL_OFFSET_TEXELS;
        float3 lookup_position = surface.position + surface.normal * normal_offset_distance;

        float4 shadow_clip = mul(view_proj, float4(lookup_position, 1.0));
        if (shadow_clip.w <= 0.0) return 1.0;
        float3 shadow_ndc = shadow_clip.xyz / shadow_clip.w;
        float2 shadow_uv  = shadow_ndc.xy * 0.5 + 0.5;

        if (any(shadow_uv < 0.0) || any(shadow_uv > 1.0) || shadow_ndc.z > 1.0) return 1.0;

        float filter_radius_uv = 2.0 / SPOT_SHADOW_RES;

        Texture2DArray spot_shadow_map = textureArrays[spot_shadow_id];
        SamplerComparisonState shadow_sampler = shadowSamplers[shadow_sampler_id];

        return pcf_poisson(spot_shadow_map, shadow_sampler, shadow_uv, layer, shadow_ndc.z, filter_radius_uv, pixel);
    }
}

public float3 shade<B : IBRDF>(Surface surface, float3 dir, FrameData* frame_data, LightsData* lights_data, Light* lights, B brdf, Shadows shadows) {
    float3 result = 0.0;

    result += brdf.eval(surface, dir, frame_data.sun_dir) * frame_data.sun_color * frame_data.sun_intensity
            * shadows.sun_visibility(surface);

    for (uint i = 0; i < lights_data.point_light_count; ++i) {
        Light light = lights[lights_data.point_lights_base + i];
        LightingInfo info;
        if (!evaluate_lighting(light, surface, false, info)) continue;

        float visibility = 1.0;
        if (i < lights_data.point_shadow_count) {
            visibility = shadows.point_visibility(i, light.position, light.inv_range, surface,info.distance, lights_data.shadow_near.x);
        }

        result += brdf.eval(surface, dir, info.dir) * light.radiance * info.attenuation * visibility;
    }

    for (uint i = 0; i < lights_data.spot_light_count; ++i) {
        Light light = lights[lights_data.spot_lights_base + i];
        LightingInfo info;
        if (!evaluate_lighting(light, surface, true, info)) continue;

        float visibility = 1.0;
        if (i < lights_data.spot_shadow_count) {
            visibility = shadows.spot_visibility(i, lights_data, surface, info.distance);
        }

        result += brdf.eval(surface, dir, info.dir) * light.radiance * info.attenuation * visibility;
    }

    result += evaluate_ambient(surface, dir, frame_data.ambient, frame_data.ambient_indirect);

    result += surface.emissive;

    return result;
}
