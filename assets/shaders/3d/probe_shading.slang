import common_3d;
import probe;

struct PushConstant {
    FrameAddresses* frame_addr;
    CascadesSettings* settings;
    GBuffer* g_buffer;
    uint composite_id;
    uint normal_id;
    uint cascade;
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
        storageImagesF[pc.composite_id].Store(local, float4(0.01, 0.01, 0.01, 1.0));
        return;
    }

    float2 normal_encoded = textures[pc.normal_id].Load(pixel).xy;
    float3 normal = oct_decode(normal_encoded);

    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(pc.frame_addr.frame_data.inv_view_proj, clip);
    world.xyz /= world.w;
    world.xyz += normal * 0.01; // so we dont have 0 in the hash.

    float3 distance = abs(world.xyz - pc.frame_addr.frame_data.camera_pos);
    float largest = max(distance.x, max(distance.y, distance.z));
    uint lod = uint(ceil(max(log2(largest / pc.settings.base_lod_radius), 0)));

    float spacing = calculate_spacing(pc.settings.base_spacing, pc.cascade, lod);
    int3 cell = quantize(world.xyz, spacing);

    uint h = pcg_hash(cell.x);
    h = hash_combine(h, cell.y);
    h = hash_combine(h, cell.z);
    h = hash_combine(h, lod);

    float3 color = hash_to_color(h);

    img.Store(local, float4(color, 1.0));
}