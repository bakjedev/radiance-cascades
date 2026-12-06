import hash_table;
#include "common.slang"

struct PushConstant {
    HashTable table;
    FrameData* frame_data;
    uint depth_id;
    uint width;
    uint height;
}

[[vk::binding(2, 0)]] Texture2D textures[];

[shader("compute")]
[numthreads(8, 8)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint groupIdx : SV_GroupIndex, uniform PushConstant pc) {
    uint2 local = dispatchThreadID.xy;
    uint2 size = uint2(pc.width, pc.height);
    if (any(local >= size)) return;

    int3 pixel = int3(local, 0);
    float depth = textures[pc.depth_id].Load(pixel).x;

    if (depth == 0.0) return;

    float2 uv = (float2(local) + 0.5) / float2(size);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, depth, 1.0);
    float4 world = mul(pc.frame_data.inv_view_proj, clip);
    world.xyz /= world.w;
}