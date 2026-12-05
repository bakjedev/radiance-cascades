#include "common.slang"

struct VSInput {
    float3 pos : POSITION;
}

struct PushConstant {
    float4x4 view_proj;
    Geometry* geometries;
}

[shader("vertex")]
float4 main(VSInput input, uint instanceID : SV_StartInstanceLocation, uniform PushConstant pc) : SV_Position{
    Geometry geometry = pc.geometries[instanceID];
    float4 world = mul(geometry.transform,float4(input.pos, 1.0));
    return mul(pc.view_proj, world);
}
