import debug_renderer;

struct VSInput {
    float3 pos : POSITION;
    float3 color : COLOR;
}

struct VSOutput {
    float4 pos : SV_Position;
    float3 color : COLOR;
}

struct FSOutput {
    float4 color : SV_Target0;
}

struct DebugLinePushConstant {
    float4x4 view_proj;
}

[shader("vertex")]
VSOutput vs_main(VSInput input, uniform DebugLinePushConstant pc) {
    VSOutput out;
    out.pos = mul(pc.view_proj, float4(input.pos, 1.0));
    out.color = input.color;
    return out;
}

[shader("fragment")]
FSOutput fs_main(VSOutput input) {
    FSOutput out;
    out.color = float4(input.color, 1.0);
    return out;
}

struct IndirectPushConstant {
    DebugRenderer debug;
}

[shader("compute")]
[numthreads(1)]
void set_indirect(uniform IndirectPushConstant pc) {
    pc.debug.set_indirect();
}