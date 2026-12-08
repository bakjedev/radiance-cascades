import hash_table;
import common_3d;
import probe;
import debug_renderer;

struct InsertPushConstant {
    HashTable table;
    FrameData* frame_data;
    CascadesSettings* settings;
    uint depth_id;
    uint width;
    uint height;
}

[[vk::binding(2, 0)]] Texture2D textures[];

[shader("compute")]
[numthreads(8, 8)]
void init_c0(uint3 dispatchThreadID : SV_DispatchThreadID, uniform InsertPushConstant pc) {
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

    float3 distance = abs(world.xyz - pc.frame_data.camera_pos);
    float largest = max(distance.x, max(distance.y, distance.z));
    uint lod = uint(ceil(max(log2(largest / pc.settings.base_lod_radius), 0)));

    float spacing = pc.settings.base_spacing * (1u << lod);
    Key key = encode_probe(quantize(world.xyz, spacing), lod);
    pc.table.insert(key);
}

struct DebugPushConstant {
    HashTable table;
    DebugRenderer debug;
    FrameData* frame_data;
    CascadesSettings* settings;
    uint width;
    uint height;
}

static const uint GROUP = 64;

[shader("compute")]
[numthreads(GROUP)]
void debug_probes(uint3 dispatchThreadID : SV_DispatchThreadID, uniform DebugPushConstant pc) {
    uint index = dispatchThreadID.x;
    if (index >= pc.table.size()) return;

    Key key = pc.table.get_key(index);
    if (key == Key::maxValue) return;
    int4 probe = decode_probe(key);
    float spacing = pc.settings.base_spacing * (1u << probe.w);
    float3 center = cell_center(probe.xyz, spacing);
    pc.debug.add_box(center, 0.1, id_to_color(probe.w));
}

struct DispatchCommand {
    uint x, y, z;
}

struct IndirectDispatchPushConstant {
    HashTable table;
    DispatchCommand* command;
}

[shader("compute")]
[numthreads(1)]
void set_indirect_dispatch(uniform IndirectDispatchPushConstant pc) {
    uint count = pc.table.size();
    uint groups = (count + GROUP - 1) / GROUP;
    pc.command.x = min(groups, 65535u);
    pc.command.y = 1;
    pc.command.z = 1;
}