import hash_table;
import common_3d;
import probe;
import debug_renderer;

struct InitC0PushConstant {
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
void init_c0(uint3 dispatchThreadID : SV_DispatchThreadID, uniform InitC0PushConstant pc) {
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

    float spacing = calculate_spacing(pc.settings.base_spacing, 0, lod);
    Key key = encode_probe(quantize(world.xyz, spacing), lod);
    pc.table.insert(key);
}

static const uint GROUP = 64;

struct InitCascadesPushConstant {
    HashTable lower_table;
    HashTable higher_table;
    DispatchCommand* command;
    CascadesSettings* settings;
    uint cascade;
}

[shader("compute")]
[numthreads(GROUP)]
void init_cascades(uint3 dispatchThreadID : SV_DispatchThreadID, uniform InitCascadesPushConstant pc) {
    uint index = dispatchThreadID.x;
    if (index >= pc.command.count) return;

    Key lower_key = pc.lower_table.get_key(index);
    if (lower_key == Key::maxValue) return;
    int4 lower_probe = decode_probe(lower_key);

    Key key = encode_probe(lower_probe.xyz >> 1, lower_probe.w);
    pc.higher_table.insert(key);
}

struct DebugPushConstant {
    HashTable table;
    DebugRenderer debug;
    FrameData* frame_data;
    CascadesSettings* settings;
    uint cascade;
}

[shader("compute")]
[numthreads(GROUP)]
void debug_probes(uint3 dispatchThreadID : SV_DispatchThreadID, uniform DebugPushConstant pc) {
    uint index = dispatchThreadID.x;
    if (index >= pc.table.size()) return;

    Key key = pc.table.get_key(index);
    if (key == Key::maxValue) return;
    int4 probe = decode_probe(key);
    float spacing = calculate_spacing(pc.settings.base_spacing, pc.cascade, probe.w);
    float3 center = cell_center(probe.xyz, spacing);
    pc.debug.add_box(center, 0.1, pair_to_color(probe.w, pc.cascade));
    if (pc.cascade >= pc.settings.cascades - 1) return;
    int3 higher = probe.xyz >> 1;
    float higher_spacing = calculate_spacing(pc.settings.base_spacing, pc.cascade + 1, probe.w);
    float3 higher_center = cell_center(higher, higher_spacing);
    pc.debug.add_line(center, higher_center, float3(0.2));
}

struct DispatchCommand {
    uint x, y, z;
    uint count;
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
    pc.command.count = count;
}