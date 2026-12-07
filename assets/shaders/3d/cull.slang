import common_3d;

struct IndirectCommand {
    uint index_count;
    uint instance_count;
    uint first_index;
    int vertex_offset;
    uint first_instance;
};

struct Primitive {
    uint first_index;
    uint index_count;
    uint vertex_offset;
    uint pad;
    float4 local_bounds;
}

struct Filter {
    float4 planes[6];
    uint include_mask;
    uint exclude_mask;
    uint cull_flags;
    uint base;
}

namespace CullFlags {
    static const uint None = 0;
    static const uint Frustum = 1U << 0;
    static const uint Near = 1U << 1;
}

struct PushConstant {
    Primitive* primitives;
    uint* counts;
    IndirectCommand* indirect;
    Geometry* geometries;
    Filter* filters;
    uint geometries_count;
}

[shader("compute")]
[numthreads(256)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uniform PushConstant pc) {
    uint index = dispatchThreadID.x;
    if (index >= pc.geometries_count) return;

    Geometry geometry = pc.geometries[index];
    Primitive primitive = pc.primitives[geometry.primitive];

    uint filter_index = dispatchThreadID.y;
    Filter filter = pc.filters[filter_index];

    if ((geometry.flags & filter.include_mask) != filter.include_mask) return;
    if ((geometry.flags & filter.exclude_mask) != 0) return;

    if ((filter.cull_flags & CullFlags::Frustum) != 0) {
        uint count = (filter.cull_flags & CullFlags::Near) != 0 ? 6 : 5;
        for (uint p = 0; p < count; p++)
            if (dot(filter.planes[p].xyz, geometry.bounds.xyz) + filter.planes[p].w < -geometry.bounds.w) return;
    }

    uint slot;
    InterlockedAdd(pc.counts[filter_index], 1, slot);

    pc.indirect[filter.base + slot].index_count = primitive.index_count;
    pc.indirect[filter.base + slot].instance_count = 1;
    pc.indirect[filter.base + slot].first_index = primitive.first_index;
    pc.indirect[filter.base + slot].vertex_offset = primitive.vertex_offset;
    pc.indirect[filter.base + slot].first_instance = index;
}