module debug_renderer;
import common_3d;

public struct DebugLineVertex {
    public float3 pos;
    float pad_0;
    public float3 col;
    float pad_1;
}

struct Command {
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
}

public struct DebugRenderer {
    DebugLineVertex* vertices;
    Atomic<uint32_t>* counter;
    Command* draw_cmds;
    uint32_t max_lines;

    public void add_line(float3 from, float3 to, float3 color) {
        uint32_t idx = counter.add(1);
        if (idx + 1 > max_lines) return;
        vertices[idx * 2] = {from, color};
        vertices[idx * 2 + 1] = {to, color};
    }

    public void add_box(float3 center, float3 size, float3 color) {
        float3 half = size * 0.5;

        float3 bottom_0 = center + float3(-half.x, -half.y, -half.z);
        float3 bottom_1 = center + float3(half.x, -half.y, -half.z);
        float3 bottom_2 = center + float3(half.x, -half.y, half.z);
        float3 bottom_3 = center + float3(-half.x, -half.y, half.z);

        float3 top_0 = center + float3(-half.x, half.y, -half.z);
        float3 top_1 = center + float3(half.x, half.y, -half.z);
        float3 top_2 = center + float3(half.x, half.y, half.z);
        float3 top_3 = center + float3(-half.x, half.y, half.z);

        // bottom
        add_line(bottom_0, bottom_1, color);
        add_line(bottom_1, bottom_2, color);
        add_line(bottom_2, bottom_3, color);
        add_line(bottom_3, bottom_0, color);

        // top
        add_line(top_0, top_1, color);
        add_line(top_1, top_2, color);
        add_line(top_2, top_3, color);
        add_line(top_3, top_0, color);

        // connect
        add_line(bottom_0, top_0, color);
        add_line(bottom_1, top_1, color);
        add_line(bottom_2, top_2, color);
        add_line(bottom_3, top_3, color);
    }

    public void set_indirect() {
        draw_cmds->vertex_count = min(counter->load(), max_lines) * 2;
        draw_cmds->instance_count = 1;
        draw_cmds->first_vertex = 0;
        draw_cmds->first_instance = 0;
    }
}