#pragma once
#include "gpu_cascades.hpp"
#include "render_backend.hpp"
#include "renderer_interface.hpp"
#include "src/vulkan/buffer.hpp"

struct Renderer3DConfig {
  uint64_t version = 0;

  struct BlitConfig {
    bool aces = true;
    float exposure = 1.0f;
  } blit;

  struct LightConfig {
    glm::vec3 sun_dir = glm::normalize(glm::vec3(0.3f, 1.0f, 0.2f));
    glm::vec3 sun_color = glm::vec3(1.0f, 0.95f, 0.9f);
    float sun_intensity = 1.0f;
    glm::vec3 ambient = glm::vec3(0.03f, 0.045f, 0.07f);
    glm::vec3 ambient_indirect = glm::vec3(0.02f, 0.017f, 0.013f);
  } lighting;

  struct DebugConfig {
    bool show_probes = false;
    bool shade_probes = false;
    uint32_t shade_probes_cascade = 0;
    bool pause_cam_pos = false;
  } debug;

  struct Cascades {
    uint32_t cascades = 5;
    uint32_t base_probes = 1 << 18;
    float base_spacing = 0.5f;
    float base_lod_radius = 10.0f;
    uint32_t base_dirs = 32;
  } cascades;
};

class Renderer3D : public RenderBackend {
public:
  explicit Renderer3D(const RendererCreateInfo& create_info);
  ~Renderer3D();
  void render(RenderInfo info);

  GPUSampler create_sampler(Filter min_filter, Filter mag_filter, Wrap wrap_s, Wrap wrap_t);
  GPUMaterial create_material(const MaterialInfo& material);
  GPUPrimitive create_primitive(std::span<const Vertex> vertices, std::span<const uint32_t> indices,
                                const glm::vec4& bounds);

  void submit_geometry(const GeometrySubmission& submission);
  void submit_light(const PointLightSubmission& submission);
  void submit_light(const SpotLightSubmission& submission);

  using Config = Renderer3DConfig;

  Config& config() { return config_; }

private:
  static constexpr uint32_t max_geometries = 1 << 16;

  static constexpr uint32_t max_point_lights = 512;
  static constexpr uint32_t max_spot_lights = 512;
  static constexpr uint32_t max_lights = max_point_lights + max_spot_lights;

  static constexpr uint32_t max_point_shadows = 4;
  static constexpr uint32_t max_spot_shadows = 4;
  static constexpr uint32_t point_shadow_resolution = 512;
  static constexpr uint32_t spot_shadow_resolution = 1024;

  static constexpr uint32_t max_debug_lines = 1 << 20;

  static constexpr uint32_t MaterialTextureBits = 23;
  static constexpr uint32_t MaterialTextureMask = (1u << MaterialTextureBits) - 1;
  static constexpr uint32_t MaterialSamplerShift = MaterialTextureBits + 1;
  static constexpr uint32_t MaterialSamplerMask = 0xFFu;

  static constexpr uint32_t pack_material_texture(const uint32_t index, const uint32_t tex_coord,
                                                  const uint32_t sampler)
  {
    return (index & MaterialTextureMask) | ((tex_coord & 1u) << MaterialTextureBits) |
           ((sampler & MaterialSamplerMask) << MaterialSamplerShift);
  }

  struct Material {
    glm::vec4 base_color;
    glm::vec3 emissive_color;
    float metallic;
    float roughness;
    float normal_scale;
    float occlusion_scale;
    uint32_t albedo_tex;
    uint32_t metal_roughness_tex;
    uint32_t normal_tex;
    uint32_t occlusion_tex;
    uint32_t emissive_tex;
    uint32_t alpha_mode;
    float alpha_cutoff;
    uint32_t pad_0;
    uint32_t pad_1;
  };

  struct Primitive {
    uint32_t first_index;
    uint32_t index_count;
    uint32_t vertex_offset;
    uint32_t vertex_count;
    glm::vec4 local_bounds;
  };

  struct Geometry {
    glm::mat4 transform;
    glm::vec4 bounds;
    GPUPrimitive primitive;
    GPUMaterial material;
    uint32_t flags;
    uint32_t pad{};
  };

  struct CullFilter {
    std::array<glm::vec4, 6> planes;
    uint32_t include_mask;
    uint32_t exclude_mask;
    uint32_t cull_flags;
    uint32_t base;
  };

  struct Light {
    glm::vec3 position;
    float inv_range;
    glm::vec3 direction;
    float angle_size;
    glm::vec3 radiance;
    float angle_offset;
  };

  struct FrameData {
    glm::mat4 inv_view_proj;
    alignas(16) glm::vec3 camera_pos;
    uint32_t window_width;
    alignas(16) glm::vec3 sun_dir;
    uint32_t window_height;
    alignas(16) glm::vec3 sun_color;
    float sun_intensity;
    alignas(16) glm::vec3 ambient;
    alignas(16) glm::vec3 ambient_indirect;
  };

  struct CascadedShadows {
    static constexpr auto Resolution = 2048;
    static constexpr auto Count = 4;
    static constexpr auto Distance = 50.0f;
    static constexpr auto Lambda = 0.75f;
    static constexpr float FilterRadius = 0.015f;
    static constexpr float Blend = 0.1f;
    glm::mat4 world_to_shadow_clip[Count];
    glm::vec4 world_units_per_texel;
    glm::vec4 filter_radius_per_texel;
    float inv_res;
    float blend;
    uint32_t cascaded_shadow_id;
    uint32_t shadow_sampler_id;
    uint32_t point_shadow_id;
    uint32_t spot_shadow_id;
  };

  struct FilterLayout {
    static constexpr uint32_t Raster = 0;
    static constexpr uint32_t CascadeBase = Raster + 1;
    static constexpr uint32_t PointShadowBase = CascadeBase + CascadedShadows::Count;
    static constexpr uint32_t SpotShadowBase = PointShadowBase + max_point_shadows * 6;
    static constexpr uint32_t Count = SpotShadowBase + max_spot_shadows;

    static constexpr uint32_t cascade(const uint32_t index) { return CascadeBase + index; }
    static constexpr uint32_t point_face(const uint32_t light, const uint32_t face)
    {
      return PointShadowBase + light * 6 + face;
    }
    static constexpr uint32_t spot(const uint32_t light) { return SpotShadowBase + light; }
  };

  struct LightsData {
    glm::mat4 spot_shadow_view_proj[max_spot_shadows];
    glm::vec4 spot_params[max_spot_shadows];
    uint32_t point_lights_base;
    uint32_t spot_lights_base;
    uint32_t point_light_count;
    uint32_t spot_light_count;
    uint32_t point_shadow_count;
    uint32_t spot_shadow_count;
    glm::vec2 shadow_near;
  };

  struct DebugLineVertex {
    glm::vec3 position;
    float pad_0;
    glm::vec3 color;
    float pad_1;
  };

  RenderInfo info_{};
  Config config_{};

  std::vector<Vertex> vertices_;
  std::vector<uint32_t> indices_;
  std::vector<Primitive> primitives_;
  bool upload_primitives_ = false;

  std::vector<Material> materials_;
  bool upload_materials_ = false;

  std::vector<GeometrySubmission> geometry_submissions_;
  uint32_t geometries_count_{};
  vk::DeviceSize geometries_size_{};

  vk::DeviceSize filters_size_{};

  uint32_t point_shadow_count_{};
  uint32_t spot_shadow_count_{};
  std::array<std::array<glm::mat4, 6>, max_point_shadows> point_shadow_view_projs_{};
  std::vector<Light> point_lights_;
  std::vector<Light> spot_lights_;

  FrameData frame_data_{};
  CascadedShadows cascaded_shadows_{};
  LightsData lights_data_{};

  vk::DeviceSize frame_data_base_{};
  vk::DeviceSize cascades_base_{};
  vk::DeviceSize lights_data_base_{};

  vk::DeviceSize frame_addr_size_{};

  std::vector<vk::UniqueSampler> samplers_;
  vk::UniqueSampler cascaded_shadow_sampler_;

  std::optional<Cascades> cascades_;

  std::optional<Buffer> vertex_buffer_;
  std::optional<Buffer> index_buffer_;
  std::optional<Buffer> primitive_buffer_;

  std::optional<Buffer> blas_buffer_;
  std::optional<Buffer> tlas_buffer_;
  std::optional<Buffer> tlas_scratch_buffer_;
  std::optional<Buffer> tlas_instance_buffer_;

  std::optional<Buffer> material_buffer_;

  std::optional<Buffer> geometries_buffer_;

  std::optional<Buffer> filter_buffer_;

  std::optional<Buffer> indirect_buffer_;
  fwrk::ResourceID indirect_id_;
  std::optional<Buffer> count_buffer_;
  fwrk::ResourceID count_id_;

  std::optional<Buffer> line_vertex_buffer_;
  std::optional<Buffer> line_draw_cmd_buffer_;
  std::optional<Buffer> line_counter_buffer_;
  fwrk::ResourceID line_vertex_buffer_id_;
  fwrk::ResourceID line_draw_cmd_buffer_id_;
  fwrk::ResourceID line_counter_buffer_id_;

  std::optional<Buffer> lights_buffer_;

  std::optional<Buffer> ray_desc_buffer_;
  fwrk::ResourceID ray_desc_buffer_id_;
  std::optional<Buffer> ray_indirect_buffer_;
  fwrk::ResourceID ray_indirect_buffer_id_;
  std::optional<Buffer> ray_hit_buffer_;
  fwrk::ResourceID ray_hit_buffer_id_;

  std::optional<Buffer> g_buffer_textures_buffer_;
  std::optional<Buffer> scene_geometry_buffer_;

  std::optional<Buffer> frame_info_buffer_;
  std::optional<Buffer> frame_addr_buffer_;

  vk::UniquePipelineLayout pipeline_layout_;

  vk::UniqueShaderModule cull_shader_module_;
  vk::UniquePipeline cull_pipeline_;

  vk::UniqueShaderModule raster_shader_module_;
  vk::UniquePipeline raster_pipeline_;

  vk::UniqueShaderModule shadow_shader_module_;
  vk::UniquePipeline shadow_pipeline_;

  vk::UniqueShaderModule probes_shader_module_;
  vk::UniquePipeline init_c0_pipeline_;
  vk::UniquePipeline init_cascades_pipeline_;
  vk::UniquePipeline indirect_dispatch_pipeline_;
  vk::UniquePipeline probes_debug_pipeline_;

  vk::UniqueShaderModule rays_shader_module_;
  vk::UniquePipeline count_c0_rays_pipeline_;
  vk::UniquePipeline count_rays_pipeline_;
  vk::UniquePipeline ray_offsets_top_pipeline_;
  vk::UniquePipeline ray_offsets_pipeline_;
  vk::UniquePipeline gen_rays_pipeline_;
  vk::UniquePipeline ray_indirect_pipeline_;
  vk::UniquePipeline trace_rays_pipeline_;

  vk::UniqueShaderModule composite_shader_module_;
  vk::UniquePipeline composite_pipeline_;

  vk::UniqueShaderModule probe_shading_shader_module_;
  vk::UniquePipeline probe_shading_pipeline_;

  vk::UniqueShaderModule blit_shader_module_;
  vk::UniquePipeline blit_pipeline_;

  vk::UniqueShaderModule debug_line_shader_module_;
  vk::UniquePipeline debug_line_indirect_pipeline_;
  vk::UniquePipeline debug_line_pipeline_;

  std::optional<Image> albedo_image_;
  std::optional<Image> normal_image_;
  std::optional<Image> pbr_image_;
  std::optional<Image> emissive_image_;
  std::optional<Image> depth_image_;

  vk::UniqueImageView albedo_view_;
  vk::UniqueImageView normal_view_;
  vk::UniqueImageView pbr_view_;
  vk::UniqueImageView emissive_view_;
  vk::UniqueImageView depth_view_;

  fwrk::ResourceID albedo_id_;
  fwrk::ResourceID normal_id_;
  fwrk::ResourceID pbr_id_;
  fwrk::ResourceID emissive_id_;
  fwrk::ResourceID depth_id_;

  std::optional<Image> cascaded_shadow_image_;
  vk::UniqueImageView cascaded_shadow_array_view_;
  fwrk::ResourceID cascaded_shadow_id_;
  std::array<vk::UniqueImageView, CascadedShadows::Count> cascaded_shadow_views_;

  std::optional<Image> point_shadow_image_;
  fwrk::ResourceID point_shadow_id_;
  vk::UniqueImageView point_shadow_array_view_;
  std::array<vk::UniqueImageView, max_point_shadows * 6> point_shadow_views_;

  std::optional<Image> spot_shadow_image_;
  fwrk::ResourceID spot_shadow_id_;
  vk::UniqueImageView spot_shadow_array_view_;
  std::array<vk::UniqueImageView, max_spot_shadows> spot_shadow_views_;

  std::optional<Image> composite_image_;
  vk::UniqueImageView composite_view_;
  fwrk::ResourceID composite_id_;

  std::vector<vk::UniqueAccelerationStructureKHR> blas_;
  std::vector<vk::DeviceAddress> blas_addresses_;
  vk::DeviceSize tlas_instances_size_{};
  vk::DeviceSize tlas_size_{};
  std::array<vk::UniqueAccelerationStructureKHR, frames_in_flight> tlas_{};
  std::array<vk::DeviceAddress, frames_in_flight> tlas_addresses_{};
  vk::DeviceSize scratch_alignment_{};
  vk::DeviceAddress tlas_scratch_address_{};

  fwrk::ResourceID tlas_id_;
  fwrk::ResourceID tlas_scratch_id_;

  void compile();

  void imgui_pass(vk::CommandBuffer cmd) const;
  void build_tlas_pass(vk::CommandBuffer cmd) const;
  void cull_pass(vk::CommandBuffer cmd);
  void raster_pass(vk::CommandBuffer cmd) const;
  void shadow_pass(vk::CommandBuffer cmd) const;
  void cascaded_shadow_pass(vk::CommandBuffer cmd) const;
  void init_c0_pass(vk::CommandBuffer cmd);
  void init_cascades_pass(vk::CommandBuffer cmd);
  void count_rays_pass(vk::CommandBuffer cmd);
  void ray_offsets_pass(vk::CommandBuffer cmd);
  void gen_rays_pass(vk::CommandBuffer cmd);
  void trace_rays_pass(vk::CommandBuffer cmd);
  void probes_debug_pass(vk::CommandBuffer cmd);
  void composite_pass(vk::CommandBuffer cmd) const;
  void probe_shading_pass(vk::CommandBuffer cmd) const;
  void blit_pass(vk::CommandBuffer cmd) const;
  void debug_line_pass(vk::CommandBuffer cmd);

  void upload_primitives();

  void upload_geometry();

  void upload_lights();

  void upload_materials();

  void update_filters() const;

  void update_frame_data();

  void update_descriptors();

  void update_cascaded_shadows();

  void create_render_targets(vk::Extent2D extent);

  void create_ray_buffers(vk::Extent2D extent);

  void create_buffers();

  void create_tlas();

  void create_pipelines(const RendererCreateInfo& create_info);

  void initialize_filters() const;

  void create_sampler();

  void create_shadow_images();

  void update_light_shadows(uint32_t point_count, uint32_t spot_count);

  void create_blas();

  void draw_geometry(vk::CommandBuffer cmd, uint32_t filter) const;

  static uint32_t pack_texture_index(const MaterialInfo::Textures::Texture& texture);

  static std::array<glm::vec4, 6> extract_frustum_planes(const glm::mat4& matrix);

  static float derive_light_range(float intensity, float exposure, float epsilon);

  static void transfer_barrier(vk::CommandBuffer cmd);

  static constexpr vk::DeviceSize align_up(vk::DeviceSize value, vk::DeviceSize align);
};
static_assert(RendererInterface<Renderer3D>);
