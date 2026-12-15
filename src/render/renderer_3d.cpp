#include "renderer_3d.hpp"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>

#include "imgui_impl_vulkan.h"
#include "src/render/gpu_hash_table.hpp"
#include "src/vulkan/descriptor.hpp"
#include "src/vulkan/pipeline.hpp"

namespace {
  struct CullPushConstant {
    uint64_t primitives;
    uint64_t counts;
    uint64_t indirect;
    uint64_t geometries;
    uint64_t filters;
    uint32_t geometries_count;
  };

  struct RasterPushConstant {
    glm::mat4 view_proj;
    uint64_t geometries;
    uint64_t materials;
    uint32_t textures_id;
    uint32_t samplers_id;
  };

  struct ShadowPushConstant {
    glm::mat4 view_proj;
    uint64_t geometries;
  };

  struct InitC0PushConstant {
    GpuHashTable::Handle table;
    uint64_t frame_addr;
    uint64_t settings;
    uint64_t g_buffer;
  };

  struct InitCascadesPushConstant {
    GpuHashTable::Handle lower_table;
    GpuHashTable::Handle higher_table;
    uint64_t command;
  };

  struct CountRaysPushConstant {
    GpuHashTable::Handle lower_table;
    GpuHashTable::Handle higher_table;
    uint64_t lower_num_rays;
    uint64_t higher_num_rays;
    uint64_t command;
  };

  struct OffsetsTopPushConstant {
    uint64_t command;
    uint64_t num_rays;
    uint64_t global_offset;
    uint64_t offsets;
  };

  struct OffsetsPushConstant {
    GpuHashTable::Handle lower_table;
    GpuHashTable::Handle higher_table;
    uint64_t command;
    uint64_t lower_num_rays;
    uint64_t global_offset;
    uint64_t higher_offsets;
    uint64_t lower_offsets;
  };

  struct RayGenPushConstant {
    GpuHashTable::Handle table;
    uint64_t frame_addr;
    uint64_t settings;
    uint64_t offsets;
    uint64_t g_buffer;
    uint64_t ray_desc;
    uint64_t ray_count;
  };

  struct RayIndirectPushConstant {
    uint64_t command;
  };

  struct TraceRaysPushConstant {
    uint64_t command;
    uint64_t ray_desc;
    uint64_t frame_addr;
    uint64_t settings;
    uint64_t lights;
    uint64_t tlas_address;
    uint64_t geometries;
    uint64_t scene_geometry;
    uint64_t materials;
    uint64_t ray_hit;
    uint32_t textures_id;
    uint32_t samplers_id;
  };

  struct DebugRenderer {
    uint64_t line_vertices;
    uint64_t line_counter;
    uint64_t line_draw_cmds;
    uint32_t max_lines;
  };

  struct ProbesDebugPushConstant {
    GpuHashTable::Handle table;
    DebugRenderer debug;
    uint64_t settings;
    uint32_t cascade;
  };

  struct CountC0RaysPushConstant {
    GpuHashTable::Handle table;
    uint64_t frame_addr;
    uint64_t settings;
    uint64_t num_rays;
    uint64_t g_buffer;
  };

  struct CompositePushConstant {
    uint64_t frame_addr;
    uint64_t lights;
    uint64_t g_buffer;
    uint32_t composite_id;
  };

  struct ProbeShadingPushConstant {
    uint64_t frame_addr;
    uint64_t settings;
    uint64_t g_buffer;
    uint32_t composite_id;
    uint32_t normal_id;
    uint32_t cascade;
  };

  struct BlitPushConstant {
    uint32_t composite_id;
    bool aces;
    float exposure;
  };

  struct DebugLineIndirectPushConstant {
    DebugRenderer debug;
  };

  struct DebugLinePushConstant {
    glm::mat4 view_proj;
  };

  struct IndirectDispatchPushConstant {
    GpuHashTable::Handle table;
    uint64_t command;
  };

  struct GBufferTextures {
    uint32_t albedo;
    uint32_t normal;
    uint32_t pbr;
    uint32_t emissive;
    uint32_t depth;
  };

  struct SceneGeometry {
    uint64_t primitives;
    uint64_t indices;
    uint64_t vertices;
  };

  struct alignas(16) RayHit {
    [[maybe_unused]] glm::vec3 radiance;
    [[maybe_unused]] uint32_t probe;
    [[maybe_unused]] glm::vec2 dir;
    [[maybe_unused]] uint32_t cascade;
    [[maybe_unused]] uint32_t pad;
  };

  enum TextureDescriptors {
    AlbedoTexture = 0,
    NormalTexture,
    PBRTexture,
    EmissiveTexture,
    DepthTexture,
    CascadedShadowArrayTexture,
    PointShadowArrayTexture,
    SpotShadowArrayTexture,
    CompositeTexture,
    Textures,
  };

  enum SamplerDescriptors {
    DefaultSampler = 0,
    ShadowSampler,
    TextureSamplers,
  };

  enum ImageDescriptors {
    CompositeImage = 0,
  };

  namespace CullFlags {
    [[maybe_unused]] constexpr uint32_t None = 0;
    constexpr uint32_t Frustum = 1U << 0;
    constexpr uint32_t Near = 1U << 1;
  } // namespace CullFlags

  struct CubeFace {
    glm::vec3 forward;
    glm::vec3 up;
  };

  constexpr std::array<CubeFace, 6> cube_faces = {{
      {{1, 0, 0}, {0, -1, 0}},
      {{-1, 0, 0}, {0, -1, 0}},
      {{0, 1, 0}, {0, 0, 1}},
      {{0, -1, 0}, {0, 0, -1}},
      {{0, 0, 1}, {0, -1, 0}},
      {{0, 0, -1}, {0, -1, 0}},
  }};
} // namespace

Renderer3D::Renderer3D(const RendererCreateInfo& create_info) : RenderBackend(create_info)
{
  create_buffers();
  create_tlas();
  create_render_targets(create_info.initial_extent);
  create_ray_buffers(create_info.initial_extent);
  create_shadow_images();
  create_sampler();
  create_pipelines(create_info);
  initialize_filters();
  cascades_.emplace(device_, immediate_, context_, config_);
}

Renderer3D::~Renderer3D() { device_.get().waitIdle(); }

void Renderer3D::render(RenderInfo info)
{
  info_ = std::move(info);

  const vk::Extent2D extent = {info_.window_size.first, info_.window_size.second};
  if (needs_recreate_ || extent != swapchain_.extent()) {
    device_.get().waitIdle();
    create_render_targets(extent);
    create_ray_buffers(extent);
  }

  if (!begin_frame(extent)) {
    return;
  }

  if (upload_materials_) {
    upload_materials();
    upload_materials_ = false;
  }
  if (upload_primitives_) {
    device_.get().waitIdle(); // bit blunt, could queue these uploads instead and handle the sync in next frame.
    upload_primitives();
    create_blas();
    upload_primitives_ = false;
  }

  upload_geometry();

  upload_lights();

  update_frame_data();

  update_cascaded_shadows();

  update_filters();

  if (cascades_->update(config_)) {
    should_compile_ = true;
  }

  if (should_compile_) {
    should_compile_ = false;
    compile();
  }

  execute_frame();
  end_frame();
}

GPUSampler Renderer3D::create_sampler(const Filter min_filter, const Filter mag_filter, const Wrap wrap_s,
                                      const Wrap wrap_t)
{
  const auto id = static_cast<uint32_t>(samplers_.size());
  auto& sampler = samplers_.emplace_back();

  constexpr auto to_vk_filter = [](const Filter filter) /* -> Filter, MipmapMode, Mipmapped */ {
    switch (filter) {
      case Filter::Nearest:
        return std::tuple{vk::Filter::eNearest, vk::SamplerMipmapMode::eNearest, false};
      case Filter::Linear:
        return std::tuple{vk::Filter::eLinear, vk::SamplerMipmapMode::eNearest, false};
      case Filter::NearestMipMapNearest:
        return std::tuple{vk::Filter::eNearest, vk::SamplerMipmapMode::eNearest, true};
      case Filter::LinearMipMapNearest:
        return std::tuple{vk::Filter::eLinear, vk::SamplerMipmapMode::eNearest, true};
      case Filter::NearestMipMapLinear:
        return std::tuple{vk::Filter::eNearest, vk::SamplerMipmapMode::eLinear, true};
      case Filter::LinearMipMapLinear:
        return std::tuple{vk::Filter::eLinear, vk::SamplerMipmapMode::eLinear, true};
    }
    throw std::runtime_error("Failed to convert filter");
  };

  constexpr auto to_vk_wrap = [](const Wrap wrap) {
    switch (wrap) {
      case Wrap::ClampToEdge:
        return vk::SamplerAddressMode::eClampToBorder;
      case Wrap::MirroredRepeat:
        return vk::SamplerAddressMode::eMirroredRepeat;
      case Wrap::Repeat:
        return vk::SamplerAddressMode::eRepeat;
    }
    throw std::runtime_error("Failed to convert wrap");
  };

  const auto min = to_vk_filter(min_filter);

  const auto create_info = vk::SamplerCreateInfo{}
                               .setMagFilter(std::get<0>(to_vk_filter(mag_filter)))
                               .setMinFilter(std::get<0>(min))
                               .setMipmapMode(std::get<1>(min))
                               .setAddressModeU(to_vk_wrap(wrap_s))
                               .setAddressModeV(to_vk_wrap(wrap_t))
                               .setAnisotropyEnable(vk::True)
                               .setMaxAnisotropy(device_.get_physical().getProperties().limits.maxSamplerAnisotropy)
                               .setMaxLod(std::get<2>(min) ? vk::LodClampNone : 0.25f);

  sampler = device_.get().createSamplerUnique(create_info);
  return {id};
}

GPUMaterial Renderer3D::create_material(const MaterialInfo& material)
{
  const auto id = static_cast<uint32_t>(materials_.size());
  materials_.emplace_back(material.base_color, material.emissive_color, material.metallic, material.roughness,
                          material.normal_scale, material.occlusion_scale, pack_texture_index(material.textures.albedo),
                          pack_texture_index(material.textures.metal_roughness),
                          pack_texture_index(material.textures.normal), pack_texture_index(material.textures.occlusion),
                          pack_texture_index(material.textures.emissive), material.alpha_mode, material.alpha_cutoff);
  upload_materials_ = true;
  return {id};
}

GPUPrimitive Renderer3D::create_primitive(std::span<const Vertex> vertices, std::span<const uint32_t> indices,
                                          const glm::vec4& bounds)
{
  const auto first_index = static_cast<uint32_t>(indices_.size());
  const auto vertex_offset = static_cast<uint32_t>(vertices_.size());
  vertices_.insert(vertices_.end(), vertices.begin(), vertices.end());
  indices_.insert(indices_.end(), indices.begin(), indices.end());

  const auto id = static_cast<uint32_t>(primitives_.size());
  primitives_.push_back({.first_index = first_index,
                         .index_count = static_cast<uint32_t>(indices.size()),
                         .vertex_offset = vertex_offset,
                         .vertex_count = static_cast<uint32_t>(vertices.size()),
                         .local_bounds = bounds});
  upload_primitives_ = true;
  return {id};
}

void Renderer3D::submit_geometry(const GeometrySubmission& submission) { geometry_submissions_.push_back(submission); }

void Renderer3D::submit_light(const PointLightSubmission& submission)
{
  const float max_channel =
      submission.intensity * std::max({submission.color.r, submission.color.g, submission.color.b});
  const float range =
      submission.range ? *submission.range : derive_light_range(max_channel, config_.blit.exposure, 1.0f / 256.0f);
  if (range <= 0.0f) return;

  point_lights_.emplace_back(submission.position, 1.0f / range, glm::vec3(0.0f), 0.0f,
                             submission.color * submission.intensity, 1.0f);
}

void Renderer3D::submit_light(const SpotLightSubmission& submission)
{
  const float max_channel =
      submission.intensity * std::max({submission.color.r, submission.color.g, submission.color.b});
  const float range =
      submission.range ? *submission.range : derive_light_range(max_channel, config_.blit.exposure, 1.0f / 256.0f);
  if (range <= 0.0f) return;

  const float outer =
      std::clamp(submission.outer_cone.value_or(glm::quarter_pi<float>()), 0.0001f, glm::half_pi<float>());
  const float inner = std::clamp(submission.inner_cone.value_or(0.0f), 0.0f, outer);
  const float cos_outer = std::cos(outer);
  const float cos_inner = std::cos(inner);

  const auto angle_size = 1.0f / std::max(0.001f, cos_inner - cos_outer);
  const float angle_offset = -cos_outer * angle_size;

  spot_lights_.emplace_back(submission.position, 1.0f / range, glm::normalize(submission.direction), angle_size,
                            submission.color * submission.intensity, angle_offset);
}

void Renderer3D::compile()
{
  fwrk::Graph& graph = context_.graph();

  update_descriptors();

  graph.add_compute_pass("Build TLAS")
      .set_acceleration_structure_build_write({.resource = {.id = tlas_id_}})
      .set_acceleration_structure_build_scratch({.resource = {.id = tlas_scratch_id_}})
      .set_execute([this](vk::CommandBuffer cmd) { build_tlas_pass(cmd); });

  graph.add_compute_pass("Clear debug lines")
      .set_buffer_transfer_dst({.resource = {.id = line_counter_buffer_id_}})
      .set_execute(
          [this](vk::CommandBuffer cmd) { cmd.fillBuffer(line_counter_buffer_->buffer(), 0, vk::WholeSize, 0); });

  graph.add_compute_pass("Cull")
      .set_buffer_transfer_dst({.resource = {.id = count_id_}}) // storage write inside pass
      .set_storage_buffer_write({.resource = {.id = indirect_id_}})
      .set_execute([this](vk::CommandBuffer cmd) { cull_pass(cmd); });

  graph.add_graphics_pass("Raster")
      .set_indirect_buffer_input({.resource = {.id = count_id_}})
      .set_indirect_buffer_input({.resource = {.id = indirect_id_}})
      .set_color_attachment(
          {.resource = {.id = albedo_id_}, .load_op = fwrk::LoadOp::Clear, .store_op = fwrk::StoreOp::Store})
      .set_color_attachment(
          {.resource = {.id = normal_id_}, .load_op = fwrk::LoadOp::Clear, .store_op = fwrk::StoreOp::Store})
      .set_color_attachment(
          {.resource = {.id = pbr_id_}, .load_op = fwrk::LoadOp::Clear, .store_op = fwrk::StoreOp::Store})
      .set_color_attachment(
          {.resource = {.id = emissive_id_}, .load_op = fwrk::LoadOp::Clear, .store_op = fwrk::StoreOp::Store})
      .set_depth_attachment(
          {.resource = {.id = depth_id_}, .load_op = fwrk::LoadOp::Clear, .store_op = fwrk::StoreOp::Store})
      .set_execute([this](vk::CommandBuffer cmd) { raster_pass(cmd); });

  graph.add_graphics_pass("Cascaded shadows")
      .set_indirect_buffer_input({.resource = {.id = count_id_}})
      .set_indirect_buffer_input({.resource = {.id = indirect_id_}})
      .set_depth_attachment({.resource = {.id = cascaded_shadow_id_},
                             .load_op = fwrk::LoadOp::Clear,
                             .store_op = fwrk::StoreOp::Store,
                             .clear_value = {1.0f},
                             .barrier_level_count = vk::RemainingArrayLayers})
      .set_should_render(false) // begin and end rendering manually
      .set_execute([this](vk::CommandBuffer cmd) { cascaded_shadow_pass(cmd); });

  graph.add_graphics_pass("Punctual shadows")
      .set_indirect_buffer_input({.resource = {.id = count_id_}})
      .set_indirect_buffer_input({.resource = {.id = indirect_id_}})
      .set_depth_attachment({.resource = {.id = point_shadow_id_},
                             .load_op = fwrk::LoadOp::Clear,
                             .store_op = fwrk::StoreOp::Store,
                             .clear_value = {1.0f},
                             .barrier_level_count = vk::RemainingArrayLayers})
      .set_depth_attachment({.resource = {.id = spot_shadow_id_},
                             .load_op = fwrk::LoadOp::Clear,
                             .store_op = fwrk::StoreOp::Store,
                             .clear_value = {1.0f},
                             .barrier_level_count = vk::RemainingArrayLayers})
      .set_should_render(false) // begin and end rendering manually
      .set_execute([this](vk::CommandBuffer cmd) { shadow_pass(cmd); });

  {
    const auto ids = cascades_->get_hash_tables_ids()[0];
    graph.add_compute_pass("Initialize C0")
        .set_image_read({.resource = {.id = depth_id_}})
        .set_storage_buffer_write({.resource = {.id = cascades_->get_indirect_dispatch_id()}})
        .set_buffer_transfer_dst({.resource = {.id = ids.entries}})
        .set_buffer_transfer_dst({.resource = {.id = ids.counter}})
        .set_buffer_transfer_dst({.resource = {.id = ids.keys}})
        .set_execute([this](vk::CommandBuffer cmd) { init_c0_pass(cmd); });
  }

  {
    auto& pass_builder = graph.add_compute_pass("Initialize Cascades")
                             .set_indirect_buffer_input({.resource = {.id = cascades_->get_indirect_dispatch_id()}})
                             .set_execute([this](vk::CommandBuffer cmd) { init_cascades_pass(cmd); });

    const auto ids = cascades_->get_hash_tables_ids();
    for (uint32_t i = 1; i < ids.size(); i++) {
      pass_builder.set_buffer_transfer_dst({.resource = {.id = ids[i].entries}});
      pass_builder.set_buffer_transfer_dst({.resource = {.id = ids[i].counter}});
      pass_builder.set_buffer_transfer_dst({.resource = {.id = ids[i].keys}});
    }
  }

  {
    auto& pass_builder = graph.add_compute_pass("Count rays")
                             .set_indirect_buffer_input({.resource = {.id = cascades_->get_indirect_dispatch_id()}})
                             .set_buffer_transfer_dst({.resource = {.id = cascades_->get_num_rays_id()}})
                             .set_image_read({.resource = {.id = depth_id_}})
                             .set_execute([this](vk::CommandBuffer cmd) { count_rays_pass(cmd); });

    for (const auto& ids: cascades_->get_hash_tables_ids()) {
      pass_builder.set_storage_buffer_read({.resource = {.id = ids.entries}});
    }
  }

  {
    auto& pass_builder = graph.add_compute_pass("Ray offsets")
                             .set_indirect_buffer_input({.resource = {.id = cascades_->get_indirect_dispatch_id()}})
                             .set_storage_buffer_read({.resource = {.id = cascades_->get_num_rays_id()}})
                             .set_buffer_transfer_dst({.resource = {.id = cascades_->get_ray_offsets_id()}})
                             .set_execute([this](vk::CommandBuffer cmd) { ray_offsets_pass(cmd); });

    for (const auto& ids: cascades_->get_hash_tables_ids()) {
      pass_builder.set_storage_buffer_read({.resource = {.id = ids.entries}});
      pass_builder.set_storage_buffer_read({.resource = {.id = ids.keys}});
      pass_builder.set_storage_buffer_read({.resource = {.id = ids.counter}});
    }
  }

  {
    auto& pass_builder = graph.add_compute_pass("Generate Rays")
                             .set_storage_buffer_write({.resource = {.id = cascades_->get_ray_offsets_id()}})
                             .set_buffer_transfer_dst({.resource = {.id = ray_indirect_buffer_id_}})
                             .set_storage_buffer_write({.resource = {.id = ray_desc_buffer_id_}})
                             .set_image_read({.resource = {.id = depth_id_}})
                             .set_image_read({.resource = {.id = normal_id_}})
                             .set_execute([this](vk::CommandBuffer cmd) { gen_rays_pass(cmd); });

    for (const auto& ids: cascades_->get_hash_tables_ids()) {
      pass_builder.set_storage_buffer_read({.resource = {.id = ids.entries}});
    }
  }

  graph.add_compute_pass("Trace rays")
      .set_acceleration_structure_build_read({.resource = {.id = tlas_id_}})
      .set_indirect_buffer_input({.resource = {.id = ray_indirect_buffer_id_}})
      .set_storage_buffer_write({.resource = {.id = ray_hit_buffer_id_}})
      .set_storage_buffer_read({.resource = {.id = ray_desc_buffer_id_}})
      .set_execute([this](vk::CommandBuffer cmd) { trace_rays_pass(cmd); });

  if (config_.debug.show_probes) {
    auto& pass_builder = graph.add_compute_pass("Create probe debug")
                             .set_indirect_buffer_input({.resource = {.id = cascades_->get_indirect_dispatch_id()}})
                             .set_storage_buffer_write({.resource = {.id = line_vertex_buffer_id_}})
                             .set_storage_buffer_write({.resource = {.id = line_counter_buffer_id_}})
                             .set_execute([this](vk::CommandBuffer cmd) { probes_debug_pass(cmd); });

    for (const auto& ids: cascades_->get_hash_tables_ids()) {
      pass_builder.set_buffer_transfer_dst({.resource = {.id = ids.counter}});
      pass_builder.set_buffer_transfer_dst({.resource = {.id = ids.keys}});
    }
  }

  if (config_.debug.shade_probes) {
    graph.add_compute_pass("Probes shading")
        .set_image_read({.resource = {.id = normal_id_}})
        .set_image_read({.resource = {.id = depth_id_}})
        .set_storage_image_write({.resource = {.id = composite_id_}})
        .set_execute([this](vk::CommandBuffer cmd) { probe_shading_pass(cmd); });
  } else {
    graph.add_compute_pass("Composite")
        .set_image_read({.resource = {.id = albedo_id_}})
        .set_image_read({.resource = {.id = normal_id_}})
        .set_image_read({.resource = {.id = pbr_id_}})
        .set_image_read({.resource = {.id = emissive_id_}})
        .set_image_read({.resource = {.id = depth_id_}})
        .set_image_read({.resource = {.id = cascaded_shadow_id_}})
        .set_image_read({.resource = {.id = point_shadow_id_}})
        .set_image_read({.resource = {.id = spot_shadow_id_}})
        .set_storage_image_write({.resource = {.id = composite_id_}})
        .set_execute([this](vk::CommandBuffer cmd) { composite_pass(cmd); });
  }

  graph.add_graphics_pass("Blit")
      .set_image_read({.resource = {.id = composite_id_}})
      .set_color_attachment(
          {.resource = {.id = swapchain_proxy_}, .load_op = fwrk::LoadOp::DontCare, .store_op = fwrk::StoreOp::Store})
      .set_execute([this](vk::CommandBuffer cmd) { blit_pass(cmd); });

  graph.add_graphics_pass("Debug lines pass")
      .set_storage_buffer_read(
          {.resource = {.id = line_counter_buffer_id_}, .stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT})
      .set_storage_buffer_write(
          {.resource = {.id = line_draw_cmd_buffer_id_},
           .stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT}) // transitioned to indirect inside pass
      .set_vertex_buffer_input({.resource = {.id = line_vertex_buffer_id_}})
      .set_color_attachment(
          {.resource = {.id = swapchain_proxy_}, .load_op = fwrk::LoadOp::Load, .store_op = fwrk::StoreOp::Store})
      .set_should_render(false) // can't call dispatch while rendering so doing it manually
      .set_execute([this](vk::CommandBuffer cmd) { debug_line_pass(cmd); });

  graph.add_graphics_pass("ImGui")
      .set_color_attachment({
          .resource = {.id = swapchain_proxy_},
          .load_op = fwrk::LoadOp::Load,
          .store_op = fwrk::StoreOp::Store,
      })
      .set_execute([this](vk::CommandBuffer cmd) { imgui_pass(cmd); });

  graph.set_image_end_state(swapchain_proxy_,
                            {VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_NONE, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR});

  graph.compile();
}

void Renderer3D::imgui_pass(vk::CommandBuffer cmd) const
{
  ImGui_ImplVulkan_RenderDrawData(info_.imgui_draw_data, cmd);
}

void Renderer3D::build_tlas_pass(vk::CommandBuffer cmd) const
{
  const auto instances = vk::AccelerationStructureGeometryInstancesDataKHR{}.setArrayOfPointers(vk::False).setData(
      tlas_instance_buffer_->device_address().value() + tlas_instances_size_ * current_frame_);

  const auto geometry =
      vk::AccelerationStructureGeometryKHR{}.setGeometryType(vk::GeometryTypeKHR::eInstances).setGeometry(instances);

  const auto build = vk::AccelerationStructureBuildGeometryInfoKHR{}
                         .setType(vk::AccelerationStructureTypeKHR::eTopLevel)
                         .setFlags(vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild)
                         .setMode(vk::BuildAccelerationStructureModeKHR::eBuild)
                         .setDstAccelerationStructure(tlas_[current_frame_].get())
                         .setGeometries(geometry)
                         .setScratchData(tlas_scratch_address_);

  const vk::AccelerationStructureBuildRangeInfoKHR range{geometries_count_, 0, 0, 0};
  cmd.buildAccelerationStructuresKHR(build, &range);
}

void Renderer3D::cull_pass(vk::CommandBuffer cmd)
{
  cmd.fillBuffer(count_buffer_->buffer(), 0, sizeof(uint32_t) * FilterLayout::Count, 0);

  const auto barrier = vk::BufferMemoryBarrier2{}
                           .setSrcStageMask(vk::PipelineStageFlagBits2::eTransfer)
                           .setSrcAccessMask(vk::AccessFlagBits2::eTransferWrite)
                           .setDstStageMask(vk::PipelineStageFlagBits2::eComputeShader)
                           .setDstAccessMask(vk::AccessFlagBits2::eShaderStorageWrite)
                           .setSrcQueueFamilyIndex(vk::QueueFamilyIgnored)
                           .setDstQueueFamilyIndex(vk::QueueFamilyIgnored)
                           .setSize(count_buffer_->size())
                           .setOffset(0)
                           .setBuffer(count_buffer_->buffer());
  cmd.pipelineBarrier2(vk::DependencyInfo{}.setBufferMemoryBarriers(barrier));
  context_.update_resource_tracked_state(
      count_id_, {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});

  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline_layout_.get(), 0, 1, &bindless_descriptor_set_, 0,
                         nullptr);

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, cull_pipeline_.get());

  const CullPushConstant push_constant{
      .primitives = primitive_buffer_->device_address().value(),
      .counts = count_buffer_->device_address().value(),
      .indirect = indirect_buffer_->device_address().value(),
      .geometries = geometries_buffer_->device_address().value() + geometries_size_ * current_frame_,
      .filters = filter_buffer_->device_address().value() + filters_size_ * current_frame_,
      .geometries_count = geometries_count_};

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(CullPushConstant), &push_constant);

  const uint32_t gx = (geometries_count_ + 255) / 256;
  constexpr uint32_t gy = FilterLayout::Count;
  cmd.dispatch(gx, gy, 1);
}

void Renderer3D::raster_pass(vk::CommandBuffer cmd) const
{
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipeline_layout_.get(), 0, 1, &bindless_descriptor_set_, 0,
                         nullptr);

  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, raster_pipeline_.get());

  const vk::Viewport viewport{
      0.0f, 0.0f, static_cast<float>(info_.window_size.first), static_cast<float>(info_.window_size.second),
      0.0f, 1.0f};
  cmd.setViewport(0, 1, &viewport);

  const vk::Rect2D scissor{vk::Offset2D{0, 0}, vk::Extent2D{info_.window_size.first, info_.window_size.second}};
  cmd.setScissor(0, 1, &scissor);

  const RasterPushConstant push_constant{
      .view_proj = info_.projection * info_.view,
      .geometries = geometries_buffer_->device_address().value() + geometries_size_ * current_frame_,
      .materials = material_buffer_->device_address().value(),
      .textures_id = Textures,
      .samplers_id = TextureSamplers};

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(RasterPushConstant),
                    &push_constant);

  constexpr VkDeviceSize offset = 0;
  const auto vertex_buffer = vertex_buffer_->buffer();
  const auto index_buffer = index_buffer_->buffer();
  cmd.bindVertexBuffers(0, 1, &vertex_buffer, &offset);
  cmd.bindIndexBuffer(index_buffer, offset, vk::IndexType::eUint32);

  draw_geometry(cmd, FilterLayout::Raster);
}

void Renderer3D::cascaded_shadow_pass(vk::CommandBuffer cmd) const
{
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, shadow_pipeline_.get());

  constexpr vk::Viewport viewport{
      0.0f, 0.0f, static_cast<float>(CascadedShadows::Resolution), static_cast<float>(CascadedShadows::Resolution),
      0.0f, 1.0f};
  cmd.setViewport(0, 1, &viewport);
  constexpr vk::Rect2D scissor{vk::Offset2D{0, 0},
                               vk::Extent2D{CascadedShadows::Resolution, CascadedShadows::Resolution}};
  cmd.setScissor(0, 1, &scissor);

  vk::RenderingAttachmentInfo attachment_info{};
  attachment_info.setImageLayout(vk::ImageLayout::eDepthStencilAttachmentOptimal);
  attachment_info.setLoadOp(vk::AttachmentLoadOp::eClear);
  attachment_info.setStoreOp(vk::AttachmentStoreOp::eStore);
  attachment_info.setClearValue({1.0f});

  vk::RenderingInfo rendering_info{};
  rendering_info.setRenderArea({{0, 0}, {CascadedShadows::Resolution, CascadedShadows::Resolution}});
  rendering_info.setLayerCount(1);
  rendering_info.setPDepthAttachment(&attachment_info);

  for (uint32_t i = 0; i < CascadedShadows::Count; i++) {
    attachment_info.setImageView(cascaded_shadow_views_[i].get());
    cmd.beginRendering(&rendering_info);

    const float filter_texels = cascaded_shadows_.filter_radius_per_texel[static_cast<int>(i)];
    cmd.setDepthBias(0.0f, (filter_texels + 2.0f) / static_cast<float>(CascadedShadows::Resolution),
                     filter_texels + 1.0f);

    const ShadowPushConstant push_constant{
        .view_proj = cascaded_shadows_.world_to_shadow_clip[i],
        .geometries = geometries_buffer_->device_address().value() + geometries_size_ * current_frame_,
    };

    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(ShadowPushConstant),
                      &push_constant);

    draw_geometry(cmd, FilterLayout::cascade(i));
    cmd.endRendering();
  }
}

void Renderer3D::init_c0_pass(vk::CommandBuffer cmd)
{
  const auto& table = cascades_->get_hash_tables()[0];
  const auto& ids = cascades_->get_hash_tables_ids()[0];

  table.clear(cmd);

  transfer_barrier(cmd);
  context_.update_resource_tracked_state(
      ids.entries, {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});
  context_.update_resource_tracked_state(
      ids.counter, {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});
  context_.update_resource_tracked_state(
      ids.keys, {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, init_c0_pipeline_.get());

  const auto handle = table.create_handle();
  const InitC0PushConstant push_constant{
      .table = handle,
      .frame_addr = frame_addr_buffer_->device_address().value() + frame_addr_size_ * current_frame_,
      .settings = cascades_->get_settings_buffer(),
      .g_buffer = g_buffer_textures_buffer_->device_address().value(),
  };

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(InitC0PushConstant),
                    &push_constant);

  const uint32_t gx = (info_.window_size.first + 7) / 8;
  const uint32_t gy = (info_.window_size.second + 7) / 8;
  cmd.dispatch(gx, gy, 1);

  constexpr auto indirect_barrier = vk::MemoryBarrier2{
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageWrite,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageRead,
  };
  cmd.pipelineBarrier2(vk::DependencyInfo{}.setMemoryBarriers(indirect_barrier));
  context_.update_resource_tracked_state(cascades_->get_indirect_dispatch_id(),
                                         {VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, indirect_dispatch_pipeline_.get());

  const IndirectDispatchPushConstant dispatch_push_constant{
      .table = handle,
      .command = cascades_->get_indirect_dispatch_address(0),
  };

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(IndirectDispatchPushConstant),
                    &dispatch_push_constant);

  cmd.dispatch(1, 1, 1);
}

void Renderer3D::init_cascades_pass(vk::CommandBuffer cmd)
{
  const auto tables = cascades_->get_hash_tables();
  const auto ids = cascades_->get_hash_tables_ids();

  for (uint32_t i = 1; i < tables.size(); i++) {
    tables[i].clear(cmd);
    context_.update_resource_tracked_state(ids[i].entries,
                                           {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});
    context_.update_resource_tracked_state(ids[i].counter,
                                           {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});
    context_.update_resource_tracked_state(ids[i].keys,
                                           {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});
  }

  transfer_barrier(cmd);

  InitCascadesPushConstant push_constant{
      .lower_table = {},
      .higher_table = {},
      .command = cascades_->get_indirect_dispatch_address(0),
  };

  constexpr vk::MemoryBarrier2 indirect_barrier{
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageWrite | vk::AccessFlagBits2::eShaderStorageRead,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageWrite | vk::AccessFlagBits2::eShaderStorageRead,
  };

  constexpr vk::MemoryBarrier2 barrier{
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageWrite,
      vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eDrawIndirect,
      vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite |
          vk::AccessFlagBits2::eIndirectCommandRead,
  };

  for (uint32_t i = 1; i < cascades_->cascades_count(); i++) {
    if (i > 1) cmd.pipelineBarrier2(vk::DependencyInfo{}.setMemoryBarriers(barrier));

    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, init_cascades_pipeline_.get());

    const auto higher_table = tables[i].create_handle();
    push_constant.lower_table = tables[i - 1].create_handle();
    push_constant.higher_table = higher_table;
    push_constant.command = cascades_->get_indirect_dispatch_address(i - 1);
    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(InitCascadesPushConstant),
                      &push_constant);

    const auto [buffer, offset] = cascades_->get_indirect_dispatch(i - 1);
    cmd.dispatchIndirect(buffer, offset);

    cmd.pipelineBarrier2(vk::DependencyInfo{}.setMemoryBarriers(indirect_barrier));

    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, indirect_dispatch_pipeline_.get());

    const IndirectDispatchPushConstant dispatch_push_constant{
        .table = higher_table,
        .command = cascades_->get_indirect_dispatch_address(i),
    };

    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(IndirectDispatchPushConstant),
                      &dispatch_push_constant);

    cmd.dispatch(1, 1, 1);
  }

  context_.update_resource_tracked_state(
      cascades_->get_indirect_dispatch_id(),
      {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
           VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT});
}

void Renderer3D::count_rays_pass(vk::CommandBuffer cmd)
{
  const auto tables = cascades_->get_hash_tables();

  cmd.fillBuffer(cascades_->get_num_rays_buffer(), 0, vk::WholeSize, 0);

  transfer_barrier(cmd);

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, count_c0_rays_pipeline_.get());

  {
    const CountC0RaysPushConstant push_constant{
        .table = tables[0].create_handle(),
        .frame_addr = frame_addr_buffer_->device_address().value() + frame_addr_size_ * current_frame_,
        .settings = cascades_->get_settings_buffer(),
        .num_rays = cascades_->get_num_rays_address(0),
        .g_buffer = g_buffer_textures_buffer_->device_address().value(),
    };

    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(CountC0RaysPushConstant),
                      &push_constant);
  }

  const uint32_t gx = (info_.window_size.first + 7) / 8;
  const uint32_t gy = (info_.window_size.second + 7) / 8;
  cmd.dispatch(gx, gy, 1);

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, count_rays_pipeline_.get());

  constexpr vk::MemoryBarrier2 barrier{
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
  };

  CountRaysPushConstant push_constant{};
  for (uint32_t i = 1; i < cascades_->cascades_count(); i++) {
    cmd.pipelineBarrier2(vk::DependencyInfo{}.setMemoryBarriers(barrier));

    push_constant.lower_table = tables[i - 1].create_handle();
    push_constant.higher_table = tables[i].create_handle();
    push_constant.lower_num_rays = cascades_->get_num_rays_address(i - 1);
    push_constant.higher_num_rays = cascades_->get_num_rays_address(i);
    push_constant.command = cascades_->get_indirect_dispatch_address(i - 1);

    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(CountRaysPushConstant),
                      &push_constant);

    const auto [buffer, offset] = cascades_->get_indirect_dispatch(i - 1);
    cmd.dispatchIndirect(buffer, offset);
  }

  context_.update_resource_tracked_state(cascades_->get_num_rays_id(),
                                         {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});
}

void Renderer3D::ray_offsets_pass(vk::CommandBuffer cmd)
{
  cmd.fillBuffer(cascades_->get_ray_offsets_buffer(), 0, vk::WholeSize, 0);

  transfer_barrier(cmd);

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, ray_offsets_top_pipeline_.get());

  const auto top_index = cascades_->cascades_count() - 1;

  {
    const OffsetsTopPushConstant push_constant{
        .command = cascades_->get_indirect_dispatch_address(top_index),
        .num_rays = cascades_->get_num_rays_address(top_index),
        .global_offset = cascades_->get_global_ray_offset_address(),
        .offsets = cascades_->get_ray_offsets_address(top_index),
    };
    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(OffsetsTopPushConstant),
                      &push_constant);
  }

  {
    const auto [buffer, offset] = cascades_->get_indirect_dispatch(top_index);
    cmd.dispatchIndirect(buffer, offset);
  }

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, ray_offsets_pipeline_.get());

  constexpr vk::MemoryBarrier2 barrier{
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
  };

  OffsetsPushConstant push_constant{};
  push_constant.global_offset = cascades_->get_global_ray_offset_address();

  const auto tables = cascades_->get_hash_tables();

  for (uint32_t i = cascades_->cascades_count() - 1; i-- > 0;) {
    cmd.pipelineBarrier2(vk::DependencyInfo{}.setMemoryBarriers(barrier));

    push_constant.lower_table = tables[i].create_handle();
    push_constant.higher_table = tables[i + 1].create_handle();
    push_constant.command = cascades_->get_indirect_dispatch_address(i + 1);
    push_constant.lower_num_rays = cascades_->get_num_rays_address(i);
    push_constant.higher_offsets = cascades_->get_ray_offsets_address(i + 1);
    push_constant.lower_offsets = cascades_->get_ray_offsets_address(i);
    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(OffsetsPushConstant),
                      &push_constant);

    const auto [buffer, offset] = cascades_->get_indirect_dispatch(i + 1);
    cmd.dispatchIndirect(buffer, offset);
  }

  context_.update_resource_tracked_state(cascades_->get_ray_offsets_id(),
                                         {VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});
}

void Renderer3D::gen_rays_pass(vk::CommandBuffer cmd)
{
  cmd.fillBuffer(ray_indirect_buffer_->buffer(), 0, vk::WholeSize, 0);

  transfer_barrier(cmd);

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, gen_rays_pipeline_.get());

  {
    const RayGenPushConstant push_constant{
        .table = cascades_->get_hash_tables()[0].create_handle(),
        .frame_addr = frame_addr_buffer_->device_address().value() + frame_addr_size_ * current_frame_,
        .settings = cascades_->get_settings_buffer(),
        .offsets = cascades_->get_ray_offsets_address(0),
        .g_buffer = g_buffer_textures_buffer_->device_address().value(),
        .ray_desc = ray_desc_buffer_->device_address().value(),
        .ray_count = ray_indirect_buffer_->device_address().value() + sizeof(uint32_t) * 3,
    };

    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(RayGenPushConstant),
                      &push_constant);
  }

  const uint32_t gx = (info_.window_size.first + 7) / 8;
  const uint32_t gy = (info_.window_size.second + 7) / 8;
  cmd.dispatch(gx, gy, 1);

  constexpr vk::MemoryBarrier2 barrier{
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
  };
  cmd.pipelineBarrier2(vk::DependencyInfo{}.setMemoryBarriers(barrier));

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, ray_indirect_pipeline_.get());

  {
    const RayIndirectPushConstant push_constant{
        .command = ray_indirect_buffer_->device_address().value(),
    };

    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(RayIndirectPushConstant),
                      &push_constant);
  }

  cmd.dispatch(1, 1, 1);

  context_.update_resource_tracked_state(ray_indirect_buffer_id_,
                                         {VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT});
}

void Renderer3D::trace_rays_pass(vk::CommandBuffer cmd)
{
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, trace_rays_pipeline_.get());

  const TraceRaysPushConstant push_constant{
      .command = ray_indirect_buffer_->device_address().value(),
      .ray_desc = ray_desc_buffer_->device_address().value(),
      .frame_addr = frame_addr_buffer_->device_address().value() + frame_addr_size_ * current_frame_,
      .settings = cascades_->get_settings_buffer(),
      .lights = lights_buffer_->device_address().value(),
      .tlas_address = tlas_addresses_[current_frame_],
      .geometries = geometries_buffer_->device_address().value() + geometries_size_ * current_frame_,
      .scene_geometry = scene_geometry_buffer_->device_address().value(),
      .materials = material_buffer_->device_address().value(),
      .ray_hit = ray_hit_buffer_->device_address().value(),
      .textures_id = Textures,
      .samplers_id = TextureSamplers,
  };

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(TraceRaysPushConstant),
                    &push_constant);

  cmd.dispatchIndirect(ray_indirect_buffer_->buffer(), 0);
}

void Renderer3D::probes_debug_pass(vk::CommandBuffer cmd)
{
  const auto tables = cascades_->get_hash_tables();

  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, probes_debug_pipeline_.get());

  ProbesDebugPushConstant debug_push_constant{
      .table = {},
      .debug = {.line_vertices = line_vertex_buffer_->device_address().value(),
                .line_counter = line_counter_buffer_->device_address().value(),
                .line_draw_cmds = line_draw_cmd_buffer_->device_address().value(),
                .max_lines = max_debug_lines},
      .settings = cascades_->get_settings_buffer(),
      .cascade = 0,
  };

  for (uint32_t i = 0; i < cascades_->cascades_count(); i++) {
    debug_push_constant.table = tables[i].create_handle();
    debug_push_constant.cascade = i;
    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(ProbesDebugPushConstant),
                      &debug_push_constant);

    const auto [buffer, offset] = cascades_->get_indirect_dispatch(i);
    cmd.dispatchIndirect(buffer, offset);
  }
}

void Renderer3D::shadow_pass(vk::CommandBuffer cmd) const
{
  cmd.setDepthBias(0.0f, 0.0f, 3.0f);

  vk::RenderingAttachmentInfo attachment_info{};
  attachment_info.setImageLayout(vk::ImageLayout::eDepthStencilAttachmentOptimal);
  attachment_info.setLoadOp(vk::AttachmentLoadOp::eClear);
  attachment_info.setStoreOp(vk::AttachmentStoreOp::eStore);
  attachment_info.setClearValue({1.0f});

  vk::RenderingInfo rendering_info{};
  rendering_info.setRenderArea({{0, 0}, {point_shadow_resolution, point_shadow_resolution}});
  rendering_info.setLayerCount(1);
  rendering_info.setPDepthAttachment(&attachment_info);

  vk::Viewport viewport{
      0.0f, 0.0f, static_cast<float>(point_shadow_resolution), static_cast<float>(point_shadow_resolution), 0.0f, 1.0f};
  vk::Rect2D scissor{vk::Offset2D{0, 0}, vk::Extent2D{point_shadow_resolution, point_shadow_resolution}};
  cmd.setViewport(0, 1, &viewport);
  cmd.setScissor(0, 1, &scissor);

  for (uint32_t i = 0; i < point_shadow_count_; i++) {
    for (uint32_t j = 0; j < 6; j++) {
      attachment_info.setImageView(point_shadow_views_[i * 6 + j].get());
      cmd.beginRendering(&rendering_info);

      const ShadowPushConstant push_constant{
          .view_proj = point_shadow_view_projs_[i][j],
          .geometries = geometries_buffer_->device_address().value() + geometries_size_ * current_frame_,
      };

      cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(ShadowPushConstant),
                        &push_constant);

      draw_geometry(cmd, FilterLayout::point_face(i, j));

      cmd.endRendering();
    }
  }

  viewport.width = viewport.height = static_cast<float>(spot_shadow_resolution);
  scissor.extent = vk::Extent2D{spot_shadow_resolution, spot_shadow_resolution};
  cmd.setViewport(0, 1, &viewport);
  cmd.setScissor(0, 1, &scissor);

  rendering_info.setRenderArea({{0, 0}, {spot_shadow_resolution, spot_shadow_resolution}});
  for (uint32_t i = 0; i < spot_shadow_count_; i++) {
    attachment_info.setImageView(spot_shadow_views_[i].get());
    cmd.beginRendering(&rendering_info);

    const ShadowPushConstant push_constant{
        .view_proj = lights_data_.spot_shadow_view_proj[i],
        .geometries = geometries_buffer_->device_address().value() + geometries_size_ * current_frame_,
    };

    cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(ShadowPushConstant),
                      &push_constant);

    draw_geometry(cmd, FilterLayout::spot(i));

    cmd.endRendering();
  }
}

void Renderer3D::composite_pass(vk::CommandBuffer cmd) const
{
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, composite_pipeline_.get());

  const CompositePushConstant push_constant{
      .frame_addr = frame_addr_buffer_->device_address().value() + frame_addr_size_ * current_frame_,
      .lights = lights_buffer_->device_address().value(),
      .g_buffer = g_buffer_textures_buffer_->device_address().value(),
      .composite_id = CompositeImage,
  };

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(CompositePushConstant),
                    &push_constant);

  const uint32_t gx = (info_.window_size.first + 7) / 8;
  const uint32_t gy = (info_.window_size.second + 7) / 8;
  cmd.dispatch(gx, gy, 1);
}

void Renderer3D::probe_shading_pass(vk::CommandBuffer cmd) const
{
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, probe_shading_pipeline_.get());

  const ProbeShadingPushConstant push_constant{
      .frame_addr = frame_addr_buffer_->device_address().value() + frame_addr_size_ * current_frame_,
      .settings = cascades_->get_settings_buffer(),
      .g_buffer = g_buffer_textures_buffer_->device_address().value(),
      .composite_id = CompositeImage,
      .normal_id = NormalTexture,
      .cascade = config_.debug.shade_probes_cascade,
  };

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(ProbeShadingPushConstant),
                    &push_constant);

  const uint32_t gx = (info_.window_size.first + 7) / 8;
  const uint32_t gy = (info_.window_size.second + 7) / 8;
  cmd.dispatch(gx, gy, 1);
}

void Renderer3D::blit_pass(vk::CommandBuffer cmd) const
{
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, blit_pipeline_.get());

  const vk::Viewport viewport{0, 0, static_cast<float>(info_.window_size.first),
                              static_cast<float>(info_.window_size.second)};
  cmd.setViewport(0, 1, &viewport);

  const vk::Rect2D scissor{vk::Offset2D{0, 0}, vk::Extent2D{info_.window_size.first, info_.window_size.second}};
  cmd.setScissor(0, 1, &scissor);

  const BlitPushConstant push_constant{
      .composite_id = CompositeTexture,
      .aces = config_.blit.aces,
      .exposure = glm::pi<float>() * config_.blit.exposure,
  };

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(BlitPushConstant), &push_constant);

  cmd.draw(3, 1, 0, 0);
}

void Renderer3D::debug_line_pass(vk::CommandBuffer cmd)
{
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, debug_line_indirect_pipeline_.get());

  const DebugLineIndirectPushConstant indirect_push_constant{
      .debug = {.line_vertices = line_vertex_buffer_->device_address().value(),
                .line_counter = line_counter_buffer_->device_address().value(),
                .line_draw_cmds = line_draw_cmd_buffer_->device_address().value(),
                .max_lines = max_debug_lines},
  };

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(DebugLineIndirectPushConstant),
                    &indirect_push_constant);

  cmd.dispatch(1, 1, 1);

  const auto barrier = vk::BufferMemoryBarrier2{}
                           .setSrcStageMask(vk::PipelineStageFlagBits2::eComputeShader)
                           .setSrcAccessMask(vk::AccessFlagBits2::eShaderStorageWrite)
                           .setDstStageMask(vk::PipelineStageFlagBits2::eDrawIndirect)
                           .setDstAccessMask(vk::AccessFlagBits2::eIndirectCommandRead)
                           .setSrcQueueFamilyIndex(vk::QueueFamilyIgnored)
                           .setDstQueueFamilyIndex(vk::QueueFamilyIgnored)
                           .setSize(vk::WholeSize)
                           .setOffset(0)
                           .setBuffer(line_draw_cmd_buffer_->buffer());
  cmd.pipelineBarrier2(vk::DependencyInfo{}.setBufferMemoryBarriers(barrier));
  context_.update_resource_tracked_state(
      line_draw_cmd_buffer_id_, {VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT});

  vk::RenderingAttachmentInfo attachment_info{};
  attachment_info.setImageLayout(vk::ImageLayout::eColorAttachmentOptimal);
  attachment_info.setLoadOp(vk::AttachmentLoadOp::eLoad);
  attachment_info.setStoreOp(vk::AttachmentStoreOp::eStore);
  attachment_info.setImageView(swapchain_.image_view(image_index_));

  vk::RenderingInfo rendering_info{};
  rendering_info.setRenderArea({{0, 0}, {info_.window_size.first, info_.window_size.second}});
  rendering_info.setLayerCount(1);
  rendering_info.setColorAttachments(attachment_info);

  cmd.beginRendering(&rendering_info);

  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, debug_line_pipeline_.get());

  const vk::Viewport viewport{0.0f, 0.0f, static_cast<float>(info_.window_size.first),
                              static_cast<float>(info_.window_size.second)};
  cmd.setViewport(0, 1, &viewport);
  const vk::Rect2D scissor{vk::Offset2D{0, 0}, vk::Extent2D{info_.window_size.first, info_.window_size.second}};
  cmd.setScissor(0, 1, &scissor);

  const DebugLinePushConstant line_push_constant{
      .view_proj = info_.projection * info_.view,
  };

  cmd.pushConstants(pipeline_layout_.get(), vk::ShaderStageFlagBits::eAll, 0, sizeof(DebugLinePushConstant),
                    &line_push_constant);

  constexpr VkDeviceSize offset = 0;
  const auto vertex_buffer = line_vertex_buffer_->buffer();
  cmd.bindVertexBuffers(0, 1, &vertex_buffer, &offset);

  cmd.drawIndirect(line_draw_cmd_buffer_->buffer(), 0, 1, sizeof(vk::DrawIndirectCommand));

  cmd.endRendering();
}

void Renderer3D::create_blas()
{
  blas_.clear();
  blas_.resize(primitives_.size());
  blas_addresses_.clear();
  blas_addresses_.resize(primitives_.size());

  constexpr vk::DeviceSize as_alignment = 256;

  std::vector<vk::DeviceSize> as_offsets(primitives_.size());
  std::vector<vk::DeviceSize> as_sizes(primitives_.size());
  vk::DeviceSize as_size = 0;

  std::vector<vk::DeviceSize> scratch_offsets(primitives_.size());
  vk::DeviceSize scratch_size = 0;

  std::vector<vk::AccelerationStructureGeometryKHR> geometries(primitives_.size());
  std::vector<vk::AccelerationStructureBuildGeometryInfoKHR> builds(primitives_.size());
  std::vector<vk::AccelerationStructureBuildRangeInfoKHR> ranges(primitives_.size());

  // Fill geometries, builds, and ranges.
  // Calculate sizes and offsets for the buffers.
  for (uint32_t i = 0; i < primitives_.size(); i++) {
    const auto& primitive = primitives_[i];
    auto triangles =
        vk::AccelerationStructureGeometryTrianglesDataKHR{}
            .setVertexFormat(vk::Format::eR32G32B32Sfloat)
            .setVertexData(vertex_buffer_->device_address().value() + primitive.vertex_offset * sizeof(Vertex))
            .setVertexStride(sizeof(Vertex))
            .setMaxVertex(primitive.vertex_count - 1)
            .setIndexType(vk::IndexType::eUint32)
            .setIndexData(index_buffer_->device_address().value() + primitive.first_index * sizeof(uint32_t));

    geometries[i] = {vk::GeometryTypeKHR::eTriangles, triangles, vk::GeometryFlagBitsKHR::eOpaque};

    builds[i] = vk::AccelerationStructureBuildGeometryInfoKHR{}
                    .setType(vk::AccelerationStructureTypeKHR::eBottomLevel)
                    .setFlags(vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace)
                    .setGeometries(geometries[i]);

    ranges[i] = vk::AccelerationStructureBuildRangeInfoKHR{
        primitive.index_count / 3,
        0,
        0,
        0,
    };

    const auto sizes = device_.get().getAccelerationStructureBuildSizesKHR(
        vk::AccelerationStructureBuildTypeKHR::eDevice, builds[i], ranges[i].primitiveCount);

    as_offsets[i] = align_up(as_size, as_alignment);
    as_sizes[i] = sizes.accelerationStructureSize;
    as_size = as_offsets[i] + as_sizes[i];

    scratch_offsets[i] = align_up(scratch_size, scratch_alignment_);
    scratch_size = scratch_offsets[i] + sizes.buildScratchSize;
  }

  // Create buffers
  blas_buffer_.emplace(device_.get_allocator(), device_.get(),
                       BufferDesc{}
                           .set_size(as_size)
                           .set_usage(vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR |
                                      vk::BufferUsageFlagBits::eShaderDeviceAddress)
                           .set_debug_name("Acceleration structure buffer"));

  const Buffer scratch_buffer{
      device_.get_allocator(), device_.get(),
      BufferDesc{}
          .set_size(scratch_size + scratch_alignment_)
          .set_usage(vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress)};
  const vk::DeviceAddress scratch_base = align_up(scratch_buffer.device_address().value(), scratch_alignment_);

  // Create BLASes and build them.
  for (uint32_t i = 0; i < primitives_.size(); i++) {
    blas_[i] = device_.get().createAccelerationStructureKHRUnique(
        vk::AccelerationStructureCreateInfoKHR{}
            .setBuffer(blas_buffer_->buffer())
            .setOffset(as_offsets[i])
            .setSize(as_sizes[i])
            .setType(vk::AccelerationStructureTypeKHR::eBottomLevel));

    blas_addresses_[i] = device_.get().getAccelerationStructureAddressKHR({blas_[i].get()});

    builds[i].dstAccelerationStructure = blas_[i].get();
    builds[i].scratchData.deviceAddress = scratch_base + scratch_offsets[i];
  }

  immediate_.submit([&](vk::CommandBuffer cmd) {
    std::vector<const vk::AccelerationStructureBuildRangeInfoKHR*> build_ranges(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
      build_ranges[i] = &ranges[i];
    }
    cmd.buildAccelerationStructuresKHR(builds, build_ranges);
  });

  // TODO: acceleration structure compaction
  // add eAllowCompaction and create a new buffer with compacted size and copy.
}

void Renderer3D::upload_primitives()
{
  BufferDesc staging_desc{
      .usage = vk::BufferUsageFlagBits::eTransferSrc,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .alloc_flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};

  const auto vertex_size = vertices_.size() * sizeof(Vertex);
  staging_desc.set_size(vertex_size);
  const Buffer staging_vertex{device_.get_allocator(), device_.get(), staging_desc};
  std::memcpy(staging_vertex.get_mapped_data(), vertices_.data(), vertex_size);

  const auto index_size = indices_.size() * sizeof(uint32_t);
  staging_desc.set_size(index_size);
  const Buffer staging_index{device_.get_allocator(), device_.get(), staging_desc};
  std::memcpy(staging_index.get_mapped_data(), indices_.data(), index_size);

  const auto primitive_size = primitives_.size() * sizeof(Primitive);
  staging_desc.set_size(primitive_size);
  const Buffer staging_primitive{device_.get_allocator(), device_.get(), staging_desc};
  std::memcpy(staging_primitive.get_mapped_data(), primitives_.data(), primitive_size);

  vertex_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{.size = vertex_size,
                 .usage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eVertexBuffer |
                          vk::BufferUsageFlagBits::eShaderDeviceAddress |
                          vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
                 .memory_usage = VMA_MEMORY_USAGE_AUTO,
                 .debug_name = "Vertex Buffer"});

  index_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{.size = index_size,
                 .usage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndexBuffer |
                          vk::BufferUsageFlagBits::eShaderDeviceAddress |
                          vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
                 .memory_usage = VMA_MEMORY_USAGE_AUTO,
                 .debug_name = "Index Buffer"});

  primitive_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{.size = primitive_size,
                 .usage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eShaderDeviceAddress,
                 .memory_usage = VMA_MEMORY_USAGE_AUTO,
                 .debug_name = "Primitive Buffer"});

  immediate_.submit([&](vk::CommandBuffer cmd) {
    vk::BufferCopy2 region{};
    region.setSize(vertex_size);

    vk::CopyBufferInfo2 info{};
    info.setSrcBuffer(staging_vertex.buffer());
    info.setDstBuffer(vertex_buffer_->buffer());
    info.setRegions(region);
    cmd.copyBuffer2(&info);

    region.setSize(index_size);
    info.setSrcBuffer(staging_index.buffer());
    info.setDstBuffer(index_buffer_->buffer());
    cmd.copyBuffer2(&info);

    region.setSize(primitive_size);
    info.setSrcBuffer(staging_primitive.buffer());
    info.setDstBuffer(primitive_buffer_->buffer());
    cmd.copyBuffer2(&info);

    const SceneGeometry scene_geometry{.primitives = primitive_buffer_->device_address().value(),
                                       .indices = index_buffer_->device_address().value(),
                                       .vertices = vertex_buffer_->device_address().value()};
    cmd.updateBuffer(scene_geometry_buffer_->buffer(), 0, sizeof(SceneGeometry), &scene_geometry);
  });

  vertices_.clear();
  indices_.clear();
  // primitives_.clear();
}

void Renderer3D::upload_geometry()
{
  auto* geometries_mapping =
      reinterpret_cast<Geometry*>(geometries_buffer_->get_mapped_data<std::byte>() + geometries_size_ * current_frame_);

  auto* tlas_instances_mapping = reinterpret_cast<vk::AccelerationStructureInstanceKHR*>(
      tlas_instance_buffer_->get_mapped_data<std::byte>() + tlas_instances_size_ * current_frame_);

  geometries_count_ = static_cast<uint32_t>(geometry_submissions_.size());
  for (uint32_t i = 0; i < geometry_submissions_.size(); i++) {
    auto& [primitive, material, transform, flags] = geometry_submissions_[i];

    const auto& bounds = primitives_.at(primitive.id).local_bounds;
    const float sx = glm::length(glm::vec3(transform[0]));
    const float sy = glm::length(glm::vec3(transform[1]));
    const float sz = glm::length(glm::vec3(transform[2]));

    const auto bounds_center = glm::vec3(transform * glm::vec4(glm::vec3(bounds), 1.0f));
    const float bounds_radius = bounds.w * glm::max(sx, glm::max(sy, sz));

    switch (materials_.at(material.id).alpha_mode) {
      case 1:
        flags |= GeometryFlags::Masked;
        break;
      case 2:
        flags |= GeometryFlags::Blend;
        break;
      default:
        break;
    }

    geometries_mapping[i] = Geometry{.transform = transform,
                                     .bounds = {bounds_center, bounds_radius},
                                     .primitive = primitive,
                                     .material = material,
                                     .flags = flags};

    const glm::mat4 transpose = glm::transpose(transform);
    VkTransformMatrixKHR vk_transform_c;
    std::memcpy(&vk_transform_c, &transpose, sizeof(vk::TransformMatrixKHR));
    vk::TransformMatrixKHR vk_transform = vk_transform_c;

    tlas_instances_mapping[i] =
        vk::AccelerationStructureInstanceKHR{}
            .setTransform(vk_transform)
            .setInstanceCustomIndex(i)
            .setMask(0xFF) // no culling
            .setFlags(vk::GeometryInstanceFlagBitsKHR::eTriangleFacingCullDisable) // no face culling
            .setAccelerationStructureReference(blas_addresses_[primitive.id]);
  }
  geometry_submissions_.clear();
}

void Renderer3D::upload_lights()
{
  constexpr auto lights_region = sizeof(Light) * max_lights;

  auto* lights_mapping =
      reinterpret_cast<Light*>(lights_buffer_->get_mapped_data<std::byte>() + lights_region * current_frame_);

  const auto point_count = static_cast<uint32_t>(std::min<size_t>(point_lights_.size(), max_point_lights));
  const auto spot_count = static_cast<uint32_t>(std::min<size_t>(spot_lights_.size(), max_spot_lights));

  update_light_shadows(point_count, spot_count);

  std::memcpy(lights_mapping, point_lights_.data(), point_count * sizeof(Light));
  std::memcpy(lights_mapping + max_point_lights, spot_lights_.data(), spot_count * sizeof(Light));

  point_lights_.clear();
  spot_lights_.clear();

  lights_data_.point_light_count = point_count;
  lights_data_.spot_light_count = spot_count;
  lights_data_.point_lights_base = max_lights * current_frame_;
  lights_data_.spot_lights_base = max_lights * current_frame_ + max_point_lights;
  lights_data_.point_shadow_count = point_shadow_count_;
  lights_data_.spot_shadow_count = spot_shadow_count_;
  lights_data_.shadow_near = glm::vec2(0.01f, 0.0f);

  std::memcpy(
      frame_info_buffer_->get_mapped_data<std::byte>() + lights_data_base_ + sizeof(LightsData) * current_frame_,
      &lights_data_, sizeof(LightsData));
}

void Renderer3D::upload_materials()
{
  device_.get().waitIdle(); // bit blunt, could queue these uploads instead and handle the sync in next frame.

  const auto material_size = materials_.size() * sizeof(Material);
  const Buffer staging{device_.get_allocator(), device_.get(),
                       BufferDesc{.size = material_size,
                                  .usage = vk::BufferUsageFlagBits::eTransferSrc,
                                  .memory_usage = VMA_MEMORY_USAGE_AUTO,
                                  .alloc_flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                                 VMA_ALLOCATION_CREATE_MAPPED_BIT}};
  std::memcpy(staging.get_mapped_data(), materials_.data(), material_size);

  material_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{.size = material_size,
                 .usage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eShaderDeviceAddress,
                 .memory_usage = VMA_MEMORY_USAGE_AUTO,
                 .debug_name = "Material buffer"});

  immediate_.submit([&](vk::CommandBuffer cmd) {
    vk::BufferCopy2 region{};
    region.setSize(material_size);

    vk::CopyBufferInfo2 info{};
    info.setSrcBuffer(staging.buffer());
    info.setDstBuffer(material_buffer_->buffer());
    info.setRegions(region);
    cmd.copyBuffer2(&info);
  });
}

void Renderer3D::update_filters() const
{
  auto* filter_mapping = reinterpret_cast<CullFilter*>(filter_buffer_->get_mapped_data<std::byte>()) +
                         FilterLayout::Count * current_frame_;

  filter_mapping[FilterLayout::Raster].planes = extract_frustum_planes(info_.projection * info_.view);

  for (uint32_t i = 0; i < CascadedShadows::Count; i++) {
    filter_mapping[FilterLayout::cascade(i)].planes = extract_frustum_planes(cascaded_shadows_.world_to_shadow_clip[i]);
  }

  for (uint32_t i = 0; i < std::min(point_shadow_count_, max_point_shadows); i++) {
    for (uint32_t j = 0; j < 6; j++) {
      filter_mapping[FilterLayout::point_face(i, j)].planes = extract_frustum_planes(point_shadow_view_projs_[i][j]);
    }
  }

  for (uint32_t i = 0; i < std::min(spot_shadow_count_, max_spot_shadows); i++) {
    filter_mapping[FilterLayout::spot(i)].planes = extract_frustum_planes(lights_data_.spot_shadow_view_proj[i]);
  }
}

void Renderer3D::update_frame_data()
{
  frame_data_.sun_dir = config_.lighting.sun_dir;
  frame_data_.sun_color = config_.lighting.sun_color;
  frame_data_.sun_intensity = config_.lighting.sun_intensity;
  frame_data_.ambient = config_.lighting.ambient;
  frame_data_.ambient_indirect = config_.lighting.ambient_indirect;
  frame_data_.inv_view_proj = glm::inverse(info_.projection * info_.view);
  frame_data_.window_width = info_.window_size.first;
  frame_data_.window_height = info_.window_size.second;
  if (!config_.debug.pause_cam_pos) frame_data_.camera_pos = -glm::vec3(info_.view[3]) * glm::mat3(info_.view);
  std::memcpy(frame_info_buffer_->get_mapped_data<std::byte>() + sizeof(FrameData) * current_frame_, &frame_data_,
              sizeof(FrameData));
}

void Renderer3D::create_render_targets(const vk::Extent2D extent)
{
  albedo_image_.emplace(device_.get_allocator(), device_.get(),
                        ImageDesc{.format = vk::Format::eR8G8B8A8Srgb,
                                  .extent = {extent.width, extent.height, 1},
                                  .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                                  .debug_name = "Albedo image"});

  normal_image_.emplace(device_.get_allocator(), device_.get(),
                        ImageDesc{.format = vk::Format::eR16G16Snorm,
                                  .extent = {extent.width, extent.height, 1},
                                  .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                                  .debug_name = "Normal image"});

  pbr_image_.emplace(device_.get_allocator(), device_.get(),
                     ImageDesc{.format = vk::Format::eR8G8B8A8Unorm,
                               .extent = {extent.width, extent.height, 1},
                               .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                               .debug_name = "PBR image"});

  emissive_image_.emplace(
      device_.get_allocator(), device_.get(),
      ImageDesc{.format = vk::Format::eB10G11R11UfloatPack32,
                .extent = {extent.width, extent.height, 1},
                .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                .debug_name = "Emissive image"});

  depth_image_.emplace(
      device_.get_allocator(), device_.get(),
      ImageDesc{.format = vk::Format::eD32Sfloat,
                .extent = {extent.width, extent.height, 1},
                .usage = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
                .debug_name = "Depth image"});

  composite_image_.emplace(device_.get_allocator(), device_.get(),
                           ImageDesc{.format = vk::Format::eR16G16B16A16Sfloat,
                                     .extent = {extent.width, extent.height, 1},
                                     .usage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
                                     .debug_name = "Composite image"});

  albedo_view_ = albedo_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eColor);
  normal_view_ = normal_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eColor);
  pbr_view_ = pbr_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eColor);
  emissive_view_ = emissive_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eColor);
  depth_view_ = depth_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eDepth);

  composite_view_ = composite_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eColor);

  fwrk::ImageImportInfo image_import_info{.type = VK_IMAGE_TYPE_2D,
                                          .size = {.width = extent.width, .height = extent.height, .depth = 1},
                                          .format = VK_FORMAT_R8G8B8A8_SRGB,
                                          .mip_count = 1,
                                          .layer_count = 1,
                                          .state = fwrk::PhysicalState::Undefined};

  if (albedo_id_) {
    context_.update_image(albedo_id_, image_import_info, albedo_image_->image());
  } else {
    albedo_id_ = context_.import_image(image_import_info, albedo_image_->image());
  }

  image_import_info.format = VK_FORMAT_R16G16_SNORM;
  if (normal_id_) {
    context_.update_image(normal_id_, image_import_info, normal_image_->image());
  } else {
    normal_id_ = context_.import_image(image_import_info, normal_image_->image());
  }

  image_import_info.format = VK_FORMAT_R8G8B8A8_UNORM;
  if (pbr_id_) {
    context_.update_image(pbr_id_, image_import_info, pbr_image_->image());
  } else {
    pbr_id_ = context_.import_image(image_import_info, pbr_image_->image());
  }

  image_import_info.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
  if (emissive_id_) {
    context_.update_image(emissive_id_, image_import_info, emissive_image_->image());
  } else {
    emissive_id_ = context_.import_image(image_import_info, emissive_image_->image());
  }

  image_import_info.format = VK_FORMAT_D32_SFLOAT;
  if (depth_id_) {
    context_.update_image(depth_id_, image_import_info, depth_image_->image());
  } else {
    depth_id_ = context_.import_image(image_import_info, depth_image_->image());
  }

  image_import_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  if (composite_id_) {
    context_.update_image(composite_id_, image_import_info, composite_image_->image());
  } else {
    composite_id_ = context_.import_image(image_import_info, composite_image_->image());
  }
}

void Renderer3D::create_ray_buffers(const vk::Extent2D extent)
{
  ray_desc_buffer_.emplace(device_.get_allocator(), device_.get(),
                           BufferDesc{}
                               .set_size(sizeof(float) * 8 * extent.width * extent.height)
                               .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress)
                               .set_debug_name("Ray Desc buffer"));
  if (ray_desc_buffer_id_) {
    context_.update_buffer(ray_desc_buffer_id_, {ray_desc_buffer_->size(), fwrk::PhysicalState::Undefined},
                           ray_desc_buffer_->buffer());
  } else {
    ray_desc_buffer_id_ =
        context_.import_buffer({ray_desc_buffer_->size(), fwrk::PhysicalState::Undefined}, ray_desc_buffer_->buffer());
  }

  ray_indirect_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{}
          .set_size(sizeof(vk::DispatchIndirectCommand) + sizeof(uint32_t))
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eIndirectBuffer |
                     vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("Ray indirect buffer"));
  if (ray_indirect_buffer_id_) {
    context_.update_buffer(ray_indirect_buffer_id_,
                           {.size = ray_indirect_buffer_->size(), .state = fwrk::PhysicalState::Undefined},
                           ray_indirect_buffer_->buffer());
  } else {
    ray_indirect_buffer_id_ =
        context_.import_buffer({.size = ray_indirect_buffer_->size(), .state = fwrk::PhysicalState::Undefined},
                               ray_indirect_buffer_->buffer());
  }

  ray_hit_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{}
          .set_size(sizeof(RayHit) * extent.width * extent.height)
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("Ray hit buffer"));
  if (ray_hit_buffer_id_) {
    context_.update_buffer(ray_hit_buffer_id_, {ray_hit_buffer_->size(), fwrk::PhysicalState::Undefined},
                           ray_hit_buffer_->buffer());
  } else {
    ray_hit_buffer_id_ =
        context_.import_buffer({ray_hit_buffer_->size(), fwrk::PhysicalState::Undefined}, ray_hit_buffer_->buffer());
  }
}

void Renderer3D::create_buffers()
{
  constexpr auto indirect_size = sizeof(vk::DrawIndexedIndirectCommand) * max_geometries;
  indirect_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{.size = indirect_size * FilterLayout::Count,
                 .usage = vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
                 .memory_usage = VMA_MEMORY_USAGE_AUTO,
                 .debug_name = "Indirect buffer"});

  indirect_id_ =
      context_.import_buffer({.size = indirect_size * FilterLayout::Count, .state = fwrk::PhysicalState::Undefined},
                             indirect_buffer_->buffer());

  count_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{.size = sizeof(uint32_t) * FilterLayout::Count,
                 .usage = vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eTransferDst |
                          vk::BufferUsageFlagBits::eShaderDeviceAddress,
                 .memory_usage = VMA_MEMORY_USAGE_AUTO,
                 .debug_name = "Count buffer"});
  count_id_ = context_.import_buffer(
      fwrk::BufferImportInfo{.size = sizeof(uint32_t) * FilterLayout::Count, .state = fwrk::PhysicalState::Undefined},
      count_buffer_->buffer());

  geometries_size_ = sizeof(Geometry) * max_geometries;
  geometries_buffer_.emplace(device_.get_allocator(), device_.get(),
                             BufferDesc{.size = geometries_size_ * frames_in_flight,
                                        .usage = vk::BufferUsageFlagBits::eShaderDeviceAddress,
                                        .memory_usage = VMA_MEMORY_USAGE_AUTO,
                                        .alloc_flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                                       VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                        .debug_name = "Geometries buffer"});

  lights_buffer_.emplace(device_.get_allocator(), device_.get(),
                         BufferDesc{.size = sizeof(Light) * max_lights * frames_in_flight,
                                    .usage = vk::BufferUsageFlagBits::eShaderDeviceAddress,
                                    .memory_usage = VMA_MEMORY_USAGE_AUTO,
                                    .alloc_flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                                   VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                    .debug_name = "Lights buffer"});

  filters_size_ = sizeof(CullFilter) * FilterLayout::Count;
  filter_buffer_.emplace(device_.get_allocator(), device_.get(),
                         BufferDesc{.size = filters_size_ * frames_in_flight,
                                    .usage = vk::BufferUsageFlagBits::eShaderDeviceAddress,
                                    .memory_usage = VMA_MEMORY_USAGE_AUTO,
                                    .alloc_flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                                   VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                    .debug_name = "Filter buffer"});

  line_vertex_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{.size = sizeof(DebugLineVertex) * max_debug_lines * 2,
                 .usage = vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
                 .memory_usage = VMA_MEMORY_USAGE_AUTO,
                 .debug_name = "Debug line vertex buffer"});
  line_vertex_buffer_id_ = context_.import_buffer(
      fwrk::BufferImportInfo{.size = line_vertex_buffer_->size(), .state = fwrk::PhysicalState::Undefined},
      line_vertex_buffer_->buffer());
  line_draw_cmd_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{.size = sizeof(vk::DrawIndirectCommand),
                 .usage = vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
                 .memory_usage = VMA_MEMORY_USAGE_AUTO,
                 .debug_name = "Debug line indirect buffer"});
  line_draw_cmd_buffer_id_ = context_.import_buffer(
      fwrk::BufferImportInfo{.size = line_draw_cmd_buffer_->size(), .state = fwrk::PhysicalState::Undefined},
      line_draw_cmd_buffer_->buffer());
  line_counter_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{.size = sizeof(uint32_t),
                 .usage = vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst,
                 .memory_usage = VMA_MEMORY_USAGE_AUTO,
                 .debug_name = "Debug line counter buffer"});
  line_counter_buffer_id_ = context_.import_buffer(
      fwrk::BufferImportInfo{.size = line_counter_buffer_->size(), .state = fwrk::PhysicalState::Undefined},
      line_counter_buffer_->buffer());

  g_buffer_textures_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{}
          .set_size(sizeof(GBufferTextures))
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("G-Buffer textures buffer"));

  scene_geometry_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{}
          .set_size(sizeof(SceneGeometry))
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("Scene geometry buffer"));

  immediate_.submit([&](vk::CommandBuffer cmd) {
    constexpr GBufferTextures textures{.albedo = AlbedoTexture,
                                       .normal = NormalTexture,
                                       .pbr = PBRTexture,
                                       .emissive = EmissiveTexture,
                                       .depth = DepthTexture};
    cmd.updateBuffer(g_buffer_textures_buffer_->buffer(), 0, sizeof(GBufferTextures), &textures);
  });

  frame_data_base_ = static_cast<vk::DeviceSize>(0);
  cascades_base_ = sizeof(FrameData) * frames_in_flight;
  lights_data_base_ = cascades_base_ + sizeof(CascadedShadows) * frames_in_flight;

  frame_info_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{}
          .set_size((sizeof(FrameData) + sizeof(CascadedShadows) + sizeof(LightsData)) * frames_in_flight)
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress)
          .set_allocate_flags(VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT)
          .set_debug_name("Frame info data buffers"));

  frame_addr_size_ = sizeof(uint64_t) * 3;
  frame_addr_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{}
          .set_size(frame_addr_size_ * frames_in_flight)
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("Frame info buffer"));

  immediate_.submit([&](vk::CommandBuffer cmd) {
    const auto address = frame_info_buffer_->device_address().value();
    for (uint32_t i = 0; i < frames_in_flight; i++) {
      std::array frame_info{address + frame_data_base_ + sizeof(FrameData) * i,
                            address + cascades_base_ + sizeof(CascadedShadows) * i,
                            address + lights_data_base_ + sizeof(LightsData) * i};
      cmd.updateBuffer(frame_addr_buffer_->buffer(), frame_addr_size_ * i, frame_addr_size_, frame_info.data());
    }
  });
}

void Renderer3D::create_tlas()
{
  scratch_alignment_ =
      device_.get_physical()
          .getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceAccelerationStructurePropertiesKHR>()
          .get<vk::PhysicalDeviceAccelerationStructurePropertiesKHR>()
          .minAccelerationStructureScratchOffsetAlignment;

  constexpr auto geometry = vk::AccelerationStructureGeometryInstancesDataKHR{}.setArrayOfPointers(vk::False);
  constexpr auto geometries =
      vk::AccelerationStructureGeometryKHR{}.setGeometryType(vk::GeometryTypeKHR::eInstances).setGeometry(geometry);

  const auto build = vk::AccelerationStructureBuildGeometryInfoKHR{}
                         .setType(vk::AccelerationStructureTypeKHR::eTopLevel)
                         .setFlags(vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild)
                         .setMode(vk::BuildAccelerationStructureModeKHR::eBuild)
                         .setGeometries(geometries);

  const auto sizes = device_.get().getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice,
                                                                         build, max_geometries);

  constexpr vk::DeviceSize as_alignment = 256;
  tlas_size_ = align_up(sizes.accelerationStructureSize, as_alignment);
  tlas_buffer_.emplace(device_.get_allocator(), device_.get(),
                       BufferDesc{}
                           .set_size(tlas_size_ * frames_in_flight)
                           .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress |
                                      vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR)
                           .set_debug_name("TLAS Buffer"));
  tlas_id_ = context_.import_buffer({.size = tlas_buffer_->size(), .state = fwrk::PhysicalState::Undefined},
                                    tlas_buffer_->buffer());

  // tlas_scratch_buffer_
  const auto tlas_scratch_size = align_up(sizes.buildScratchSize, scratch_alignment_);
  tlas_scratch_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{}
          .set_size(tlas_scratch_size + scratch_alignment_)
          .set_usage(vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress)
          .set_debug_name("TLAS Scratch Buffer"));
  tlas_scratch_address_ = align_up(tlas_scratch_buffer_->device_address().value(), scratch_alignment_);
  tlas_scratch_id_ = context_.import_buffer(
      {.size = tlas_scratch_buffer_->size(), .state = fwrk::PhysicalState::Undefined}, tlas_scratch_buffer_->buffer());

  tlas_instances_size_ = sizeof(vk::AccelerationStructureInstanceKHR) * max_geometries;
  tlas_instance_buffer_.emplace(
      device_.get_allocator(), device_.get(),
      BufferDesc{
          .size = tlas_instances_size_ * frames_in_flight,
          .usage = vk::BufferUsageFlagBits::eShaderDeviceAddress |
                   vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
          .memory_usage = VMA_MEMORY_USAGE_AUTO,
          .alloc_flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
          .debug_name = "TLAS instance buffer"});

  for (uint32_t i = 0; i < frames_in_flight; i++) {
    tlas_[i] =
        device_.get().createAccelerationStructureKHRUnique(vk::AccelerationStructureCreateInfoKHR{}
                                                               .setBuffer(tlas_buffer_->buffer())
                                                               .setOffset(tlas_size_ * i)
                                                               .setSize(sizes.accelerationStructureSize)
                                                               .setType(vk::AccelerationStructureTypeKHR::eTopLevel));
    tlas_addresses_[i] = device_.get().getAccelerationStructureAddressKHR({tlas_[i].get()});
  }
}

void Renderer3D::create_pipelines(const RendererCreateInfo& create_info)
{
  std::vector<vk::DebugUtilsObjectNameInfoEXT> debug_object_names;
  debug_object_names.reserve(14);

  auto handle_to_uint64_t = []<typename T>(T handle) -> uint64_t {
    return reinterpret_cast<uint64_t>(static_cast<T::CType>(handle));
  };
  vk::PushConstantRange push_constant_range{vk::ShaderStageFlagBits::eAll, 0, sizeof(std::byte) * 128};

  pipeline_layout_ =
      create_pipeline_layout(device_.get(), {&bindless_descriptor_set_layout_.get(), 1}, {&push_constant_range, 1});

  {
    const auto cull_shader = create_info.load_shader("assets:/shaders/3d/cull.spv");
    cull_shader_module_ = create_shader_module(device_.get(), cull_shader);


    const ComputePipelineDesc cull_pipeline_desc{.module = cull_shader_module_.get(), .layout = pipeline_layout_.get()};

    cull_pipeline_ = create_compute_pipeline(device_.get(), cull_pipeline_desc);

    debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(cull_pipeline_.get()),
                                    "Cull Pipeline");
  }

  {
    const auto raster_shader = create_info.load_shader("assets:/shaders/3d/raster.spv");
    raster_shader_module_ = create_shader_module(device_.get(), raster_shader);

    GraphicsPipelineDesc raster_pipeline_desc{};
    raster_pipeline_desc.stages.emplace_back(vk::ShaderStageFlagBits::eVertex, raster_shader_module_.get(), "vs_main");
    raster_pipeline_desc.stages.emplace_back(vk::ShaderStageFlagBits::eFragment, raster_shader_module_.get(),
                                             "fs_main");

    raster_pipeline_desc.vertex_bindings = {
        {0, sizeof(Vertex), vk::VertexInputRate::eVertex},
    };

    raster_pipeline_desc.vertex_attributes = {
        {0, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, position)},
        {1, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, normal)},
        {2, 0, vk::Format::eR32G32Sfloat, offsetof(Vertex, tex_coord_0)},
        {3, 0, vk::Format::eR32G32Sfloat, offsetof(Vertex, tex_coord_1)},
        {4, 0, vk::Format::eR32G32B32A32Sfloat, offsetof(Vertex, tangent)},
    };

    raster_pipeline_desc.add_attachment(vk::Format::eR8G8B8A8Srgb);
    raster_pipeline_desc.add_attachment(vk::Format::eR16G16Snorm);
    raster_pipeline_desc.add_attachment(vk::Format::eR8G8B8A8Unorm);
    raster_pipeline_desc.add_attachment(vk::Format::eB10G11R11UfloatPack32);

    raster_pipeline_desc.depth_format = vk::Format::eD32Sfloat;

    raster_pipeline_desc.depth_stencil.depthTestEnable = vk::True;
    raster_pipeline_desc.depth_stencil.depthWriteEnable = vk::True;
    raster_pipeline_desc.depth_stencil.depthCompareOp = vk::CompareOp::eGreater;

    raster_pipeline_desc.layout = pipeline_layout_.get();

    raster_pipeline_desc.rasterization.cullMode = vk::CullModeFlagBits::eBack;

    raster_pipeline_ = create_graphics_pipeline(device_.get(), raster_pipeline_desc);

    debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(raster_pipeline_.get()),
                                    "Raster Pipeline");
  }

  {
    const auto shadow_shader = create_info.load_shader("assets:/shaders/3d/shadow.spv");
    shadow_shader_module_ = create_shader_module(device_.get(), shadow_shader);

    GraphicsPipelineDesc shadow_pipeline_desc{};
    shadow_pipeline_desc.stages.emplace_back(vk::ShaderStageFlagBits::eVertex, shadow_shader_module_.get(), "main");

    shadow_pipeline_desc.vertex_bindings = {
        {0, sizeof(Vertex), vk::VertexInputRate::eVertex},
    };

    shadow_pipeline_desc.vertex_attributes = {
        {0, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, position)},
    };

    shadow_pipeline_desc.depth_format = vk::Format::eD32Sfloat;

    shadow_pipeline_desc.depth_stencil.depthTestEnable = vk::True;
    shadow_pipeline_desc.depth_stencil.depthWriteEnable = vk::True;
    shadow_pipeline_desc.depth_stencil.depthCompareOp = vk::CompareOp::eLess;

    shadow_pipeline_desc.layout = pipeline_layout_.get();

    shadow_pipeline_desc.rasterization.depthClampEnable = vk::True;
    shadow_pipeline_desc.rasterization.depthBiasEnable = vk::True;
    shadow_pipeline_desc.rasterization.cullMode = vk::CullModeFlagBits::eNone;

    shadow_pipeline_desc.dynamic_states.push_back(vk::DynamicState::eDepthBias);

    shadow_pipeline_ = create_graphics_pipeline(device_.get(), shadow_pipeline_desc);

    debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(shadow_pipeline_.get()),
                                    "Shadow Pipeline");
  }

  {
    const auto probes_shader = create_info.load_shader("assets:/shaders/3d/probes.spv");
    probes_shader_module_ = create_shader_module(device_.get(), probes_shader);
    {
      const ComputePipelineDesc init_c0_pipeline_desc{
          .module = probes_shader_module_.get(),
          .entry = "init_c0",
          .layout = pipeline_layout_.get(),
      };

      init_c0_pipeline_ = create_compute_pipeline(device_.get(), init_c0_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(init_c0_pipeline_.get()),
                                      "Initialize C0 Pipeline");
    }

    {
      const ComputePipelineDesc init_cascades_pipeline_desc{
          .module = probes_shader_module_.get(),
          .entry = "init_cascades",
          .layout = pipeline_layout_.get(),
      };

      init_cascades_pipeline_ = create_compute_pipeline(device_.get(), init_cascades_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(init_cascades_pipeline_.get()),
                                      "Initialize Cascades Pipeline");
    }

    {
      const ComputePipelineDesc probes_indirect_dispatch_pipeline_desc{
          .module = probes_shader_module_.get(),
          .entry = "set_indirect_dispatch",
          .layout = pipeline_layout_.get(),
      };

      indirect_dispatch_pipeline_ = create_compute_pipeline(device_.get(), probes_indirect_dispatch_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(indirect_dispatch_pipeline_.get()),
                                      "Indirect dispatch pipeline");
    }

    {
      const ComputePipelineDesc probes_debug_pipeline_desc{
          .module = probes_shader_module_.get(),
          .entry = "debug_probes",
          .layout = pipeline_layout_.get(),
      };

      probes_debug_pipeline_ = create_compute_pipeline(device_.get(), probes_debug_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(probes_debug_pipeline_.get()),
                                      "Probes Debug Pipeline");
    }
  }

  {
    const auto rays_shader = create_info.load_shader("assets:/shaders/3d/rays.spv");
    rays_shader_module_ = create_shader_module(device_.get(), rays_shader);
    {
      const ComputePipelineDesc count_c0_rays_pipeline_desc{
          .module = rays_shader_module_.get(),
          .entry = "count_c0_rays",
          .layout = pipeline_layout_.get(),
      };

      count_c0_rays_pipeline_ = create_compute_pipeline(device_.get(), count_c0_rays_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(count_c0_rays_pipeline_.get()),
                                      "Count C0 Rays Pipeline");
    }

    {
      const ComputePipelineDesc count_rays_pipeline_desc{
          .module = rays_shader_module_.get(),
          .entry = "count_rays",
          .layout = pipeline_layout_.get(),
      };

      count_rays_pipeline_ = create_compute_pipeline(device_.get(), count_rays_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(count_rays_pipeline_.get()),
                                      "Count Rays Pipeline");
    }

    {
      const ComputePipelineDesc ray_offsets_top_pipeline_desc{
          .module = rays_shader_module_.get(),
          .entry = "offsets_top",
          .layout = pipeline_layout_.get(),
      };

      ray_offsets_top_pipeline_ = create_compute_pipeline(device_.get(), ray_offsets_top_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(ray_offsets_top_pipeline_.get()),
                                      "Ray Offsets N-1 Pipeline");
    }

    {
      const ComputePipelineDesc ray_offsets_pipeline_desc{
          .module = rays_shader_module_.get(),
          .entry = "offsets",
          .layout = pipeline_layout_.get(),
      };

      ray_offsets_pipeline_ = create_compute_pipeline(device_.get(), ray_offsets_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(ray_offsets_pipeline_.get()),
                                      "Ray Offsets N-2..0 Pipeline");
    }

    {
      const ComputePipelineDesc gen_rays_pipeline_desc{
          .module = rays_shader_module_.get(),
          .entry = "generate",
          .layout = pipeline_layout_.get(),
      };

      gen_rays_pipeline_ = create_compute_pipeline(device_.get(), gen_rays_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(gen_rays_pipeline_.get()),
                                      "Gen Rays Pipeline");
    }

    {
      const ComputePipelineDesc ray_indirect_pipeline_desc{
          .module = rays_shader_module_.get(),
          .entry = "set_ray_indirect",
          .layout = pipeline_layout_.get(),
      };

      ray_indirect_pipeline_ = create_compute_pipeline(device_.get(), ray_indirect_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(ray_indirect_pipeline_.get()),
                                      "Ray indirect pipeline");
    }

    {
      const ComputePipelineDesc trace_rays_pipeline_desc{
          .module = rays_shader_module_.get(),
          .entry = "trace",
          .layout = pipeline_layout_.get(),
      };

      trace_rays_pipeline_ = create_compute_pipeline(device_.get(), trace_rays_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(trace_rays_pipeline_.get()),
                                      "Trace rays indirect pipeline");
    }
  }

  {
    const auto composite_shader = create_info.load_shader("assets:/shaders/3d/composite.spv");
    composite_shader_module_ = create_shader_module(device_.get(), composite_shader);

    const ComputePipelineDesc composite_pipeline_desc{.module = composite_shader_module_.get(),
                                                      .layout = pipeline_layout_.get()};

    composite_pipeline_ = create_compute_pipeline(device_.get(), composite_pipeline_desc);

    debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(composite_pipeline_.get()),
                                    "Composite Pipeline");
  }

  {
    const auto probe_shading_shader = create_info.load_shader("assets:/shaders/3d/probe_shading.spv");
    probe_shading_shader_module_ = create_shader_module(device_.get(), probe_shading_shader);

    const ComputePipelineDesc probe_shading_pipeline_desc{.module = probe_shading_shader_module_.get(),
                                                          .layout = pipeline_layout_.get()};

    probe_shading_pipeline_ = create_compute_pipeline(device_.get(), probe_shading_pipeline_desc);

    debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(probe_shading_pipeline_.get()),
                                    "Probe Shading Pipeline");
  }

  {
    const auto blit_shader = create_info.load_shader("assets:/shaders/blit.spv");
    blit_shader_module_ = create_shader_module(device_.get(), blit_shader);

    GraphicsPipelineDesc blit_pipeline_desc{};
    blit_pipeline_desc.stages.emplace_back(vk::ShaderStageFlagBits::eVertex, blit_shader_module_.get(), "vs_main");
    blit_pipeline_desc.stages.emplace_back(vk::ShaderStageFlagBits::eFragment, blit_shader_module_.get(), "fs_main");

    blit_pipeline_desc.depth_stencil.depthTestEnable = vk::False;
    blit_pipeline_desc.depth_stencil.depthWriteEnable = vk::False;

    blit_pipeline_desc.add_attachment(swapchain_.format());

    blit_pipeline_desc.layout = pipeline_layout_.get();

    blit_pipeline_ = create_graphics_pipeline(device_.get(), blit_pipeline_desc);

    debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(blit_pipeline_.get()),
                                    "Blit Pipeline");
  }

  {
    const auto debug_line_shader = create_info.load_shader("assets:/shaders/3d/debug_line.spv");
    debug_line_shader_module_ = create_shader_module(device_.get(), debug_line_shader);
    {
      GraphicsPipelineDesc debug_line_pipeline_desc{};
      debug_line_pipeline_desc.stages.emplace_back(vk::ShaderStageFlagBits::eVertex, debug_line_shader_module_.get(),
                                                   "vs_main");
      debug_line_pipeline_desc.stages.emplace_back(vk::ShaderStageFlagBits::eFragment, debug_line_shader_module_.get(),
                                                   "fs_main");

      debug_line_pipeline_desc.vertex_bindings = {
          {0, sizeof(DebugLineVertex), vk::VertexInputRate::eVertex},
      };

      debug_line_pipeline_desc.vertex_attributes = {
          {0, 0, vk::Format::eR32G32B32Sfloat, offsetof(DebugLineVertex, position)},
          {1, 0, vk::Format::eR32G32B32Sfloat, offsetof(DebugLineVertex, color)},
      };

      debug_line_pipeline_desc.input_assembly.topology = vk::PrimitiveTopology::eLineList;
      debug_line_pipeline_desc.rasterization.lineWidth = 0.5f;
      debug_line_pipeline_desc.rasterization.cullMode = vk::CullModeFlagBits::eNone;
      debug_line_pipeline_desc.add_attachment(swapchain_.format());
      debug_line_pipeline_desc.layout = pipeline_layout_.get();

      debug_line_pipeline_ = create_graphics_pipeline(device_.get(), debug_line_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline, handle_to_uint64_t(debug_line_pipeline_.get()),
                                      "Debug Line Pipeline");
    }

    {
      const ComputePipelineDesc debug_line_indirect_pipeline_desc{
          .module = debug_line_shader_module_.get(),
          .entry = "set_indirect",
          .layout = pipeline_layout_.get(),
      };

      debug_line_indirect_pipeline_ = create_compute_pipeline(device_.get(), debug_line_indirect_pipeline_desc);

      debug_object_names.emplace_back(vk::ObjectType::ePipeline,
                                      handle_to_uint64_t(debug_line_indirect_pipeline_.get()),
                                      "Debug Line Indirect Pipeline");
    }
  }

  for (auto& info: debug_object_names) {
    if (device_.get().setDebugUtilsObjectNameEXT(&info) != vk::Result::eSuccess) {
      throw std::runtime_error("Failed to set object name on pipeline");
    }
  }
}

void Renderer3D::initialize_filters() const
{
  for (uint32_t i = 0; i < frames_in_flight; i++) {
    auto* filter_mapping =
        reinterpret_cast<CullFilter*>(filter_buffer_->get_mapped_data<std::byte>()) + FilterLayout::Count * i;

    for (uint32_t j = 0; j < FilterLayout::Count; j++) {
      filter_mapping[j] = CullFilter{};
      filter_mapping[j].base = max_geometries * j;
    }

    filter_mapping[FilterLayout::Raster].cull_flags = CullFlags::Frustum | CullFlags::Near;

    constexpr uint32_t shadow_exclude = GeometryFlags::Masked | GeometryFlags::Blend | GeometryFlags::NoShadow;
    for (uint32_t k = 0; k < CascadedShadows::Count; k++) {
      filter_mapping[FilterLayout::cascade(k)].exclude_mask = shadow_exclude;
      filter_mapping[FilterLayout::cascade(k)].cull_flags = CullFlags::Frustum;
    }
    for (uint32_t l = FilterLayout::PointShadowBase; l < FilterLayout::Count; l++) {
      filter_mapping[l].exclude_mask = shadow_exclude;
      filter_mapping[l].cull_flags = CullFlags::Frustum | CullFlags::Near;
    }
  }
}

void Renderer3D::create_sampler()
{
  vk::SamplerCreateInfo sampler_info{};
  sampler_info.setAddressModeU(vk::SamplerAddressMode::eClampToBorder);
  sampler_info.setAddressModeV(vk::SamplerAddressMode::eClampToBorder);
  sampler_info.setMinFilter(vk::Filter::eLinear);
  sampler_info.setMagFilter(vk::Filter::eLinear);
  sampler_info.setBorderColor(vk::BorderColor::eFloatOpaqueWhite);
  sampler_info.setCompareEnable(vk::True);
  sampler_info.setCompareOp(vk::CompareOp::eLessOrEqual);
  cascaded_shadow_sampler_ = device_.get().createSamplerUnique(sampler_info);

  DescriptorWriter{}
      .add_image(3, DefaultSampler, vk::DescriptorType::eSampler, nullptr, vk::ImageLayout::eUndefined, sampler_.get())
      .add_image(3, ShadowSampler, vk::DescriptorType::eSampler, nullptr, vk::ImageLayout::eUndefined,
                 cascaded_shadow_sampler_.get())
      .update(device_.get(), bindless_descriptor_set_);
}

void Renderer3D::create_shadow_images()
{
  auto image_import = fwrk::ImageImportInfo{.type = VK_IMAGE_TYPE_2D,
                                            .size = {CascadedShadows::Resolution, CascadedShadows::Resolution, 1},
                                            .format = VK_FORMAT_D32_SFLOAT,
                                            .mip_count = 1,
                                            .layer_count = CascadedShadows::Count,
                                            .state = fwrk::PhysicalState::Undefined};

  // Cascaded shadow map
  {
    cascaded_shadow_image_.emplace(
        device_.get_allocator(), device_.get(),
        ImageDesc{}
            .set_format(vk::Format::eD32Sfloat)
            .set_extent(CascadedShadows::Resolution, CascadedShadows::Resolution)
            .set_layers(CascadedShadows::Count)
            .set_usage(vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled)
            .set_debug_name("Cascaded Shadow Image"));

    cascaded_shadow_id_ = context_.import_image(image_import, cascaded_shadow_image_->image());

    cascaded_shadow_array_view_ = cascaded_shadow_image_->create_image_view(
        device_.get(), vk::ImageAspectFlagBits::eDepth, vk::ImageViewType::e2DArray);
    for (uint32_t i = 0; i < cascaded_shadow_views_.size(); i++) {
      cascaded_shadow_views_[i] = cascaded_shadow_image_->create_image_view(
          device_.get(), vk::ImageAspectFlagBits::eDepth, vk::ImageViewType::e2D, std::nullopt, i);
    }
  }

  // Point light shadows
  {
    point_shadow_image_.emplace(
        device_.get_allocator(), device_.get(),
        ImageDesc{}
            .set_flags(vk::ImageCreateFlagBits::eCubeCompatible)
            .set_format(vk::Format::eD32Sfloat)
            .set_extent(point_shadow_resolution, point_shadow_resolution)
            .set_layers(6 * max_point_shadows)
            .set_usage(vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled)
            .set_debug_name("Point Shadow Image"));

    image_import.layer_count = point_shadow_image_->array_layers();
    image_import.size = point_shadow_image_->extent();
    point_shadow_id_ = context_.import_image(image_import, point_shadow_image_->image());

    point_shadow_array_view_ = point_shadow_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eDepth,
                                                                      vk::ImageViewType::eCubeArray);
    for (uint32_t i = 0; i < point_shadow_views_.size(); i++) {
      point_shadow_views_[i] = point_shadow_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eDepth,
                                                                      vk::ImageViewType::e2D, std::nullopt, i);
    }
  }

  // Spot light shadows
  {
    spot_shadow_image_.emplace(
        device_.get_allocator(), device_.get(),
        ImageDesc{}
            .set_format(vk::Format::eD32Sfloat)
            .set_extent(spot_shadow_resolution, spot_shadow_resolution)
            .set_layers(max_spot_shadows)
            .set_usage(vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled)
            .set_debug_name("Spot Shadow Image"));

    image_import.layer_count = spot_shadow_image_->array_layers();
    image_import.size = spot_shadow_image_->extent();
    spot_shadow_id_ = context_.import_image(image_import, spot_shadow_image_->image());

    spot_shadow_array_view_ = spot_shadow_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eDepth,
                                                                    vk::ImageViewType::e2DArray);
    for (uint32_t i = 0; i < spot_shadow_views_.size(); i++) {
      spot_shadow_views_[i] = spot_shadow_image_->create_image_view(device_.get(), vk::ImageAspectFlagBits::eDepth,
                                                                    vk::ImageViewType::e2D, std::nullopt, i);
    }
  }
  DescriptorWriter writer{};

  writer
      .add_image(2, CascadedShadowArrayTexture, vk::DescriptorType::eSampledImage, cascaded_shadow_array_view_.get(),
                 vk::ImageLayout::eShaderReadOnlyOptimal)
      .add_image(2, PointShadowArrayTexture, vk::DescriptorType::eSampledImage, point_shadow_array_view_.get(),
                 vk::ImageLayout::eShaderReadOnlyOptimal)
      .add_image(2, SpotShadowArrayTexture, vk::DescriptorType::eSampledImage, spot_shadow_array_view_.get(),
                 vk::ImageLayout::eShaderReadOnlyOptimal);

  writer.update(device_.get(), bindless_descriptor_set_);
}

void Renderer3D::update_light_shadows(const uint32_t point_count, const uint32_t spot_count)
{
  point_shadow_count_ = std::min(point_count, max_point_shadows);
  for (uint32_t i = 0; i < point_shadow_count_; i++) {
    const Light& light = point_lights_[i];
    const glm::mat4 face_proj = glm::perspective(glm::half_pi<float>(), 1.0f, 0.01f, 1.0f / light.inv_range);
    for (uint32_t j = 0; j < 6; j++) {
      const glm::mat4 face_view = glm::lookAt(light.position, light.position + cube_faces[j].forward, cube_faces[j].up);
      point_shadow_view_projs_[i][j] = face_proj * face_view;
    }
  }

  spot_shadow_count_ = std::min(spot_count, max_spot_shadows);
  for (uint32_t i = 0; i < spot_shadow_count_; ++i) {
    const Light& light = spot_lights_[i];

    const float cos_outer = std::clamp(-light.angle_offset / light.angle_size, -1.0f, 1.0f);
    const float shadow_half_angle = std::min(std::acos(cos_outer), glm::radians(80.0f));

    const glm::vec3 up =
        std::abs(light.direction.y) > 0.99f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
    const glm::mat4 view = glm::lookAt(light.position, light.position + light.direction, up);
    const glm::mat4 proj = glm::perspective(2.0f * shadow_half_angle, 1.0f, 0.01f, 1.0f / light.inv_range);
    lights_data_.spot_shadow_view_proj[i] = proj * view;
    lights_data_.spot_params[i] =
        glm::vec4(2.0f * std::tan(shadow_half_angle) / static_cast<float>(spot_shadow_resolution), 0.0f, 0.0f, 0.0f);
  }
}

void Renderer3D::draw_geometry(vk::CommandBuffer cmd, const uint32_t filter) const
{
  constexpr auto stride = sizeof(vk::DrawIndexedIndirectCommand);
  const vk::DeviceSize indirect_offset = filter * max_geometries * stride;
  const vk::DeviceSize count_offset = filter * sizeof(uint32_t);
  cmd.drawIndexedIndirectCount(indirect_buffer_->buffer(), indirect_offset, count_buffer_->buffer(), count_offset,
                               std::min<uint32_t>(geometries_count_, max_geometries), stride);
}

void Renderer3D::update_descriptors()
{
  DescriptorWriter writer{};

  writer
      .add_image(0, CompositeImage, vk::DescriptorType::eStorageImage, composite_view_.get(), vk::ImageLayout::eGeneral)
      .add_image(2, AlbedoTexture, vk::DescriptorType::eSampledImage, albedo_view_.get(),
                 vk::ImageLayout::eShaderReadOnlyOptimal)
      .add_image(2, NormalTexture, vk::DescriptorType::eSampledImage, normal_view_.get(),
                 vk::ImageLayout::eShaderReadOnlyOptimal)
      .add_image(2, PBRTexture, vk::DescriptorType::eSampledImage, pbr_view_.get(),
                 vk::ImageLayout::eShaderReadOnlyOptimal)
      .add_image(2, EmissiveTexture, vk::DescriptorType::eSampledImage, emissive_view_.get(),
                 vk::ImageLayout::eShaderReadOnlyOptimal)
      .add_image(2, DepthTexture, vk::DescriptorType::eSampledImage, depth_view_.get(),
                 vk::ImageLayout::eShaderReadOnlyOptimal)
      .add_image(2, CompositeTexture, vk::DescriptorType::eSampledImage, composite_view_.get(),
                 vk::ImageLayout::eShaderReadOnlyOptimal);

  for (uint32_t i = 0; i < texture_images_.size(); i++) {
    writer.add_image(2, Textures + i, vk::DescriptorType::eSampledImage, texture_images_.at(i).second.get(),
                     vk::ImageLayout::eShaderReadOnlyOptimal);
  }

  for (uint32_t i = 0; i < samplers_.size(); i++) {
    writer.add_image(3, TextureSamplers + i, vk::DescriptorType::eSampler, nullptr, vk::ImageLayout::eUndefined,
                     samplers_.at(i).get());
  }

  writer.update(device_.get(), bindless_descriptor_set_);
}

void Renderer3D::update_cascaded_shadows()
{
  const glm::mat4 camera_world = glm::inverse(info_.view);
  const auto camera_pos = glm::vec3(camera_world[3]);
  const glm::vec3 camera_forward = -glm::normalize(glm::vec3(camera_world[2]));

  const float tan_half_fov_x = 1.0f / std::abs(info_.projection[0][0]);
  const float tan_half_fov_y = 1.0f / std::abs(info_.projection[1][1]);

  const glm::vec4 near_center_view = glm::inverse(info_.projection) * glm::vec4(0.0f, 0.0f, 1.0f, 1.0f);
  const float near_plane = -near_center_view.z / near_center_view.w;

  const float corner_offset_sq = tan_half_fov_x * tan_half_fov_x + tan_half_fov_y * tan_half_fov_y;
  const float corner_offset = std::sqrt(corner_offset_sq);

  const glm::vec3 up =
      std::abs(frame_data_.sun_dir.y) > 0.99f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
  const glm::mat4 light_view = glm::lookAt(glm::vec3(0.0f), -frame_data_.sun_dir, up);

  float slice_near = near_plane;
  for (uint32_t i = 0; i < CascadedShadows::Count; i++) {
    const float split_fraction = static_cast<float>(i + 1) / static_cast<float>(CascadedShadows::Count);
    const float uniform_split = near_plane + (CascadedShadows::Distance - near_plane) * split_fraction;
    const float log_split = near_plane * std::pow(CascadedShadows::Distance / near_plane, split_fraction);
    const float slice_far = glm::mix(uniform_split, log_split, CascadedShadows::Lambda);

    float sphere_center_depth;
    float sphere_radius;
    const float far_clamp_threshold = (slice_far - slice_near) / (slice_far + slice_near);
    if (corner_offset_sq >= far_clamp_threshold) {
      sphere_center_depth = slice_far;
      sphere_radius = slice_far * corner_offset;
    } else {
      sphere_center_depth = 0.5f * (slice_far + slice_near) * (1.0f + corner_offset_sq);
      const float near_corner_depth = slice_near - sphere_center_depth;
      const float near_corner_distance_sq = slice_near * slice_near * corner_offset_sq;
      sphere_radius = std::sqrt(near_corner_depth * near_corner_depth + near_corner_distance_sq);
    }

    const glm::vec3 sphere_center = camera_pos + camera_forward * sphere_center_depth;

    auto sphere_center_light_view = glm::vec3(light_view * glm::vec4(sphere_center, 1.0f));

    const float world_units_per_texel = 2.0f * sphere_radius / static_cast<float>(CascadedShadows::Resolution);
    sphere_center_light_view.x = std::floor(sphere_center_light_view.x / world_units_per_texel) * world_units_per_texel;
    sphere_center_light_view.y = std::floor(sphere_center_light_view.y / world_units_per_texel) * world_units_per_texel;

    const float box_left = sphere_center_light_view.x - sphere_radius;
    const float box_right = sphere_center_light_view.x + sphere_radius;
    const float box_bottom = sphere_center_light_view.y - sphere_radius;
    const float box_top = sphere_center_light_view.y + sphere_radius;
    const float box_near = sphere_center_light_view.z + sphere_radius;
    const float box_far = sphere_center_light_view.z - sphere_radius;

    const glm::mat4 light_to_shadow_clip = glm::ortho(box_left, box_right, box_bottom, box_top, -box_near, -box_far);

    cascaded_shadows_.world_to_shadow_clip[i] = light_to_shadow_clip * light_view;
    cascaded_shadows_.world_units_per_texel[static_cast<int>(i)] = world_units_per_texel;
    cascaded_shadows_.filter_radius_per_texel[static_cast<int>(i)] =
        glm::clamp(CascadedShadows::FilterRadius / world_units_per_texel, 1.0f, 4.0f);

    slice_near = slice_far;
  }

  cascaded_shadows_.inv_res = 1.0 / CascadedShadows::Resolution;
  cascaded_shadows_.blend = CascadedShadows::Blend;

  cascaded_shadows_.cascaded_shadow_id = CascadedShadowArrayTexture;
  cascaded_shadows_.shadow_sampler_id = ShadowSampler;
  cascaded_shadows_.point_shadow_id = PointShadowArrayTexture;
  cascaded_shadows_.spot_shadow_id = SpotShadowArrayTexture;

  std::memcpy(
      frame_info_buffer_->get_mapped_data<std::byte>() + cascades_base_ + sizeof(CascadedShadows) * current_frame_,
      &cascaded_shadows_, sizeof(CascadedShadows));
}

uint32_t Renderer3D::pack_texture_index(const MaterialInfo::Textures::Texture& texture)
{
  if (texture.index == UINT32_MAX) return UINT32_MAX;

  assert(texture.index < MaterialTextureMask);
  assert(texture.tex_coord <= 1);
  assert(texture.sampler <= MaterialSamplerMask);
  return pack_material_texture(texture.index, texture.tex_coord, texture.sampler);
}

std::array<glm::vec4, 6> Renderer3D::extract_frustum_planes(const glm::mat4& matrix)
{
  constexpr auto normalize_plane = [](const glm::vec4& plane) {
    const float inv_length = 1.0f / glm::length(glm::vec3(plane));
    return plane * inv_length;
  };

  const glm::mat4 transpose = glm::transpose(matrix);
  return {
      normalize_plane(transpose[3] + transpose[0]), // left
      normalize_plane(transpose[3] - transpose[0]), // right
      normalize_plane(transpose[3] + transpose[1]), // bottom
      normalize_plane(transpose[3] - transpose[1]), // top
      normalize_plane(transpose[3] - transpose[2]), // far
      normalize_plane(transpose[2]), // near
  };
}

float Renderer3D::derive_light_range(const float intensity, const float exposure, const float epsilon)
{
  if (intensity <= 0.0f) return 0.0f;
  const float eps = epsilon / exposure;
  return std::sqrt(intensity / eps) * 1.5f;
}

void Renderer3D::transfer_barrier(vk::CommandBuffer cmd)
{
  constexpr vk::MemoryBarrier2 transfer_barrier{
      vk::PipelineStageFlagBits2::eTransfer,
      vk::AccessFlagBits2::eTransferWrite,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
  };
  cmd.pipelineBarrier2(vk::DependencyInfo{}.setMemoryBarriers(transfer_barrier));
}

constexpr vk::DeviceSize Renderer3D::align_up(const vk::DeviceSize value, const vk::DeviceSize align)
{
  return (value + align - 1) & ~(align - 1);
}
