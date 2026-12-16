#include "gpu_cascades.hpp"
#include <framework/context.hpp>
#include "renderer_3d.hpp"
#include "src/render/gpu_hash_table.hpp"

Cascades::Cascades(const Device& device, ImmediateSubmit& immediate, fwrk::Context& context,
                   const Renderer3DConfig& config)
{
  device_ = &device;
  immediate_ = &immediate;
  context_ = &context;

  create_settings_buffer();
  update_settings(config);
  create_hash_tables();
}

void Cascades::create_hash_tables()
{
  device_->get().waitIdle();

  hash_tables_.clear();
  hash_tables_.reserve(settings_.cascades);
  hash_tables_ids_.resize(settings_.cascades);

  num_rays_bases_.clear();
  num_rays_bases_.reserve(settings_.cascades);
  uint64_t num_rays_size = 0;

  ray_offsets_bases_.clear();
  ray_offsets_bases_.reserve(settings_.cascades);
  uint64_t ray_offsets_size = sizeof(uint32_t);

  for (uint32_t i = 0; i < settings_.cascades; i++) {
    auto& hash_table = hash_tables_.emplace_back(*device_, settings_.base_probes >> (2 * i));
    auto& [entries_id, counter_id, keys_id] = hash_tables_ids_[i];
    auto info = fwrk::BufferImportInfo{.size = vk::WholeSize, .state = fwrk::PhysicalState::Undefined};

    info.size = hash_table.get_entry_buffer().size();
    if (entries_id) {
      context_->update_buffer(entries_id, info, hash_table.get_entry_buffer().buffer());
    } else {
      entries_id = context_->import_buffer(info, hash_table.get_entry_buffer().buffer());
    }

    info.size = hash_table.get_counter_buffer().size();
    if (counter_id) {
      context_->update_buffer(counter_id, info, hash_table.get_counter_buffer().buffer());
    } else {
      counter_id = context_->import_buffer(info, hash_table.get_counter_buffer().buffer());
    }

    info.size = hash_table.get_keys_buffer().size();
    if (keys_id) {
      context_->update_buffer(keys_id, info, hash_table.get_keys_buffer().buffer());
    } else {
      keys_id = context_->import_buffer(info, hash_table.get_keys_buffer().buffer());
    }

    num_rays_bases_.emplace_back(num_rays_size);
    num_rays_size += sizeof(uint32_t) * hash_table.size();

    ray_offsets_bases_.emplace_back(ray_offsets_size);
    ray_offsets_size += sizeof(uint32_t) * hash_table.size();
  }

  hash_tables_buffer_.emplace(
      device_->get_allocator(), device_->get(),
      BufferDesc{}
          .set_size(sizeof(GpuHashTable::Handle) * settings_.cascades)
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("Hash tables buffer"));

  immediate_->submit([this](vk::CommandBuffer cmd) {
    constexpr auto size = sizeof(GpuHashTable::Handle);
    for (uint32_t i = 0; i < hash_tables_.size(); i++) {
      const auto handle = hash_tables_[i].create_handle();
      cmd.updateBuffer(hash_tables_buffer_->buffer(), size * i, size, &handle);
    }
  });

  num_rays_buffer_.emplace(
      device_->get_allocator(), device_->get(),
      BufferDesc{}
          .set_size(num_rays_size)
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("Num Rays Buffer"));

  auto buffer_info = fwrk::BufferImportInfo{.size = num_rays_buffer_->size(), .state = fwrk::PhysicalState::Undefined};
  if (num_rays_id_) {
    context_->update_buffer(num_rays_id_, buffer_info, num_rays_buffer_->buffer());
  } else {
    num_rays_id_ = context_->import_buffer(buffer_info, num_rays_buffer_->buffer());
  }

  ray_offsets_buffer_.emplace(
      device_->get_allocator(), device_->get(),
      BufferDesc{}
          .set_size(ray_offsets_size)
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("Ray Offsets Buffer"));
  buffer_info.size = ray_offsets_buffer_->size();
  if (ray_offsets_id_) {
    context_->update_buffer(ray_offsets_id_, buffer_info, ray_offsets_buffer_->buffer());
  } else {
    ray_offsets_id_ = context_->import_buffer(buffer_info, ray_offsets_buffer_->buffer());
  }

  // 3 floats for fluence, 1 32-bit uint for both transmittance and count packed together, for each direction in each
  // probe.
  const auto base_dirs = 2 * settings_.base_dir_res * settings_.base_dir_res;
  probes_size_ = sizeof(float) * 4 * settings_.base_probes * base_dirs;
  probes_buffer_.emplace(
      device_->get_allocator(), device_->get(),
      BufferDesc{}
          .set_size(probes_size_ * settings_.cascades)
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("Probes buffer"));
  buffer_info.size = probes_buffer_->size();
  if (probes_id_) {
    context_->update_buffer(probes_id_, buffer_info, probes_buffer_->buffer());
  } else {
    probes_id_ = context_->import_buffer(buffer_info, probes_buffer_->buffer());
  }


  indirect_dispatch_buffer_.emplace(
      device_->get_allocator(), device_->get(),
      BufferDesc{}
          .set_size((sizeof(vk::DispatchIndirectCommand) + sizeof(uint32_t)) * settings_.cascades)
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eIndirectBuffer)
          .set_debug_name("Indirect dispatch buffer"));
  if (indirect_dispatch_id_) {
    context_->update_buffer(indirect_dispatch_id_,
                            {.size = indirect_dispatch_buffer_->size(), .state = fwrk::PhysicalState::Undefined},
                            indirect_dispatch_buffer_->buffer());
  } else {
    indirect_dispatch_id_ =
        context_->import_buffer({.size = indirect_dispatch_buffer_->size(), .state = fwrk::PhysicalState::Undefined},
                                indirect_dispatch_buffer_->buffer());
  }
}

void Cascades::create_settings_buffer()
{
  auto settings_buffer_desc =
      BufferDesc{}
          .set_size(sizeof(Settings))
          .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst)
          .set_debug_name("Cascades Settings");
  settings_buffer_.emplace(device_->get_allocator(), device_->get(), settings_buffer_desc);

  settings_buffer_desc.set_allocate_flags(VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                          VMA_ALLOCATION_CREATE_MAPPED_BIT);
  settings_buffer_desc.set_usage(vk::BufferUsageFlagBits::eTransferSrc);
  settings_staging_buffer_.emplace(device_->get_allocator(), device_->get(), settings_buffer_desc);
}

bool Cascades::update(const Renderer3DConfig& config)
{
  if (config.version <= settings_version_) return false;
  settings_version_ = config.version;
  const bool recreate_hash_tables = config.cascades.cascades != settings_.cascades ||
                                    config.cascades.base_probes != settings_.base_probes ||
                                    config.cascades.base_dir_res != settings_.base_dir_res;
  update_settings(config);
  if (recreate_hash_tables) create_hash_tables();
  return recreate_hash_tables;
}

uint64_t Cascades::get_settings_buffer() const { return settings_buffer_->device_address().value(); }

std::span<const GpuHashTable> Cascades::get_hash_tables() const { return hash_tables_; }
std::span<const Cascades::BufferIDs> Cascades::get_hash_tables_ids() const { return hash_tables_ids_; }

uint64_t Cascades::get_indirect_dispatch_address(const uint32_t cascade) const
{
  if (cascade >= settings_.cascades) return UINT64_MAX;
  return indirect_dispatch_buffer_->device_address().value() +
         (sizeof(vk::DispatchIndirectCommand) + sizeof(uint32_t)) * cascade;
}

std::pair<vk::Buffer, uint64_t> Cascades::get_indirect_dispatch(const uint32_t cascade) const
{
  if (cascade >= settings_.cascades) return {};
  return {indirect_dispatch_buffer_->buffer(), (sizeof(vk::DispatchIndirectCommand) + sizeof(uint32_t)) * cascade};
}

fwrk::ResourceID Cascades::get_indirect_dispatch_id() const { return indirect_dispatch_id_; }

uint64_t Cascades::get_num_rays_address(const uint32_t cascade) const
{
  if (cascade >= settings_.cascades) return UINT64_MAX;
  return num_rays_buffer_->device_address().value() + num_rays_bases_[cascade];
}

vk::Buffer Cascades::get_num_rays_buffer() const { return num_rays_buffer_->buffer(); }

fwrk::ResourceID Cascades::get_num_rays_id() const { return num_rays_id_; }

uint64_t Cascades::get_global_ray_offset_address() const { return ray_offsets_buffer_->device_address().value(); }

uint64_t Cascades::get_ray_offsets_address(const uint32_t cascade) const
{
  if (cascade >= settings_.cascades) return UINT64_MAX;
  return ray_offsets_buffer_->device_address().value() + ray_offsets_bases_[cascade];
}

vk::Buffer Cascades::get_ray_offsets_buffer() const { return ray_offsets_buffer_->buffer(); }

fwrk::ResourceID Cascades::get_ray_offsets_id() const { return ray_offsets_id_; }

uint64_t Cascades::get_probes_address(const uint32_t cascade) const
{
  return probes_buffer_->device_address().value() + probes_size_ * cascade;
}

vk::Buffer Cascades::get_probes_buffer() const { return probes_buffer_->buffer(); }

fwrk::ResourceID Cascades::get_probes_id() const { return probes_id_; }

uint64_t Cascades::get_tables_address() const { return hash_tables_buffer_->device_address().value(); }

uint32_t Cascades::cascades_count() const { return settings_.cascades; }

void Cascades::update_settings(const Renderer3DConfig& config)
{
  settings_.cascades = config.cascades.cascades;
  settings_.base_probes = config.cascades.base_probes;
  settings_.base_spacing = config.cascades.base_spacing;
  settings_.base_lod_radius = config.cascades.base_lod_radius;
  settings_.base_dir_res = config.cascades.base_dir_res;

  if (!settings_staging_buffer_ || !settings_buffer_) return;

  std::memcpy(settings_staging_buffer_->get_mapped_data(), &settings_, sizeof(Settings));

  immediate_->submit([this](vk::CommandBuffer cmd) {
    vk::BufferCopy2 region{};
    region.setSize(sizeof(Settings));
    vk::CopyBufferInfo2 info{};
    info.setSrcBuffer(settings_staging_buffer_->buffer());
    info.setDstBuffer(settings_buffer_->buffer());
    info.setRegions(region);
    cmd.copyBuffer2(&info);
  });
}
