#pragma once
#include <vector>
#include "framework/types/resource.hpp"
#include "src/vulkan/buffer.hpp"

class GpuHashTable;
struct Renderer3DConfig;
namespace fwrk {
  class Context;
}
class ImmediateSubmit;
class Device;

class Cascades {
public:
  struct BufferIDs {
    fwrk::ResourceID entries;
    fwrk::ResourceID counter;
    fwrk::ResourceID keys;
  };

  Cascades(const Device& device, ImmediateSubmit& immediate, fwrk::Context& context, const Renderer3DConfig& config);

  bool update(const Renderer3DConfig& config);

  [[nodiscard]] uint64_t get_settings_buffer() const;

  [[nodiscard]] std::span<const GpuHashTable> get_hash_tables() const;
  [[nodiscard]] std::span<const BufferIDs> get_hash_tables_ids() const;

  [[nodiscard]] uint64_t get_indirect_dispatch_address(uint32_t cascade) const;
  [[nodiscard]] std::pair<vk::Buffer, uint64_t> get_indirect_dispatch(uint32_t cascade) const;
  [[nodiscard]] fwrk::ResourceID get_indirect_dispatch_id() const;

  [[nodiscard]] uint64_t get_num_rays_address(uint32_t cascade) const;
  [[nodiscard]] vk::Buffer get_num_rays_buffer() const;
  [[nodiscard]] fwrk::ResourceID get_num_rays_id() const;

  [[nodiscard]] uint64_t get_global_ray_offset_address() const;
  [[nodiscard]] uint64_t get_ray_offsets_address(uint32_t cascade) const;
  [[nodiscard]] vk::Buffer get_ray_offsets_buffer() const;
  [[nodiscard]] fwrk::ResourceID get_ray_offsets_id() const;

  [[nodiscard]] uint64_t get_probes_address(uint32_t cascade) const;
  [[nodiscard]] vk::Buffer get_probes_buffer() const;
  [[nodiscard]] fwrk::ResourceID get_probes_id() const;

  [[nodiscard]] uint64_t get_tables_address() const;

  [[nodiscard]] uint32_t cascades_count() const;

private:
  void update_settings(const Renderer3DConfig& config);
  void create_settings_buffer();
  void create_hash_tables();

  const Device* device_;
  ImmediateSubmit* immediate_;
  fwrk::Context* context_;

  std::vector<GpuHashTable> hash_tables_;
  std::vector<BufferIDs> hash_tables_ids_;
  std::optional<Buffer> hash_tables_buffer_;

  std::optional<Buffer> num_rays_buffer_;
  fwrk::ResourceID num_rays_id_;
  std::vector<uint64_t> num_rays_bases_;

  std::optional<Buffer> ray_offsets_buffer_;
  fwrk::ResourceID ray_offsets_id_;
  std::vector<uint64_t> ray_offsets_bases_;

  std::optional<Buffer> probes_buffer_;
  fwrk::ResourceID probes_id_;
  uint64_t probes_size_{};

  std::optional<Buffer> indirect_dispatch_buffer_;
  fwrk::ResourceID indirect_dispatch_id_;

  struct Settings {
    uint32_t cascades;
    uint32_t base_probes;
    float base_spacing;
    float base_lod_radius;
    uint32_t base_dir_res;
  } settings_{};
  std::optional<Buffer> settings_buffer_;
  std::optional<Buffer> settings_staging_buffer_;
  uint64_t settings_version_ = 0;
};
