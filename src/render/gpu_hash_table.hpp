#pragma once
#include <optional>

#include "src/vulkan/buffer.hpp"
#include "src/vulkan/device.hpp"

class GpuHashTable {
public:
  struct Entry {
    uint64_t key;
    uint32_t value;
  };

  struct Handle {
    uint64_t entries;
    uint64_t counter;
    uint64_t keys;
    uint32_t capacity_mask;
    uint32_t entry_count;
  };

  GpuHashTable(const Device& device, const uint32_t entry_count, const uint32_t load_factor = 2)
  {
    const uint32_t count = std::bit_ceil(
        entry_count *
        load_factor); // load factor to give space for open addressing and round up to nearest power of 2 for mask

    entry_buffer_.emplace(
        device.get_allocator(), device.get(),
        BufferDesc{}
            .set_size(sizeof(Entry) * count)
            .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst));

    counter_buffer_.emplace(
        device.get_allocator(), device.get(),
        BufferDesc{}
            .set_size(sizeof(uint32_t))
            .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst));

    keys_buffer_.emplace(
        device.get_allocator(), device.get(),
        BufferDesc{}
            .set_size(sizeof(Entry::key) * entry_count)
            .set_usage(vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eTransferDst));

    capacity_mask_ = count - 1;
    entry_count_ = entry_count;
  }

  [[nodiscard]] Handle create_handle() const
  {
    if (!entry_buffer_ || !counter_buffer_ || !keys_buffer_)
      return {.entries = UINT64_MAX, .counter = UINT64_MAX, .keys = UINT64_MAX, .capacity_mask = 0, .entry_count = 0};
    return {
        .entries = entry_buffer_->device_address().value(),
        .counter = counter_buffer_->device_address().value(),
        .keys = keys_buffer_->device_address().value(),
        .capacity_mask = capacity_mask_,
        .entry_count = entry_count_,
    };
  }

  void clear(vk::CommandBuffer cmd) const
  {
    cmd.fillBuffer(entry_buffer_->buffer(), 0, entry_buffer_->size(), 0xFFFFFFFFu);
    cmd.fillBuffer(counter_buffer_->buffer(), 0, counter_buffer_->size(), 0);
    // cmd.fillBuffer(keys_buffer_->buffer(), 0, keys_buffer_->size(), 0);
  }

  [[nodiscard]] const Buffer& get_entry_buffer() const { return *entry_buffer_; }
  [[nodiscard]] const Buffer& get_counter_buffer() const { return *counter_buffer_; }
  [[nodiscard]] const Buffer& get_keys_buffer() const { return *keys_buffer_; }

  [[nodiscard]] uint32_t capacity() const { return capacity_mask_ + 1; }
  [[nodiscard]] uint32_t size() const { return entry_count_; }

private:
  std::optional<Buffer> entry_buffer_;
  std::optional<Buffer> counter_buffer_;
  std::optional<Buffer> keys_buffer_;
  uint32_t capacity_mask_;
  uint32_t entry_count_;
};
