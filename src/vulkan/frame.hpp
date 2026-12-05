#pragma once
#include <vulkan/vulkan.hpp>

class Device;

struct Frame {
  vk::UniqueCommandPool command_pool;
  vk::UniqueCommandBuffer command_buffer;
  vk::UniqueSemaphore image_available;
  uint64_t timeline_value;
};

void create_frame(Frame& frame, const Device& device);
