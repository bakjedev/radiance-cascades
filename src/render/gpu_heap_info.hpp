#pragma once
#include <cstdint>

struct GPUHeapInfo {
  uint32_t index;
  uint64_t usage;
  uint64_t budget;
  bool local;
};

inline constexpr uint32_t MaxGPUHeaps = 16;
