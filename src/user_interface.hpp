#pragma once
#include <array>
#include <string>
#include <vector>

#include "framework/graph.hpp"
#include "render/gpu_heap_info.hpp"
#include "render/renderer_interface.hpp"

class Renderer2D;
class Renderer3D;
struct ImDrawData;
struct SDL_Window;
union SDL_Event;

class UserInterface {
public:
  explicit UserInterface(SDL_Window* window);
  ~UserInterface();

  template<RendererInterface T>
  ImDrawData* render(T& renderer)
  {
    T::imgui_new_frame();
    begin_frame();
    heap_count_ = static_cast<uint32_t>(renderer.get_heap_infos(heaps_).size());
    performance_panel(renderer.get_timings());
    if constexpr (std::is_same_v<T, Renderer2D>) {
      renderer_2d_panel(renderer);
    } else if constexpr (std::is_same_v<T, Renderer3D>) {
      renderer_3d_panel(renderer);
    }
    return end_frame();
  }

  static void process_event(const SDL_Event& sdl_event);
  [[nodiscard]] static bool consuming();

private:
  static void begin_frame();
  static ImDrawData* end_frame();
  static void renderer_2d_panel(Renderer2D& renderer);
  static void renderer_3d_panel(Renderer3D& renderer);
  void performance_panel(const fwrk::Graph::FrameTimings& timings);

  static constexpr uint32_t PerfHistory = 512;
  using Timings = std::array<float, PerfHistory>;
  using PerfPass = std::pair<std::string, Timings>;
  std::vector<PerfPass> perf_passes_;
  Timings perf_frame_{};
  uint32_t perf_head_{0};

  std::array<GPUHeapInfo, MaxGPUHeaps> heaps_{};
  uint32_t heap_count_{0};

  [[nodiscard]] std::span<const GPUHeapInfo> get_heaps() const { return {heaps_.data(), heap_count_}; }
};
