#include "render_backend.hpp"

#include "imgui_impl_vulkan.h"
#include "src/vulkan/buffer.hpp"
#include "src/vulkan/descriptor.hpp"

RenderBackend::RenderBackend(const RendererCreateInfo& create_info) :
    instance_(create_info.instance_extensions), device_(instance_.get(), create_info.create_surface(instance_.get())),
    swapchain_(device_, create_info.initial_extent, vk::ImageUsageFlagBits::eColorAttachment),
    context_(create_fwrk_context()), immediate_(device_)
{
  for (Frame& frame: frames_) {
    create_frame(frame, device_);
  }

  submit_semaphores_.resize(swapchain_.image_count());
  for (auto& semaphore: submit_semaphores_) {
    semaphore = device_.get().createSemaphoreUnique({});
  }

  vk::SemaphoreTypeCreateInfo semaphore_type_info{vk::SemaphoreType::eTimeline, 0};
  const vk::SemaphoreCreateInfo semaphore_create_info{{}, &semaphore_type_info};
  in_flight_semaphore_ = device_.get().createSemaphoreUnique(semaphore_create_info);

  constexpr vk::SamplerCreateInfo sampler_info{};
  sampler_ = device_.get().createSamplerUnique(sampler_info);

  // ----------------------------------------
  // Descriptors
  // ----------------------------------------
  std::array sizes{vk::DescriptorPoolSize{vk::DescriptorType::eStorageImage, 100},
                   vk::DescriptorPoolSize{vk::DescriptorType::eStorageBuffer, 100},
                   vk::DescriptorPoolSize{vk::DescriptorType::eSampledImage, 100},
                   vk::DescriptorPoolSize{vk::DescriptorType::eSampler, 100},
                   vk::DescriptorPoolSize{vk::DescriptorType::eUniformBuffer, 100}};
  descriptor_pool_ =
      create_descriptor_pool(device_.get(), sizes, 1, vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind);

  // Bindless
  {
    bindless_descriptor_set_layout_ = create_descriptor_set_layout(
        device_.get(),
        DescriptorSetLayoutDesc{}
            .add_binding(0, vk::DescriptorType::eStorageImage, vk::ShaderStageFlagBits::eAll,
                         vk::DescriptorBindingFlagBits::ePartiallyBound, 100)
            .add_binding(
                1, vk::DescriptorType::eStorageBuffer, vk::ShaderStageFlagBits::eAll,
                vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eUpdateAfterBind, 100)
            .add_binding(2, vk::DescriptorType::eSampledImage, vk::ShaderStageFlagBits::eAll,
                         vk::DescriptorBindingFlagBits::ePartiallyBound, 100)
            .add_binding(3, vk::DescriptorType::eSampler, vk::ShaderStageFlagBits::eAll,
                         vk::DescriptorBindingFlagBits::ePartiallyBound, 100)
            .add_binding(4, vk::DescriptorType::eUniformBuffer, vk::ShaderStageFlagBits::eAll,
                         vk::DescriptorBindingFlagBits::ePartiallyBound, 100)
            .set_layout_flags(vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool));

    bindless_descriptor_set_ = device_.get()
                                   .allocateDescriptorSets(vk::DescriptorSetAllocateInfo{}
                                                               .setDescriptorPool(*descriptor_pool_)
                                                               .setSetLayouts(*bindless_descriptor_set_layout_))
                                   .front();
  }

  // ----------------------------------------
  // ImGui
  // ----------------------------------------
  ImGui_ImplVulkan_InitInfo imgui_vulkan_info = {};
  imgui_vulkan_info.ApiVersion = vk::ApiVersion13;
  imgui_vulkan_info.Instance = instance_.get();
  imgui_vulkan_info.PhysicalDevice = device_.get_physical();
  imgui_vulkan_info.Device = device_.get();
  imgui_vulkan_info.QueueFamily = device_.get_queue_family();
  imgui_vulkan_info.Queue = device_.get_queue();
  imgui_vulkan_info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE;
  imgui_vulkan_info.MinImageCount = 2;
  imgui_vulkan_info.ImageCount = swapchain_.image_count();
  imgui_vulkan_info.UseDynamicRendering = true;
  imgui_vulkan_info.PipelineInfoMain.PipelineRenderingCreateInfo.sType =
      VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
  imgui_vulkan_info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
  std::array imgui_format{static_cast<VkFormat>(swapchain_.format())};
  imgui_vulkan_info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = imgui_format.data();

  auto imgui_shader = create_info.load_shader("assets:shaders/imgui.spv");
  imgui_vulkan_info.CustomShaderVertCreateInfo = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0U,
                                                  imgui_shader.size(),
                                                  reinterpret_cast<const uint32_t*>(imgui_shader.data())};

  ImGui_ImplVulkan_Init(&imgui_vulkan_info);

  // ----------------------------------------
  // Imports
  // ----------------------------------------
  import_swapchain_images();
  swapchain_proxy_ = context_.create_proxy();
}

RenderBackend::~RenderBackend() { ImGui_ImplVulkan_Shutdown(); }

bool RenderBackend::begin_frame(const vk::Extent2D extent)
{
  if (extent.width == 0 || extent.height == 0) return false;
  const Frame& frame = frames_.at(current_frame_);

  const vk::SemaphoreWaitInfo wait_info{{}, in_flight_semaphore_.get(), frame.timeline_value};
  const vk::Result result = device_.get().waitSemaphores(&wait_info, UINT64_MAX);
  if (result != vk::Result::eSuccess) {
    throw std::runtime_error("Failed to wait for timeline semaphore: " + vk::to_string(result));
  }

  if (needs_recreate_ || extent != swapchain_.extent()) {
    device_.get().waitIdle();
    swapchain_.recreate({extent.width, extent.height});
    import_swapchain_images();
    needs_recreate_ = false;
    should_compile_ = true;
  }

  const auto image_index = swapchain_.acquire_next_image(frame.image_available.get());
  if (!image_index) {
    needs_recreate_ = true;
    return false;
  }
  image_index_ = image_index.value();

  context_.update_proxy(swapchain_proxy_, swapchain_imports_.at(image_index_));
  context_.update_resource_tracked_state(
      swapchain_proxy_, {VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_IMAGE_LAYOUT_UNDEFINED});

  device_.get().resetCommandPool(frame.command_pool.get());
  frame.command_buffer->begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
  return true;
}

void RenderBackend::execute_frame()
{
  context_.graph().execute(frames_.at(current_frame_).command_buffer.get(), current_frame_);
}

void RenderBackend::end_frame()
{
  Frame& frame = frames_.at(current_frame_);
  frame.command_buffer->end();

  frame.timeline_value = ++timeline_counter_;

  vk::SemaphoreSubmitInfo wait_semaphore{};
  wait_semaphore.setSemaphore(frame.image_available.get());
  wait_semaphore.setStageMask(vk::PipelineStageFlagBits2::eColorAttachmentOutput);

  std::array<vk::SemaphoreSubmitInfo, 2> signal_semaphores{};
  signal_semaphores[0].setSemaphore(submit_semaphores_.at(image_index_).get());
  signal_semaphores[0].setStageMask(vk::PipelineStageFlagBits2::eAllCommands);
  signal_semaphores[1].setSemaphore(in_flight_semaphore_.get());
  signal_semaphores[1].setValue(frame.timeline_value);
  signal_semaphores[1].setStageMask(vk::PipelineStageFlagBits2::eAllCommands);

  vk::CommandBufferSubmitInfo command_buffer_info{};
  command_buffer_info.setCommandBuffer(frame.command_buffer.get());

  vk::SubmitInfo2 submit_info{};
  submit_info.setWaitSemaphoreInfos(wait_semaphore);
  submit_info.setSignalSemaphoreInfos(signal_semaphores);
  submit_info.setCommandBufferInfos(command_buffer_info);

  device_.get_queue().submit2(submit_info);

  if (!swapchain_.present(device_.get_queue(), image_index_, submit_semaphores_.at(image_index_).get())) {
    needs_recreate_ = true;
  }

  current_frame_ = (current_frame_ + 1) % frames_in_flight;
}

void RenderBackend::window_resize(const int width, const int height)
{
  swapchain_.recreate({static_cast<uint32_t>(width), static_cast<uint32_t>(height)});
  import_swapchain_images();
}

fwrk::Graph::FrameTimings RenderBackend::get_timings() { return context_.graph().get_timings(); }

void RenderBackend::request_recompile() { should_compile_ = true; }

void RenderBackend::imgui_new_frame() { ImGui_ImplVulkan_NewFrame(); }

GPUImage RenderBackend::create_texture(const std::span<const uint8_t> data, const std::pair<uint32_t, uint32_t>& size,
                                       const bool srgb)
{
  const auto [width, height] = size;
  const auto mips = static_cast<uint32_t>(std::bit_width(std::max(width, height)));

  auto image = Image(device_.get_allocator(), device_.get(),
                     ImageDesc{}
                         .set_extent(size.first, size.second)
                         .set_format(srgb ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm)
                         .set_usage(vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst |
                                    vk::ImageUsageFlagBits::eTransferSrc)
                         .set_mips(mips)
                         .set_debug_name(std::format("Texture {}", texture_images_.size())));

  const vk::DeviceSize buffer_size = data.size() * sizeof(data[0]);
  const auto staging = Buffer(device_.get_allocator(), device_.get(),
                              BufferDesc{}
                                  .set_size(buffer_size)
                                  .set_usage(vk::BufferUsageFlagBits::eTransferSrc)
                                  .set_allocate_flags(VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));

  void* mapped;
  vmaMapMemory(device_.get_allocator(), staging.allocation(), &mapped);
  memcpy(mapped, data.data(), buffer_size);
  vmaUnmapMemory(device_.get_allocator(), staging.allocation());

  immediate_.submit([&](vk::CommandBuffer cmd) {
    auto barrier = vk::ImageMemoryBarrier2{}
                       .setSrcStageMask(vk::PipelineStageFlagBits2::eNone)
                       .setSrcAccessMask(vk::AccessFlagBits2::eNone)
                       .setDstStageMask(vk::PipelineStageFlagBits2::eCopy | vk::PipelineStageFlagBits2::eBlit)
                       .setDstAccessMask(vk::AccessFlagBits2::eTransferWrite)
                       .setOldLayout(vk::ImageLayout::eUndefined)
                       .setNewLayout(vk::ImageLayout::eTransferDstOptimal)
                       .setSrcQueueFamilyIndex(vk::QueueFamilyIgnored)
                       .setDstQueueFamilyIndex(vk::QueueFamilyIgnored)
                       .setSubresourceRange({vk::ImageAspectFlagBits::eColor, 0, mips, 0, 1})
                       .setImage(image.image());
    cmd.pipelineBarrier2(vk::DependencyInfo{}.setImageMemoryBarriers(barrier));

    const vk::BufferImageCopy2 region{
        0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {0, 0, 0}, {size.first, size.second, 1}};

    cmd.copyBufferToImage2(
        vk::CopyBufferToImageInfo2{staging.buffer(), image.image(), vk::ImageLayout::eTransferDstOptimal, 1, &region});

    barrier.setSubresourceRange({vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1});

    auto mip_w = static_cast<int32_t>(width);
    auto mip_h = static_cast<int32_t>(height);
    for (uint32_t i = 1; i < mips; i++) {
      barrier.subresourceRange.setBaseMipLevel(i - 1);
      barrier.setSrcStageMask(i == 1 ? vk::PipelineStageFlagBits2::eCopy : vk::PipelineStageFlagBits2::eBlit)
          .setSrcAccessMask(vk::AccessFlagBits2::eTransferWrite)
          .setDstStageMask(vk::PipelineStageFlagBits2::eBlit)
          .setDstAccessMask(vk::AccessFlagBits2::eTransferRead)
          .setOldLayout(vk::ImageLayout::eTransferDstOptimal)
          .setNewLayout(vk::ImageLayout::eTransferSrcOptimal);
      cmd.pipelineBarrier2(vk::DependencyInfo{}.setImageMemoryBarriers(barrier));

      const int32_t next_w = std::max(mip_w / 2, 1);
      const int32_t next_h = std::max(mip_h / 2, 1);

      const auto blit = vk::ImageBlit2{}
                            .setSrcSubresource({vk::ImageAspectFlagBits::eColor, i - 1, 0, 1})
                            .setSrcOffsets({vk::Offset3D{0, 0, 0}, vk::Offset3D{mip_w, mip_h, 1}})
                            .setDstSubresource({vk::ImageAspectFlagBits::eColor, i, 0, 1})
                            .setDstOffsets({vk::Offset3D{0, 0, 0}, vk::Offset3D{next_w, next_h, 1}});

      cmd.blitImage2(vk::BlitImageInfo2{}
                         .setSrcImage(image.image())
                         .setSrcImageLayout(vk::ImageLayout::eTransferSrcOptimal)
                         .setDstImage(image.image())
                         .setDstImageLayout(vk::ImageLayout::eTransferDstOptimal)
                         .setRegions(blit)
                         .setFilter(vk::Filter::eLinear));

      barrier.setSrcStageMask(vk::PipelineStageFlagBits2::eBlit)
          .setSrcAccessMask(vk::AccessFlagBits2::eTransferRead)
          .setDstStageMask(vk::PipelineStageFlagBits2::eFragmentShader)
          .setDstAccessMask(vk::AccessFlagBits2::eShaderSampledRead)
          .setOldLayout(vk::ImageLayout::eTransferSrcOptimal)
          .setNewLayout(vk::ImageLayout::eShaderReadOnlyOptimal);
      cmd.pipelineBarrier2(vk::DependencyInfo{}.setImageMemoryBarriers(barrier));

      mip_w = next_w;
      mip_h = next_h;
    }

    barrier.subresourceRange.baseMipLevel = mips - 1;
    barrier.setSrcStageMask(mips == 1 ? vk::PipelineStageFlagBits2::eCopy : vk::PipelineStageFlagBits2::eBlit)
        .setSrcAccessMask(vk::AccessFlagBits2::eTransferWrite)
        .setDstStageMask(vk::PipelineStageFlagBits2::eFragmentShader)
        .setDstAccessMask(vk::AccessFlagBits2::eShaderSampledRead)
        .setOldLayout(vk::ImageLayout::eTransferDstOptimal)
        .setNewLayout(vk::ImageLayout::eShaderReadOnlyOptimal);
    cmd.pipelineBarrier2(vk::DependencyInfo{}.setImageMemoryBarriers(barrier));
  });

  texture_images_.emplace_back(std::move(image),
                               image.create_image_view(device_.get(), vk::ImageAspectFlagBits::eColor));
  return GPUImage{static_cast<uint32_t>(texture_images_.size() - 1)};
}

void RenderBackend::import_swapchain_images()
{
  swapchain_imports_.resize(swapchain_.image_count());

  const fwrk::ImageImportInfo swapchain_image_info{.type = VK_IMAGE_TYPE_2D,
                                                   .size = {swapchain_.extent().width, swapchain_.extent().height, 1},
                                                   .format = static_cast<VkFormat>(swapchain_.format()),
                                                   .mip_count = 1,
                                                   .layer_count = 1,
                                                   .state = fwrk::PhysicalState::Undefined};

  for (uint32_t i = 0; i < swapchain_.image_count(); i++) {
    fwrk::ResourceID& res = swapchain_imports_[i];
    if (res) {
      context_.update_image(res, swapchain_image_info, swapchain_.image(i));
    } else {
      res = context_.import_image(swapchain_image_info, swapchain_.image(i), "Swapchain image");
    }
  }
}

fwrk::Context RenderBackend::create_fwrk_context() const
{
  return fwrk::Context(
      {.vulkan = {instance_.get(), device_.get_physical(), device_.get(), frames_in_flight},
       .allocator = nullptr,
       .debug_markers =
           fwrk::DebugMarkerInfo{.cmd_begin = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
                                     vkGetInstanceProcAddr(instance_.get(), "vkCmdBeginDebugUtilsLabelEXT")),
                                 .cmd_end = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
                                     vkGetInstanceProcAddr(instance_.get(), "vkCmdEndDebugUtilsLabelEXT"))},
       .timestamps = true});
}

std::span<const GPUHeapInfo> RenderBackend::get_heap_infos(std::span<GPUHeapInfo> out) const
{
  const VkPhysicalDeviceMemoryProperties* properties = nullptr;
  vmaGetMemoryProperties(device_.get_allocator(), &properties);

  VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
  vmaGetHeapBudgets(device_.get_allocator(), budgets);

  const size_t count = std::min<size_t>(properties->memoryHeapCount, out.size());
  for (size_t i = 0; i < count; i++) {
    out[i] = {
        .index = static_cast<uint32_t>(i),
        .usage = budgets[i].usage,
        .budget = budgets[i].budget,
        .local = (properties->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0,
    };
  }

  return out.first(count);
}
