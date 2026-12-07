#include "instance.hpp"

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

static VKAPI_ATTR vk::Bool32 VKAPI_CALL debug_callback(vk::DebugUtilsMessageSeverityFlagBitsEXT,
                                                       vk::DebugUtilsMessageTypeFlagsEXT,
                                                       const vk::DebugUtilsMessengerCallbackDataEXT* data, void*)
{
  std::fprintf(stderr, "vk: %s\n", data->pMessage);
  return VK_FALSE;
}

Instance::Instance(std::span<const char* const> instance_extensions)
{
  static vk::detail::DynamicLoader dl;
  VULKAN_HPP_DEFAULT_DISPATCHER.init(dl.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr"));

  std::vector<const char*> extensions;
  std::vector<const char*> layers;

  extensions.insert(extensions.end(), instance_extensions.begin(), instance_extensions.end());

  extensions.push_back(vk::EXTDebugUtilsExtensionName);

  vk::ApplicationInfo app_info{"app", 1, "engine", 1, vk::ApiVersion13};

  vk::DebugUtilsMessengerCreateInfoEXT debug_create_info{
      {},
      vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning | vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
      vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral | vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation |
          vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance,
      debug_callback};

  vk::InstanceCreateInfo create_info{{}, &app_info, {}, {}, &debug_create_info};

#ifndef NDEBUG
  layers.push_back("VK_LAYER_KHRONOS_validation");
  extensions.push_back(vk::EXTLayerSettingsExtensionName);

  static constexpr vk::Bool32 vk_true = vk::True;
  static constexpr std::array settings{
      vk::LayerSettingEXT{"VK_LAYER_KHRONOS_validation", "validate_sync", vk::LayerSettingTypeEXT::eBool32, 1,
                          &vk_true},
      /*vk::LayerSettingEXT{"VK_LAYER_KHRONOS_validation", "gpuav_enable", vk::LayerSettingTypeEXT::eBool32, 1,
      &vk_true}, vk::LayerSettingEXT{"VK_LAYER_KHRONOS_validation", "gpuav_buffer_address_oob",
      vk::LayerSettingTypeEXT::eBool32, 1, &vk_true},*/
  };

  const vk::LayerSettingsCreateInfoEXT validation_settings{settings, &debug_create_info};
  create_info.pNext = &validation_settings;
#endif

  create_info.setPEnabledLayerNames(layers);
  create_info.setPEnabledExtensionNames(extensions);

  instance_ = vk::createInstanceUnique(create_info);
  VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance_);

  messenger_ = instance_->createDebugUtilsMessengerEXTUnique(debug_create_info);
}
