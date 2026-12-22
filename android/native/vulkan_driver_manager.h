#pragma once

#include <filesystem>

namespace vulkan_driver {

// Selects and initializes the Vulkan loader before any Vulkan instance is created.
// AdrenoTools can provide an imported Adreno driver; Mali/PanVK remains a separate
// future backend and safely falls back to Android's system Vulkan driver.
bool Initialize(const std::filesystem::path& settings_file);

}  // namespace vulkan_driver
