#pragma once

#include <filesystem>

namespace vulkan_driver {

// Reads the launcher's requested backend and reports the backend actually in use.
// Until custom Vulkan dispatch is implemented, the active backend safely remains
// the Android system Vulkan driver.
bool Initialize(const std::filesystem::path& settings_file);

}  // namespace vulkan_driver
