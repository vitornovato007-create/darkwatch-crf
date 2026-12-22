// Vulkan loader bootstrap and selected-driver diagnostics.
#include "vulkan_driver_manager.h"

#include <android/log.h>
#include <volk.h>

#include <string>

#include <sys/system_properties.h>
#include <toml++/toml.hpp>

namespace vulkan_driver {
namespace {

std::string Property(const char* name) {
    char value[PROP_VALUE_MAX] = {};
    if (__system_property_get(name, value) <= 0) return {};
    return value;
}

std::string RequestedDriver(const std::filesystem::path& settings_file) {
    try {
        const toml::table config = toml::parse_file(settings_file.string());
        const std::string value = config["vulkan_driver"].value_or(std::string("original"));
        if (value == "adreno" || value == "mali" || value == "original") return value;
    } catch (...) {
        // A missing or not-yet-created settings file means the default driver.
    }
    return "original";
}

}  // namespace

bool Initialize(const std::filesystem::path& settings_file) {
    const std::string requested = RequestedDriver(settings_file);
    const std::string egl = Property("ro.hardware.egl");
    const std::string vulkan = Property("ro.hardware.vulkan");
    const std::string board = Property("ro.board.platform");

    // The renderer and ImGui now use Volk's dynamically resolved entry points.
    // For this stage the active loader remains Android's system loader; the next
    // stage can supply AdrenoTools' vkGetInstanceProcAddr without changing callers.
    const VkResult result = volkInitialize();
    if (result != VK_SUCCESS) {
        __android_log_print(ANDROID_LOG_ERROR, "DARKWATCH-VK",
                "loader: volkInitialize failed (%d)", int(result));
        return false;
    }

    if (requested == "original") {
        __android_log_print(ANDROID_LOG_INFO, "DARKWATCH-VK",
                "driver: requested=original active=android-system via-volk egl=%s vulkan=%s board=%s",
                egl.c_str(), vulkan.c_str(), board.c_str());
        return true;
    }

    __android_log_print(ANDROID_LOG_WARN, "DARKWATCH-VK",
            "driver: requested=%s active=android-system via-volk; alternate driver loading is not enabled yet. "
            "egl=%s vulkan=%s board=%s",
            requested.c_str(), egl.c_str(), vulkan.c_str(), board.c_str());
    return true;
}

}  // namespace vulkan_driver
