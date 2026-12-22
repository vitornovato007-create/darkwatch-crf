// Vulkan driver selection bootstrap.
//
// This is intentionally a safe first stage: Android's Vulkan loader is linked
// directly by the current renderer. Calling AdrenoTools or dlopen'ing a Mali
// driver here would not redirect those already-linked vk* relocations. Keep the
// system loader active until the renderer has a complete per-device dispatch
// table and all Vulkan entry points use it.
#include "vulkan_driver_manager.h"

#include <android/log.h>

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

void Initialize(const std::filesystem::path& settings_file) {
    const std::string requested = RequestedDriver(settings_file);
    const std::string egl = Property("ro.hardware.egl");
    const std::string vulkan = Property("ro.hardware.vulkan");
    const std::string board = Property("ro.board.platform");

    if (requested == "original") {
        __android_log_print(ANDROID_LOG_INFO, "DARKWATCH-VK",
                "driver: requested=original active=android-system egl=%s vulkan=%s board=%s",
                egl.c_str(), vulkan.c_str(), board.c_str());
        return;
    }

    __android_log_print(ANDROID_LOG_WARN, "DARKWATCH-VK",
            "driver: requested=%s active=android-system; custom loading is not enabled yet "
            "(Vulkan entry points are still linked to the Android loader). egl=%s vulkan=%s board=%s",
            requested.c_str(), egl.c_str(), vulkan.c_str(), board.c_str());
}

}  // namespace vulkan_driver
