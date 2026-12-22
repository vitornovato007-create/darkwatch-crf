// Selects the Vulkan loader before SDL creates the Android window or Vulkan creates an instance.
#include "vulkan_driver_manager.h"

#include <SDL3/SDL_system.h>
#include <adrenotools/driver.h>
#include <android/log.h>
#include <dlfcn.h>
#include <volk.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <sys/system_properties.h>
#include <toml++/toml.hpp>

namespace vulkan_driver {
namespace {

void Log(int priority, const char* message) {
    __android_log_write(priority, "DARKWATCH-VK", message);
}

std::string Property(const char* name) {
    char value[PROP_VALUE_MAX] = {};
    if (__system_property_get(name, value) <= 0) return {};
    return value;
}

std::string Lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return value;
}

bool IsAdrenoDevice() {
    const std::string egl = Lower(Property("ro.hardware.egl"));
    const std::string vulkan = Lower(Property("ro.hardware.vulkan"));
    const std::string manufacturer = Lower(Property("ro.soc.manufacturer"));
    const std::string hardware = Lower(Property("ro.hardware"));
    return egl.find("adreno") != std::string::npos ||
           vulkan.find("adreno") != std::string::npos ||
           manufacturer.find("qualcomm") != std::string::npos ||
           hardware.find("qcom") != std::string::npos ||
           hardware.find("qualcomm") != std::string::npos;
}

std::string RequestedDriver(const std::filesystem::path& settings_file) {
    try {
        const toml::table config = toml::parse_file(settings_file.string());
        const std::string value = config["vulkan_driver"].value_or(std::string("original"));
        if (value == "adreno" || value == "mali" || value == "original") return value;
    } catch (...) {
        // Missing settings file means the system driver.
    }
    return "original";
}

bool ReadSelectedPackage(std::filesystem::path& driver_dir, std::string& library_name) {
    const char* internal = SDL_GetAndroidInternalStoragePath();
    if (!internal || !*internal) return false;
    const std::filesystem::path root = std::filesystem::path(internal) / "gpu_drivers";
    std::ifstream selected(root / "selected");
    std::string folder, subdir;
    if (!std::getline(selected, folder) || !std::getline(selected, subdir) ||
        !std::getline(selected, library_name)) return false;
    if (folder.empty() || folder.find('/') != std::string::npos ||
        folder.find("..") != std::string::npos || library_name.empty() ||
        library_name.find('/') != std::string::npos || library_name.find("..") != std::string::npos)
        return false;

    const auto package_root = (root / folder).lexically_normal();
    const auto candidate = (package_root / subdir).lexically_normal();
    const auto relative = candidate.lexically_relative(package_root);
    if (relative.empty() || relative.native().starts_with("..")) return false;
    if (!std::filesystem::is_regular_file(candidate / library_name)) return false;
    driver_dir = candidate;
    return true;
}

std::filesystem::path NativeLibraryDirectory() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(&Initialize), &info) || !info.dli_fname) return {};
    return std::filesystem::path(info.dli_fname).parent_path();
}

bool SupportsRequiredInstanceApi() {
    if (!vkEnumerateInstanceVersion || !vkEnumerateInstanceExtensionProperties) return false;

    uint32_t api_version = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion(&api_version) != VK_SUCCESS ||
        api_version < VK_API_VERSION_1_1) return false;

    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS) return false;
    std::vector<VkExtensionProperties> extensions(count);
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data()) != VK_SUCCESS)
        return false;

    const auto has_extension = [&](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(), [&](const VkExtensionProperties& ext) {
            return std::strcmp(ext.extensionName, name) == 0;
        });
    };
    return has_extension(VK_KHR_SURFACE_EXTENSION_NAME) &&
           has_extension(VK_KHR_ANDROID_SURFACE_EXTENSION_NAME);
}

bool InitializeSystemLoader() {
    const VkResult result = volkInitialize();
    if (result != VK_SUCCESS) {
        __android_log_print(ANDROID_LOG_ERROR, "DARKWATCH-VK",
                            "volkInitialize(system) failed: %d", int(result));
        return false;
    }
    Log(ANDROID_LOG_INFO, "Vulkan loader: Android system driver active");
    return true;
}

bool InitializeAdrenoLoader() {
    if (!IsAdrenoDevice()) {
        Log(ANDROID_LOG_WARN,
            "AdrenoTools was requested, but device properties do not identify a Qualcomm Adreno GPU. Using system driver.");
        return InitializeSystemLoader();
    }

    std::filesystem::path driver_dir;
    std::string library_name;
    if (!ReadSelectedPackage(driver_dir, library_name)) {
        Log(ANDROID_LOG_WARN,
            "AdrenoTools was requested but no valid imported driver package is selected. Using system driver.");
        return InitializeSystemLoader();
    }

    const std::filesystem::path hook_dir = NativeLibraryDirectory();
    if (hook_dir.empty() ||
        !std::filesystem::is_regular_file(hook_dir / "libmain_hook.so") ||
        !std::filesystem::is_regular_file(hook_dir / "libhook_impl.so") ||
        !std::filesystem::is_regular_file(hook_dir / "libfile_redirect_hook.so") ||
        !std::filesystem::is_regular_file(hook_dir / "libgsl_alloc_hook.so")) {
        Log(ANDROID_LOG_ERROR,
            "AdrenoTools hook libraries are missing from nativeLibraryDir. Using system driver.");
        return InitializeSystemLoader();
    }

    const std::string driver_path = driver_dir.string() + "/";
    const std::string hook_path = hook_dir.string() + "/";
    void* library = adrenotools_open_libvulkan(
        RTLD_NOW | RTLD_LOCAL,
        ADRENOTOOLS_DRIVER_CUSTOM,
        nullptr,
        hook_path.c_str(),
        driver_path.c_str(),
        library_name.c_str(),
        nullptr,
        nullptr);
    if (!library) {
        __android_log_print(ANDROID_LOG_ERROR, "DARKWATCH-VK",
                            "adrenotools_open_libvulkan failed for %s", library_name.c_str());
        return InitializeSystemLoader();
    }

    auto get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(library, "vkGetInstanceProcAddr"));
    if (!get_proc) {
        Log(ANDROID_LOG_ERROR, "Loaded Adreno driver has no vkGetInstanceProcAddr export. Using system driver.");
        dlclose(library);
        return InitializeSystemLoader();
    }

    // Keep the handle alive for the whole process. Volk's function pointers now
    // resolve through this driver instead of Android's system libvulkan.
    volkInitializeCustom(get_proc);
    if (!vkCreateInstance || !SupportsRequiredInstanceApi()) {
        Log(ANDROID_LOG_ERROR,
            "The imported Adreno driver lacks Vulkan 1.1 or the required Android surface extensions. Using system driver.");
        dlclose(library);
        return InitializeSystemLoader();
    }
    __android_log_print(ANDROID_LOG_INFO, "DARKWATCH-VK",
                        "AdrenoTools custom driver active: %s", library_name.c_str());
    return true;
}

}  // namespace

bool Initialize(const std::filesystem::path& settings_file) {
    const std::string requested = RequestedDriver(settings_file);
    __android_log_print(ANDROID_LOG_INFO, "DARKWATCH-VK",
                        "Requested Vulkan backend: %s", requested.c_str());

    if (requested == "adreno") return InitializeAdrenoLoader();
    if (requested == "mali") {
        Log(ANDROID_LOG_WARN,
            "Mali/PanVK backend is not integrated yet. Keeping Android's system Vulkan driver.");
        return InitializeSystemLoader();
    }
    return InitializeSystemLoader();
}

}  // namespace vulkan_driver
