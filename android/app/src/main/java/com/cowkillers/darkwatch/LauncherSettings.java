package com.cowkillers.darkwatch;

import android.content.Context;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;

// The game's settings file the native side reads (native/main.cpp:
// darkwatch.toml in the app's own folder, ExeDir). The launcher edits only
// top-level keys the native side already reads, one line at a time —
// render_percent, fps_cap, vsync, skip_intros — so a file the game wrote
// keeps everything else, and a file the launcher started keeps working once
// the game saves over it.
//
// One trap, in native/main.cpp Load(): when the file has no "defaults" key (or
// one below 2), PhoneFrameDefaults() runs AFTER the file's fps_cap/vsync are
// read and overwrites them with 0/false. So every edit the launcher makes
// also ensures "defaults = 2", the value the native side itself writes.
final class LauncherSettings {
    static final int RENDER_DEFAULT = 67;  // native/main.cpp kFirstRunRenderPercent
    static final int FPS_DEFAULT = 0;      // 0 = no cap
    static final boolean VSYNC_DEFAULT = false;
    static final boolean SKIP_INTROS_DEFAULT = false;

    private LauncherSettings() {}

    static File file(Context context) {
        File own = context.getExternalFilesDir(null);
        return own == null ? null : new File(own, "darkwatch.toml");
    }

    static int renderPercent(Context context) {
        return intValue(context, "render_percent", RENDER_DEFAULT);
    }

    static int fpsCap(Context context) {
        return intValue(context, "fps_cap", FPS_DEFAULT);
    }

    static boolean vsync(Context context) {
        return boolValue(context, "vsync", VSYNC_DEFAULT);
    }

    static boolean skipIntros(Context context) {
        return boolValue(context, "skip_intros", SKIP_INTROS_DEFAULT);
    }

    static String vulkanDriver(Context context) {
        String value = topLevel(context, "vulkan_driver");
        if (value != null && value.length() >= 2 && value.startsWith("\\\"") && value.endsWith("\\\""))
            value = value.substring(1, value.length() - 1);
        if ("adreno".equals(value) || "mali".equals(value)) return value;
        return "original";
    }

    static void setRenderPercent(Context context, int percent) {
        setValue(context, "render_percent", Integer.toString(percent));
    }

    static void setFpsCap(Context context, int fps) {
        setValue(context, "fps_cap", Integer.toString(fps));
    }

    static void setVsync(Context context, boolean on) {
        setValue(context, "vsync", Boolean.toString(on));
    }

    static void setSkipIntros(Context context, boolean skip) {
        setValue(context, "skip_intros", Boolean.toString(skip));
    }

    static void setVulkanDriver(Context context, String driver) {
        if (!"adreno".equals(driver) && !"mali".equals(driver)) driver = "original";
        setValue(context, "vulkan_driver", "\\\"" + driver + "\\\"");
    }

    // back to the native side's first-run values (darkwatch.toml rewritten with
    // just these keys; the game fills in the rest on its next save)
    static void restoreDefaults(Context context) {
        File f = file(context);
        if (f == null) return;
        try {
            f.getParentFile().mkdirs();
            String text = "render_percent = " + RENDER_DEFAULT + "\n"
                    + "fps_cap = " + FPS_DEFAULT + "\n"
                    + "vsync = " + VSYNC_DEFAULT + "\n"
                    + "skip_intros = " + SKIP_INTROS_DEFAULT + "\n"
                    + "vulkan_driver = \"original\"\n"
                    + "defaults = 2\n";
            Files.write(f.toPath(), text.getBytes(StandardCharsets.UTF_8));
        } catch (IOException e) {
            // the game keeps its current settings
        }
    }

    private static int intValue(Context context, String key, int def) {
        String v = topLevel(context, key);
        if (v == null) return def;
        try {
            return Integer.parseInt(v.trim());
        } catch (NumberFormatException e) {
            return def;
        }
    }

    private static boolean boolValue(Context context, String key, boolean def) {
        String v = topLevel(context, key);
        return v == null ? def : "true".equalsIgnoreCase(v.trim());
    }

    private static String topLevel(Context context, String key) {
        File f = file(context);
        if (f == null || !f.exists()) return null;
        try {
            for (String line : Files.readAllLines(f.toPath(), StandardCharsets.UTF_8)) {
                String t = line.trim();
                if (t.startsWith("[")) break;
                if (t.startsWith(key + " =") || t.startsWith(key + "=")) {
                    return t.substring(t.indexOf('=') + 1).trim();
                }
            }
        } catch (IOException e) {
            // no file yet: the default applies
        }
        return null;
    }

    // replace the key's line, or insert it above the first [table] header;
    // never appended at the end: the native side's file ends with a [keys]
    // table, and a key after it would belong to that table, not the top level
    private static void setValue(Context context, String key, String value) {
        File f = file(context);
        if (f == null) return;
        try {
            List<String> lines = f.exists()
                    ? Files.readAllLines(f.toPath(), StandardCharsets.UTF_8)
                    : new java.util.ArrayList<>();
            // one scan first: whether "defaults" is already there, and where the
            // first [table] header starts (top-level keys live above it)
            boolean defaults = false;
            int firstSection = lines.size();
            for (int i = 0; i < lines.size(); i++) {
                String t = lines.get(i).trim();
                if (t.startsWith("defaults =") || t.startsWith("defaults=")) defaults = true;
                if (t.startsWith("[")) {
                    firstSection = i;
                    break;
                }
            }
            for (int i = 0; i < firstSection; i++) {
                String t = lines.get(i).trim();
                if (t.startsWith(key + " =") || t.startsWith(key + "=")) {
                    lines.set(i, key + " = " + value);
                    if (!defaults) lines.add(firstSection, "defaults = 2");
                    f.getParentFile().mkdirs();
                    Files.write(f.toPath(), lines, StandardCharsets.UTF_8);
                    return;
                }
            }
            lines.add(firstSection, key + " = " + value);
            if (!defaults) lines.add(firstSection + 1, "defaults = 2");
            f.getParentFile().mkdirs();
            Files.write(f.toPath(), lines, StandardCharsets.UTF_8);
        } catch (IOException e) {
            // the game keeps its current settings
        }
    }
}
