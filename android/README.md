# Darkwatch for Android

An unofficial native Android port of the original Xbox version of *Darkwatch*,
statically recompiled with XboxXBE-Recomp and drawn with Vulkan. No emulator,
no game assets included.

**Status: working — v29 (version 3.7, 2026-11-19).** This tree builds a
working APK (video fixed in v16, audio fixed in v18, Donate button in the
launcher in v29) and has been tested on the Galaxy S23, Galaxy S20+ and Poco
X3 Pro. First public release:
[Darkwatch-nativelauncher 0.1](https://github.com/CowKillers/darkwatch-android/releases/tag/v0.1).
The generated game C++ does not live in this repo (see "What is missing"
below) — it is created locally from your own disc by the recompile step, and
CMake stops with `No recompiled code` until then, by design.

## What this is

- **Host base:** Black-Android HEAD `8e9c6fc` (v1.8.1, 2026-11-01) — see
  `../analysis/black-head-diff.md`. The host is generic and 100% reusable:
  `native/vulkan.cpp` (Vulkan 1.1+ with the Mali fallbacks M1–M5, M9),
  `native/vk_shader.cpp` (glslang HLSL→SPIR-V with the Mali `Specialize()` fix),
  `native/main.cpp` / `dynamic_resolution.cpp` / `audio.cpp` / `input.cpp` /
  `touch.cpp` / `gyro.cpp` / `ui.cpp`, `src/d3d/` (D3D8 XDK 5849 — Darkwatch is
  XDK 5849) and `src/sound/` (DirectSound reimplemented).
- **Game identity:** `config/game.toml` is the Darkwatch one
  (title `0x43430016`, entry `0x159E95`, XDK 5849, `partitions = 128`).
  Package is `com.cowkillers.darkwatch`, storage folder
  `/storage/emulated/0/Darkwatch`, settings file `darkwatch.toml`.
- **Removed:** the BLACK game hooks (`src/game/` — replaced by a placeholder,
  see `src/game/README-DARKWATCH-HOOKS.md`), `src/common/europe.patch` and all
  Europe-XBE conversion code (Darkwatch accepts only the pinned revision,
  `default.xbe` SHA-256 `72fc8033e01df4f22c703121cfd160969c642b18e841248224fc97a8f32050d7`),
  the BLACK encrypted XBE (`ci/default.xbe.enc`) and the release workflow
  (`.github/workflows/build.yml` — no XBE belongs in the repo).
- **SDK pin: DECIDED — `99078b1`.** Black pins XboxXBE-Recomp `99078b1`,
  Darkwatch pinned `40e9c35` — but `40e9c35` is an ancestor of `99078b1` (8 commits,
  API-identical except compatible additions in `shaders.h`), so the port uses
  `99078b1` for everything. `99078b1` is also the last safe commit: above it the
  SDK main switched to game-code-built-into-a-DLL-at-first-start, which breaks
  the Android build. See `../analysis/darkwatch-host-mapping.md` §2. The
  Darkwatch `xbexbe.patch` needs 9 hunks rebased onto `99078b1` (only
  `shaders.h`/`shaders.cpp` matter for Android).

## Interchangeable Vulkan drivers (in progress)

The launcher stores a Vulkan backend preference in the top-level
`vulkan_driver` key of `darkwatch.toml`.

- `original` — Android system Vulkan loader.
- `adreno` — imported Adreno/Turnip package, loaded through AdrenoTools.
- `mali` — imported Mali/PanVK package, loaded through the same AdrenoTools
  custom-driver linker namespace, without enabling its optional KGSL-specific
  memory-mapping hooks.

### Importing a driver

Use **Importar pacote de driver GPU (.zip)** in the launcher options. The ZIP
must contain exactly one `meta.json` and the ARM64 Android driver library
named by its `libraryName` field. The importer identifies the backend from
the library/vendor metadata: Qualcomm/Adreno or Mesa Freedreno packages are
classified as Adreno; PanVK/Panfrost/Mali libraries are classified as Mali.
The library may be in the same folder as `meta.json`, and companion shared
libraries are kept beside it.

The importer validates ZIP paths, limits the expanded size to 512 MB, checks
the Android minimum API when provided, and verifies that the main library is
an AArch64 ELF. Packages are extracted to app-private
`files/gpu_drivers/`; they are never loaded from shared storage or an SD card.

The selected package is opened before Volk and before the Vulkan instance is
created. Adreno packages are only attempted when Android properties identify
a Qualcomm/Adreno GPU. Mali packages are only attempted when the device
exposes a Mali GPU (including `/dev/mali0`). Both use AdrenoTools' custom
driver namespace loader with the app's `nativeLibraryDir` for its hook
libraries. The optional AdrenoTools KGSL memory-mapping feature is not enabled.

The Vulkan renderer and ImGui backend use Volk's dynamic dispatch table. The
selected driver must export `vkGetInstanceProcAddr`, support Vulkan 1.1 and
the Android surface extensions required by the renderer. If loading or these
checks fail, the app logs the reason and falls back to Android's system driver.
Close the app completely and reopen it after changing the selected driver:
a Vulkan loader cannot safely be replaced after an instance has been created.

PanVK builds for Android/kbase are a separate Mesa driver family from Turnip.
Use an Android ARM64 package (for example, one containing
`libvulkan_panfrost.so`), not a Wayland or glibc package. PanVK support still
needs real-device validation in this game; a successful library load does not
guarantee that presentation, gralloc or game rendering will work.

## Mali support (from the Xbox-ports survey)

`../analysis/xbox-ports-survey.md` §9 — the three reusable findings are in
`native/vulkan.cpp`, each marked with its origin:

1. **PES5-Android quirk G57 + unconditional CPU DXT decode** — toggles
   `kDwDecodeDxtOnCpuAlways` and `kDwMaliForceRenderPasses` (both OFF by
   default; this host keeps Black's behaviour). PES5
   (`native/vulkan.cpp:1567-1570`, `:1598-1601`) disables dynamic state on ARM
   Mali because "Mali-G57 draws with the dynamic topology and strides wrong",
   and decodes DXT on the CPU on every GPU. This host has no extended dynamic
   state, so the analogue of the G57 quirk is forcing the render-pass path
   (`dynamic_ = false`) on Mali (vendor `0x13B5`) instead of dynamic
   rendering; the host already supports both paths. Flip a toggle, rebuild,
   and the log says which path was taken.
2. **reSOT fallback "rejected pipeline → skip the draw"** (v0.3.4) — both
   pipeline-creation sites (`FullScreenPipeline`, `EnsurePipeline`) now log
   the failure and return a null pipe, and the draw site already returns on a
   null pipe, so a rejected pipeline is a skipped draw, never a crash.
3. **DW5 v1.0 error pattern "name the step + the GPU"** — the pipeline
   failure logs now include the GPU name, vendor ID and driver version
   (`vulkan: graphics pipeline creation failed on <GPU> (vendor …): draw skipped`).
   PickDevice already logged rejections this way; the pipeline paths did not.

The Black Mali fallbacks themselves are untouched: CPU DXT decode when the GPU
lacks BC (`M4`), fences instead of timeline semaphores on Vulkan 1.1 (`M1`),
render passes instead of dynamic rendering (`M2`), SUBOPTIMAL never recreates
the swapchain (`M5`), `Specialize()` in `vk_shader.cpp` (`M6`).

## What is missing (in order)

1. **The user's own Xbox Darkwatch disc** — ISO/XISO with the pinned revision
   (`default.xbe` SHA-256 above; full file list + hashes in the Darkwatch repo
   at `launcher/supported-disc.json`). Nothing else is accepted. No ISO is in
   this repo and none will be downloaded here.
2. **Recompiled game C++** — on a Windows PC with VS2022 + Android SDK
   (Platform 34, NDK `28.2.13676358`, CMake `3.31.6`, Java 17+):
   `build.bat` extracts `default.xbe` from the ISO (`tools/xdvdfs.py`),
   builds the recompiler (`tools/`), runs `xbe_symbols` if
   `config/game.toml` has no `[symbols]` (it already has them — Darkwatch's
   `game.toml` is complete), then `xbe_recomp` writes `generated/game/`
   (128 partitions — expect roughly twice the first-build time of BLACK's 64).
   `kImageSha1` is generated by CMake from `assets/default.xbe` at build time
   — it becomes the Darkwatch XBE's SHA-1 automatically; just check the log
   accepts the pinned revision.
3. **The Darkwatch hooks** (`src/game/`, `src/common/game_info.cpp`,
   `src/common/options.h`, `menu.cpp`, `translations.cpp`, `language.cpp`) —
   ported from the Darkwatch repo's `xbexbe/src/common/` following the
   per-file mapping in `../analysis/darkwatch-host-mapping.md` (portable /
   adapt / discard). Files still carrying BLACK's strings/options are marked
   `TODO-DARKWATCH` at the top. The `src/sound/mixer.cpp` comments still
   describe BLACK's mixing tables — verify against the Darkwatch audio hooks.
4. **Rebase of the 9 patch hunks** onto pin `99078b1` (decided, §2.3 of the
   mapping report) and update of `config/xbexbe-toolchain.json`.
5. **Launcher art + touch layout — DONE (15/11/2026, see `../analysis/launcher-touch.md`).**
   `LauncherActivity` is the app's entry point (the Black host had none — the
   PES5 model: a screen of its own before the game). Official cover as the
   background, the Darkwatch insignia as the APK icon (mipmap-* + adaptive
   icon art) and the launcher badge, moonlight palette taken from the cover
   itself. Buttons: Jogar / Importar jogo / Opções; the import keeps the
   `native/game_files.cpp` contract (`.iso` with the Xbox magic, `.part` then
   rename, into `/storage/emulated/0/Darkwatch` or the app's own assets).
   Options edit `darkwatch.toml` / `layout.toml` where the native side reads
   them (render scale, FPS cap, VSync, skip intros, touch preset/size/
   opacity); the first run writes a Darkwatch default `layout.toml` (fire
   bigger, Black-only buttons hidden). No JNI signature changed.

## How to build (once 1–4 are done)

```bat
build.bat
```

Runs on Windows: tools → XBE → recompiler → `generated/game/` → Gradle
`assembleRelease`. First build compiles the whole game for arm64 (30–90 min
for BLACK; longer here — 128 partitions). Output:
`app/build/outputs/apk/release/app-release.apk`. Install with
`adb install -r app-release.apk`, then copy the game files into
`/storage/emulated/0/Darkwatch` (or a `Darkwatch` folder at the top of an SD
card) — disc image (`.iso`) or the extracted files.

Requirements: Android 10+ (minSdk 29), arm64-v8a only, GPU with a Vulkan 1.1
driver (Adreno 6xx+, Mali-G7x+, Xclipse), 4 GB RAM. The S23 (Adreno 740,
Vulkan 1.3) uses timeline semaphores + dynamic rendering; the S20+ (Mali-G77,
Vulkan 1.1) falls back to fences + render passes + CPU DXT decode — the same
binary serves both.

## Files that still say BLACK (known, intentional)

- `src/common/menu.cpp`, `translations.cpp`, `options.h`, `language.cpp` —
  BLACK's menu/strings/options kept as structure, marked `TODO-DARKWATCH`.
- `src/sound/mixer.cpp` comments — BLACK's mixing tables, flagged at the top.
- `native/vulkan.cpp` quirk comments — they cite Black-Android as the origin
  of the behaviour they keep.
- `UpdateChecker.java` points at `CowKillers/darkwatch-android` — there are no
  releases there yet, so the check 404s cleanly (returns null, no dialog).

*Darkwatch* is a trademark of its respective owners. This project is not
affiliated with or endorsed by them. You must provide the files from your own
legally acquired copy of the game.
