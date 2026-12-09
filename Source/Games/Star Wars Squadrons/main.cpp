// Star Wars Squadrons DLSS Mod - created by Harlock.
// Luma Framework module for STAR WARS: Squadrons (Frostbite 3, D3D11).
//
// Replaces the game's TAA resolve with DLSS (stage 1: DLAA at the game's render resolution).
//
// How the game's TAA works (from the dumped shaders):
// - The resolve is a compute shader with ~276 permutations. All of them share the same reflection names, so instead of a
//   hardcoded hash list they are detected at creation time by their resource names (see "IsTAAResolveBytecode").
// - Bindings: t0 depth (reverse-Z), t1 velocity (float2, NDC current->previous, camera + objects), t2 history velocity
//   magnitude, t3 scene color (linear HDR), t4 history; u0 velocity magnitude, u3 resolved color, u4 history output.
// - History UV = UV - velocity * (0.5, -0.5): in pixels the previous position is current + velocity * (-0.5 W, +0.5 H),
//   the same convention as Mass Effect Andromeda (DLSS MV scale = (-0.5 W, +0.5 H)).
// - cb0 ("ShaderConstants", 320 bytes): g_width/g_height at 0, g_invJitteredViewProjection at 128 and
//   g_invUnjitteredViewProjection at 192. The sub-pixel jitter is recovered from those two matrices every frame.
//
// The native resolve always runs first (it keeps the engine's history and velocity magnitude textures valid, so switching
// back to TAA is seamless), then DLSS overwrites its color output (u3).

#define GAME_STAR_WARS_SQUADRONS 1

// Frostbite input quirks (same as Mass Effect Andromeda / Mirror's Edge Catalyst):
// any message box permanently breaks the game's input, and focus-loss handling interferes too.
#define DISABLE_AUTO_DEBUGGER 1
#define DISABLE_FOCUS_LOSS_SUPPRESSION 1
#define AVOID_INPUT_LOSS 1

#define GEOMETRY_SHADER_SUPPORT 0
// The mod doesn't upgrade the swapchain, so it is left as the game creates it: forcing the flip model (and blocking
// exclusive fullscreen, see "prevent_fullscreen_state") makes the game quit at boot in fullscreen with HDR (fp16 swapchain)
#define DISABLE_SWAPCHAIN_FLIP_MODEL 1
// We re-issue the native resolve ourselves before DLSS: Core only provides "original_draw_dispatch_func" outside of
// development builds with this set.
#define ENABLE_POST_DRAW_DISPATCH_CALLBACK 1

#include "..\..\Core\core.hpp"
#include <d3d11_1.h> // ID3D11DeviceContext1 (bound-range CB queries)
#include <shared_mutex>
#include <unordered_set>
#include <unordered_map>
#include <array>
#include <cmath>

// The game's window Present is hooked: in VR it can be skipped, so the monitor doesn't pace the headset (see "InstallWindowPresentHook")
#if ENABLE_SAFETYHOOK
#define SWS_WINDOW_PRESENT_HOOK 1
#else
#define SWS_WINDOW_PRESENT_HOOK 0
#endif

namespace
{
   constexpr const char* kModDisplayName = "Star Wars Squadrons DLSS Mod";
   constexpr const char* kModAuthor = "Harlock";
   constexpr const char* kModWebsite = "https://github.com/HarlockBcn/swsquadrons-dlss-mod";

   // The game's final pass (scene + UI -> swapchain) in its "resample" SDR permutation, used when the render scale is below
   // 100%. Luma_SWS_FinalComposite.hlsl is a transcription of its 1:1 counterpart: other permutations (e.g. HDR output) keep
   // the native TAA until they are supported.
   constexpr uint32_t kFinalResampleSDRHash = 0x1BA6FF72;   // 8 bit swapchain: saturate + sRGB encode
   constexpr uint32_t kFinalResampleScRGBHash = 0x9D90C83C; // fp16 swapchain (e.g. a TV with Windows HDR/advanced color): linear x1.25
   constexpr uint32_t kFinal1to1SDRHash = 0x852A74B4;       // render scale exactly 100% (e.g. supersampling 1.5x with Quality)
   // Windowed mode: the final pass is a pixel shader draw into the swapchain (Luma_SWS_FinalComposite.hlsl's "main_ps")
   constexpr uint32_t kFinalResamplePSSDRHash = 0x500ABCFD;
   // Luma_SWS_FinalComposite.hlsl's "output_mode" for a final pass permutation, or -1 if it isn't replicated
   int GetFinalPassOutputMode(uint32_t hash)
   {
      if (hash == kFinalResampleSDRHash || hash == kFinal1to1SDRHash || hash == kFinalResamplePSSDRHash)
         return 0;
      if (hash == kFinalResampleScRGBHash)
         return 1;
      return -1;
   }

   // TAA resolve cb0 layout (see the file header)
   constexpr uint32_t kTaaCbSize = 320;
   constexpr uint32_t kTaaCbWidthOffset = 0;
   constexpr uint32_t kTaaCbInvJitteredVPOffset = 128;
   constexpr uint32_t kTaaCbInvUnjitteredVPOffset = 192;

   // ---- Persisted settings (ReShade.ini, section [Luma]; see docs/settings-contract.md) ----
   // Calibration of the engine -> DLSS conventions. The defaults come from the shader analysis; they are exposed so a
   // wrong sign can be fixed live without a rebuild.
   bool g_mv_flip_x = true;   // MV X scale = -0.5 * W
   bool g_mv_flip_y = true;   // MV Y scale = +0.5 * H
   bool g_jitter_flip_x = false; // jitter X = -j.x * 0.5 * W
   bool g_jitter_flip_y = true;  // jitter Y = +j.y * 0.5 * H
   bool g_mv_jittered = false;
   bool g_auto_exposure = true;
   // RCAS on the DLSS output: the game's TAA sharpens its own output, DLSS doesn't
   constexpr float kDefaultSharpness = 1.0f;
   constexpr float kMaxSharpness = 2.0f; // above 1 RCAS goes past its usual limit (its local min/max limiter still applies)
   float g_sharpness = kDefaultSharpness;
   // Texture mip LOD bias while DLSS runs, on top of log2(render / output). NVIDIA's guidance is -1 (so -1 at DLAA): DLSS
   // turns the extra texture detail into real detail instead of shimmering.
   constexpr float kDefaultLodBias = -1.0f;
   float g_lod_bias = kDefaultLodBias;
   bool g_debug_overlay = false;
   // Supersampling: DLSS outputs at display x this factor, the final pass downsamples to the display. The quality mode's
   // ratio comes from the game's own render scale (the configurator sets it to factor x ratio).
   constexpr float kMaxSuperSampling = 3.0f;
   float g_super_sampling = 1.0f;
   // DLSS off for one target only (the configurator's quality modes, 6 = Off): that target keeps the game's TAA. Both off
   // turns the upscaler off altogether (SRUserType 0), so these only matter when the other target uses DLSS.
   constexpr int kQualityModeOff = 6;
   bool g_flat_dlss_off = false;
   bool g_vr_dlss_off = false;
   float RoundSuperSampling(float value) { return std::round(std::clamp(value, 1.0f, kMaxSuperSampling) * 10.0f) / 10.0f; }
   // VR resolution factor (SWS_VRResolutionFactor, per axis): DLSS's VR target is the runtime's recommended eye size x this
   // factor (a runtime like Virtual Desktop through SteamVR can't raise its own). The configurator sets the game's VR render
   // scale to factor x the VR mode's ratio. Read at start: the side-by-side texture is sized once, when the game creates it.
   constexpr float kMaxVRResolutionFactor = 3.0f;
   constexpr uint32_t kMaxTextureSize = 16384; // D3D11's 2D texture limit: the side-by-side texture is 2 eyes wide
   float g_vr_resolution_factor = 1.0f;
   float RoundVRResolutionFactor(float value) { return std::round(std::clamp(value, 1.0f, kMaxVRResolutionFactor) * 10.0f) / 10.0f; }
   // Dev: isolates the upscaling stages (0 normal, 1 DLSS only without the post-TAA draws, 2 the game's scene upsampled)
   int g_upscale_debug_mode = 0;

   // ---- TAA resolve detection ----
   std::shared_mutex g_taa_hashes_mutex;
   std::unordered_set<uint32_t> g_taa_hashes;

   bool ContainsBytes(const uint8_t* data, size_t size, const char* needle)
   {
      const size_t n = strlen(needle);
      if (n == 0 || size < n)
         return false;
      const uint8_t first = uint8_t(needle[0]);
      for (size_t i = 0; i + n <= size; ++i)
      {
         if (data[i] == first && memcmp(data + i, needle, n) == 0)
            return true;
      }
      return false;
   }

   // The resolve's reflection (RDEF chunk) keeps its resource names
   bool IsTAAResolveBytecode(const uint8_t* code, size_t size)
   {
      return ContainsBytes(code, size, "g_historyInputTexture0") && ContainsBytes(code, size, "g_velocityTexture") &&
             ContainsBytes(code, size, "g_outputTexture0") && ContainsBytes(code, size, "g_invJitteredViewProjection");
   }

   bool IsTAAResolveHash(uint32_t hash)
   {
      const std::shared_lock lock(g_taa_hashes_mutex);
      return g_taa_hashes.contains(hash);
   }

   // ---- Frame logger (dev tool): every draw/dispatch of one frame with its shaders and bound resources ----
   // 0 idle, 1 armed (starts at the next present), 2 logging this frame
   std::atomic<int> g_frame_log_state = 0;
   std::mutex g_frame_log_mutex;
   std::string g_frame_log;
   uint32_t g_frame_log_count = 0;
   std::string g_frame_log_last_path;
   bool g_frame_log_vr = false; // this capture spans one VR frame (right eye submit to right eye submit)
   constexpr size_t kMaxFrameLogSize = 32u << 20;

   // Appends a line to the capture in progress (the caller checks the state)
   void FrameLogLine(const std::string& line)
   {
      const std::lock_guard lock(g_frame_log_mutex);
      if (g_frame_log.size() < kMaxFrameLogSize)
         g_frame_log += std::to_string(g_frame_log_count++) + " " + line + "\n";
   }

   std::filesystem::path GameFolderFile(const wchar_t* name)
   {
      wchar_t exe_path[MAX_PATH] = {};
      GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
      return std::filesystem::path(exe_path).parent_path() / name;
   }

   // ---- VR diagnostics file (SWS_VRDiag.txt in the game folder, rewritten every session once VR shows up) ----
   // The previous session's file is kept as SWS_VRDiag_prev.txt, so two sessions can be compared.
   bool g_vr_diag_started = false;
   void VRDiagWrite(const std::string& line)
   {
#if !DEVELOPMENT // a development tool: user builds don't write files into the game folder
      return;
#endif
      const std::filesystem::path path = GameFolderFile(L"SWS_VRDiag.txt");
      if (!g_vr_diag_started)
         MoveFileExW(path.c_str(), GameFolderFile(L"SWS_VRDiag_prev.txt").c_str(), MOVEFILE_REPLACE_EXISTING);
      if (FILE* file = _wfopen(path.c_str(), g_vr_diag_started ? L"ab" : L"wb"))
      {
         g_vr_diag_started = true;
         SYSTEMTIME t;
         GetLocalTime(&t);
         fprintf(file, "%02u:%02u:%02u.%03u %s\r\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, line.c_str());
         fclose(file);
      }
   }

#if SWS_WINDOW_PRESENT_HOOK
   // ---- The game's window Present, hooked below ReShade ----
   // In VR the window is only a mirror, but its Present paces the game to the monitor: the game presents it with sync
   // interval 0, yet DWM throttles the windowed (blt model) swapchain to the monitor's refresh rate (see docs/vr.md).
   // "Skip mirror" doesn't present it while in VR (it keeps its last image), so OpenVR alone paces the game. The hook (on
   // DXGI's own Present/Present1, which ReShade's swapchain calls with the game's arguments) also records how the game
   // presents the window (diagnostics). Ctrl+Shift+M toggles the setting.
   constexpr const char* kSkipMirrorHotkeyName = "Ctrl+Shift+M";
   std::atomic<bool> g_vr_skip_mirror = false; // SWS_VRSkipMirror (default off): only applied while in VR
   std::atomic<bool> g_window_present_vr = false;                          // set by the window's present event, right before the real Present
   std::atomic<void*> g_window_swapchain = nullptr;                         // the game's window swapchain (DXGI's, below ReShade)
   std::mutex g_window_present_hook_mutex;
   safetyhook::InlineHook g_present_hook;
   safetyhook::InlineHook g_present1_hook;
   bool g_window_present_hook_tried = false;
   bool g_window_present_hook_ok = false;
   bool g_window_present1_hook_ok = false;

   struct WindowPresentStats
   {
      uint32_t calls = 0, present1_calls = 0;
      uint32_t sync_counts[5] = {}; // the sync interval the game asked for (0-4)
      uint32_t flags_seen = 0;      // all the flags seen, OR'ed
      uint32_t ok = 0, occluded = 0, failed = 0;
      HRESULT last_failure = S_OK;
      uint32_t skipped = 0; // by "skip mirror"
      double real_ms_sum = 0.0, real_ms_max = 0.0; // time inside DXGI's Present
      uint32_t real_count = 0;
   };
   std::mutex g_window_present_stats_mutex; // everything below
   WindowPresentStats g_window_present_stats[2]; // [0] flat, [1] VR; reset by each VR diagnostics window
   uint32_t g_other_swapchain_presents = 0;      // DXGI presents of other swapchains (expected 0)
   UINT g_window_present_last_sync = 0, g_window_present_last_flags = 0;
   HRESULT g_window_present_last_hr = S_OK;
   double g_window_present_last_ms = 0.0;
   bool g_window_present_last_present1 = false;

   HRESULT WindowPresentCommon(void* swapchain, UINT sync_interval, UINT flags, const DXGI_PRESENT_PARAMETERS* params, bool present1)
   {
      const auto call = [&](UINT sync) {
         return present1 ? g_present1_hook.stdcall<HRESULT>(static_cast<IDXGISwapChain1*>(swapchain), sync, flags, params)
                         : g_present_hook.stdcall<HRESULT>(static_cast<IDXGISwapChain*>(swapchain), sync, flags);
      };
      if (swapchain != g_window_swapchain.load())
      {
         {
            const std::lock_guard lock(g_window_present_stats_mutex);
            g_other_swapchain_presents++;
         }
         return call(sync_interval);
      }
      const bool vr = g_window_present_vr.load();
      const bool test_only = (flags & DXGI_PRESENT_TEST) != 0;
      const bool skipped = vr && g_vr_skip_mirror.load() && !test_only;
      HRESULT hr = S_OK;
      double ms = -1.0;
      if (!skipped)
      {
         LARGE_INTEGER start, end, frequency;
         QueryPerformanceCounter(&start);
         hr = call(sync_interval);
         QueryPerformanceCounter(&end);
         QueryPerformanceFrequency(&frequency);
         ms = double(end.QuadPart - start.QuadPart) * 1000.0 / double(frequency.QuadPart);
      }
      const std::lock_guard lock(g_window_present_stats_mutex);
      WindowPresentStats& s = g_window_present_stats[vr ? 1 : 0];
      s.calls++;
      s.present1_calls += present1 ? 1 : 0;
      s.sync_counts[(std::min)(sync_interval, 4u)]++;
      s.flags_seen |= flags;
      if (hr == DXGI_STATUS_OCCLUDED)
         s.occluded++;
      else if (FAILED(hr))
      {
         s.failed++;
         s.last_failure = hr;
      }
      else
         s.ok++;
      s.skipped += skipped ? 1 : 0;
      if (ms >= 0.0)
      {
         s.real_ms_sum += ms;
         s.real_ms_max = (std::max)(s.real_ms_max, ms);
         s.real_count++;
         g_window_present_last_ms = ms;
      }
      g_window_present_last_sync = sync_interval;
      g_window_present_last_flags = flags;
      g_window_present_last_hr = hr;
      g_window_present_last_present1 = present1;
      return hr;
   }

   HRESULT STDMETHODCALLTYPE HookedWindowPresent(IDXGISwapChain* swapchain, UINT sync_interval, UINT flags)
   {
      return WindowPresentCommon(swapchain, sync_interval, flags, nullptr, false);
   }

   HRESULT STDMETHODCALLTYPE HookedWindowPresent1(IDXGISwapChain1* swapchain, UINT sync_interval, UINT flags, const DXGI_PRESENT_PARAMETERS* params)
   {
      return WindowPresentCommon(swapchain, sync_interval, flags, params, true);
   }

   // On the window swapchain's creation (the game's thread, before its first Present). The methods are shared by all the
   // DXGI swapchains of their class: the hook only acts on this one.
   void InstallWindowPresentHook(IDXGISwapChain* swapchain)
   {
      const std::lock_guard lock(g_window_present_hook_mutex);
      g_window_swapchain = swapchain;
      if (g_window_present_hook_tried)
         return;
      g_window_present_hook_tried = true;
      constexpr size_t present_index = 8;   // IUnknown (3) + IDXGIObject (4) + IDXGIDeviceSubObject (1)
      constexpr size_t present1_index = 22; // + IDXGISwapChain (10) + IDXGISwapChain1's GetDesc1, GetFullscreenDesc, GetHwnd, GetCoreWindow
      if (auto hook = safetyhook::InlineHook::create(Hooks::GetVirtualFunction(swapchain, present_index), reinterpret_cast<void*>(&HookedWindowPresent), safetyhook::InlineHook::StartDisabled))
      {
         g_present_hook = std::move(*hook);
         g_window_present_hook_ok = Hooks::SetEnabled(g_present_hook, true);
      }
      IDXGISwapChain1* swapchain1 = nullptr;
      if (SUCCEEDED(swapchain->QueryInterface(IID_PPV_ARGS(&swapchain1))))
      {
         if (auto hook = safetyhook::InlineHook::create(Hooks::GetVirtualFunction(swapchain1, present1_index), reinterpret_cast<void*>(&HookedWindowPresent1), safetyhook::InlineHook::StartDisabled))
         {
            g_present1_hook = std::move(*hook);
            g_window_present1_hook_ok = Hooks::SetEnabled(g_present1_hook, true);
         }
         swapchain1->Release();
      }
   }

   std::string DescribeWindowPresentStats(const WindowPresentStats& s, double seconds)
   {
      char text[384];
      snprintf(text, sizeof(text), "%.1f/s (Present1 %u), sync interval asked 0:%u 1:%u 2:%u 3:%u 4+:%u, flags 0x%X, inside DXGI %.2f ms avg (%.2f max), ok %u, occluded %u, failed %u (0x%08X), skipped %u",
         seconds > 0.0 ? s.calls / seconds : 0.0, s.present1_calls, s.sync_counts[0], s.sync_counts[1], s.sync_counts[2], s.sync_counts[3], s.sync_counts[4], s.flags_seen,
         s.real_count ? s.real_ms_sum / s.real_count : 0.0, s.real_ms_max, s.ok, s.occluded, s.failed, unsigned(s.last_failure), s.skipped);
      return text;
   }
#endif

   std::string DescribeResource(ID3D11Resource* resource)
   {
      if (!resource)
         return "?";
      D3D11_RESOURCE_DIMENSION dimension = D3D11_RESOURCE_DIMENSION_UNKNOWN;
      resource->GetType(&dimension);
      char text[96];
      if (dimension == D3D11_RESOURCE_DIMENSION_TEXTURE2D)
      {
         ComPtr<ID3D11Texture2D> texture;
         resource->QueryInterface(texture.put());
         D3D11_TEXTURE2D_DESC desc;
         texture->GetDesc(&desc);
         if (desc.ArraySize > 1)
            snprintf(text, sizeof(text), "%ux%u/f%u/arr%u", desc.Width, desc.Height, unsigned(desc.Format), desc.ArraySize);
         else
            snprintf(text, sizeof(text), "%ux%u/f%u", desc.Width, desc.Height, unsigned(desc.Format));
      }
      else if (dimension == D3D11_RESOURCE_DIMENSION_TEXTURE3D)
      {
         ComPtr<ID3D11Texture3D> texture;
         resource->QueryInterface(texture.put());
         D3D11_TEXTURE3D_DESC desc;
         texture->GetDesc(&desc);
         snprintf(text, sizeof(text), "%ux%ux%u/f%u", desc.Width, desc.Height, desc.Depth, unsigned(desc.Format));
      }
      else if (dimension == D3D11_RESOURCE_DIMENSION_BUFFER)
      {
         ComPtr<ID3D11Buffer> buffer;
         resource->QueryInterface(buffer.put());
         D3D11_BUFFER_DESC desc;
         buffer->GetDesc(&desc);
         snprintf(text, sizeof(text), "buf%u", desc.ByteWidth);
      }
      else
      {
         snprintf(text, sizeof(text), "dim%d", int(dimension));
      }
      // The resource's identity: tells apart same-sized textures (e.g. one per eye) across the log
      char id[24];
      snprintf(id, sizeof(id), "@%04X", unsigned((reinterpret_cast<uintptr_t>(resource) >> 4) & 0xFFFF));
      return std::string(text) + id;
   }

   std::string DescribeView(ID3D11View* view)
   {
      if (!view)
         return {};
      ComPtr<ID3D11Resource> resource;
      view->GetResource(resource.put());
      std::string text = DescribeResource(resource.get());
      // Array views (e.g. stereo rendering into a 2 slice texture): which slices
      int first = -1, count = 0;
      if (ComPtr<ID3D11ShaderResourceView> srv; SUCCEEDED(view->QueryInterface(srv.put())))
      {
         D3D11_SHADER_RESOURCE_VIEW_DESC d;
         srv->GetDesc(&d);
         if (d.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2DARRAY)
            first = int(d.Texture2DArray.FirstArraySlice), count = int(d.Texture2DArray.ArraySize);
      }
      else if (ComPtr<ID3D11UnorderedAccessView> uav; SUCCEEDED(view->QueryInterface(uav.put())))
      {
         D3D11_UNORDERED_ACCESS_VIEW_DESC d;
         uav->GetDesc(&d);
         if (d.ViewDimension == D3D11_UAV_DIMENSION_TEXTURE2DARRAY)
            first = int(d.Texture2DArray.FirstArraySlice), count = int(d.Texture2DArray.ArraySize);
      }
      else if (ComPtr<ID3D11RenderTargetView> rtv; SUCCEEDED(view->QueryInterface(rtv.put())))
      {
         D3D11_RENDER_TARGET_VIEW_DESC d;
         rtv->GetDesc(&d);
         if (d.ViewDimension == D3D11_RTV_DIMENSION_TEXTURE2DARRAY)
            first = int(d.Texture2DArray.FirstArraySlice), count = int(d.Texture2DArray.ArraySize);
      }
      else if (ComPtr<ID3D11DepthStencilView> dsv; SUCCEEDED(view->QueryInterface(dsv.put())))
      {
         D3D11_DEPTH_STENCIL_VIEW_DESC d;
         dsv->GetDesc(&d);
         if (d.ViewDimension == D3D11_DSV_DIMENSION_TEXTURE2DARRAY)
            first = int(d.Texture2DArray.FirstArraySlice), count = int(d.Texture2DArray.ArraySize);
      }
      if (first >= 0)
         text += "[s" + std::to_string(first) + "+" + std::to_string(count) + "]";
      return text;
   }

   template <typename View>
   void AppendViews(std::string& line, const char* label, View* const* views, UINT count)
   {
      bool any = false;
      for (UINT i = 0; i < count; ++i)
      {
         if (!views[i])
            continue;
         if (!any)
         {
            line += " | ";
            line += label;
            any = true;
         }
         line += " " + std::to_string(i) + "=" + DescribeView(views[i]);
      }
   }

   // ---- 4x4 matrix helpers (double precision: the jitter is a tiny delta between two large matrices) ----
   using Mat4 = std::array<double, 16>; // m[r * 4 + c], column vectors (v' = M * v)

   Mat4 LoadMatrix(const float* f, bool registers_are_rows)
   {
      Mat4 m;
      for (int r = 0; r < 4; ++r)
         for (int c = 0; c < 4; ++c)
            m[r * 4 + c] = registers_are_rows ? f[r * 4 + c] : f[c * 4 + r];
      return m;
   }

   bool Invert(const Mat4& in, Mat4& out)
   {
      double a[4][8];
      for (int r = 0; r < 4; ++r)
      {
         for (int c = 0; c < 4; ++c)
         {
            a[r][c] = in[r * 4 + c];
            a[r][c + 4] = (r == c) ? 1.0 : 0.0;
         }
      }
      for (int col = 0; col < 4; ++col)
      {
         int pivot = col;
         for (int r = col + 1; r < 4; ++r)
            if (std::fabs(a[r][col]) > std::fabs(a[pivot][col]))
               pivot = r;
         if (std::fabs(a[pivot][col]) < 1e-30)
            return false;
         if (pivot != col)
            for (int c = 0; c < 8; ++c)
               std::swap(a[pivot][c], a[col][c]);
         const double inv = 1.0 / a[col][col];
         for (int c = 0; c < 8; ++c)
            a[col][c] *= inv;
         for (int r = 0; r < 4; ++r)
         {
            if (r == col)
               continue;
            const double f = a[r][col];
            if (f != 0.0)
               for (int c = 0; c < 8; ++c)
                  a[r][c] -= f * a[col][c];
         }
      }
      for (int r = 0; r < 4; ++r)
         for (int c = 0; c < 4; ++c)
            out[r * 4 + c] = a[r][c + 4];
      return true;
   }

   void Transform(const Mat4& m, const double v[4], double o[4])
   {
      for (int r = 0; r < 4; ++r)
         o[r] = m[r * 4 + 0] * v[0] + m[r * 4 + 1] * v[1] + m[r * 4 + 2] * v[2] + m[r * 4 + 3] * v[3];
   }

   Mat4 Multiply(const Mat4& a, const Mat4& b)
   {
      Mat4 o;
      for (int r = 0; r < 4; ++r)
         for (int c = 0; c < 4; ++c)
            o[r * 4 + c] = a[r * 4 + 0] * b[0 * 4 + c] + a[r * 4 + 1] * b[1 * 4 + c] + a[r * 4 + 2] * b[2 * 4 + c] + a[r * 4 + 3] * b[3 * 4 + c];
      return o;
   }

   // The jitter is a clip space translation applied after the projection: VP_jittered = J * VP_unjittered, with
   // J = identity except J[0][3] = jitter_x and J[1][3] = jitter_y (x' = x + jx * w). So J = VP_jittered * inv(VP_unjittered)
   // = inverse(g_invJitteredViewProjection) * g_invUnjitteredViewProjection.
   // With the wrong register layout (the matrices read transposed) the same product comes out transposed: the offsets land
   // in row 3 instead. "structure_error" measures how far J is from that expected shape, which picks the right layout
   // deterministically every frame.
   bool ComputeJitterNDC(const float* inv_jittered, const float* inv_unjittered, bool registers_are_rows, float& jx, float& jy, double& structure_error)
   {
      structure_error = 1e30;
      const Mat4 inv_j = LoadMatrix(inv_jittered, registers_are_rows);
      const Mat4 inv_u = LoadMatrix(inv_unjittered, registers_are_rows);
      Mat4 vp_j;
      if (!Invert(inv_j, vp_j))
         return false;
      Mat4 jm = Multiply(vp_j, inv_u);
      const double w = jm[3 * 4 + 3];
      if (!std::isfinite(w) || std::fabs(w) < 1e-12)
         return false;
      for (double& v : jm)
         v /= w;
      double error = 0.0;
      for (int r = 0; r < 4; ++r)
      {
         for (int c = 0; c < 4; ++c)
         {
            if ((r == 0 || r == 1) && c == 3)
               continue; // the jitter itself
            const double expected = (r == c) ? 1.0 : 0.0;
            const double v = jm[r * 4 + c];
            if (!std::isfinite(v))
               return false;
            error += std::fabs(v - expected);
         }
      }
      structure_error = error;
      jx = float(jm[0 * 4 + 3]);
      jy = float(jm[1 * 4 + 3]);
      return std::isfinite(jm[0 * 4 + 3]) && std::isfinite(jm[1 * 4 + 3]);
   }

   // Both layouts are evaluated; the one whose J has the expected shape wins. Fails if neither matches well, or the jitter
   // isn't sub-pixel.
   bool ComputeJitterNDCAutoLayout(const float* inv_jittered, const float* inv_unjittered, uint32_t width, uint32_t height, float& jx, float& jy, int& layout, double (&errors)[2])
   {
      float x[2] = {}, y[2] = {};
      bool ok[2];
      for (int l = 0; l < 2; ++l)
         ok[l] = ComputeJitterNDC(inv_jittered, inv_unjittered, l == 1, x[l], y[l], errors[l]);
      int best = (ok[1] && (!ok[0] || errors[1] < errors[0])) ? 1 : 0;
      if (!ok[best])
         return false;
      // Float matrices of a large world: allow some numerical noise, but a wrong layout is off by whole units. If the
      // noise is larger than expected, a layout that is still far better than the other one is accepted too.
      constexpr double kMaxStructureError = 1e-2;
      const double other_error = ok[1 - best] ? errors[1 - best] : 1e30;
      if (errors[best] > kMaxStructureError && errors[best] * 100.0 > other_error)
         return false;
      // Sub-pixel: |offset| <= 1 pixel (with some margin for rounding)
      if (std::fabs(x[best]) * 0.5 * width > 1.01 || std::fabs(y[best]) * 0.5 * height > 1.01)
         return false;
      jx = x[best];
      jy = y[best];
      layout = best;
      return true;
   }

   // The VR runtime's recommended eye size: what the game renders at 100% VR resolution scale (its "GstRender.ResolutionScaleVR"
   // multiplies it), so DLSS's target in VR. Through the game's own openvr_api.dll; "GetRecommendedRenderTargetSize" is the
   // first method of every IVRSystem version. Only valid once the game initialized OpenVR.
   bool QueryVRRecommendedSize(uint32_t& width, uint32_t& height)
   {
      width = height = 0;
      const HMODULE openvr = GetModuleHandleW(L"openvr_api.dll");
      if (!openvr)
         return false;
      using GetGenericInterfaceFn = void*(__cdecl*)(const char*, int*);
      const auto get_generic_interface = reinterpret_cast<GetGenericInterfaceFn>(GetProcAddress(openvr, "VR_GetGenericInterface"));
      if (!get_generic_interface)
         return false;
      int error = 0;
      void* system = get_generic_interface("IVRSystem_022", &error); // the version the game asks for
      if (!system || error != 0)
         return false;
      using GetRecommendedRenderTargetSizeFn = void (*)(void*, uint32_t*, uint32_t*);
      const auto get_size = reinterpret_cast<GetRecommendedRenderTargetSizeFn>((*reinterpret_cast<void***>(system))[0]);
      get_size(system, &width, &height);
      return width >= 64 && height >= 64 && width <= 16384 && height <= 16384;
   }

   // ---- OpenVR submit: our own side-by-side texture in place of the game's ----
   // With DLSS upscaling the eyes are composed at the target size into a texture of ours (see "TryVRComposition"); the
   // game's own side-by-side texture keeps its size (enlarging it at creation also caught the presentations' G-buffer, whose
   // depth buffer then no longer matched: the ships weren't drawn). "IVRCompositor::Submit" is hooked in the compositor's
   // vtable (index 5 in every IVRCompositor version) and gets ours, with the game's (relative) bounds, when both eyes of
   // this frame were composed into it.
   struct VRTextureMin // vr::Texture_t
   {
      void* handle;
      int32_t type;        // vr::ETextureType (0: DirectX)
      int32_t color_space; // vr::EColorSpace
   };
   using VRSubmitFn = int32_t (*)(void* self, int32_t eye, const VRTextureMin* texture, const void* bounds, int32_t flags);
   constexpr int kVRSubmitVTableIndex = 5;
   constexpr int32_t kVRSubmitTextureWithPose = 0x08, kVRSubmitTextureWithDepth = 0x10;
   std::atomic<VRSubmitFn> g_vr_submit_original = nullptr;
   std::mutex g_vr_submit_mutex;
   std::unordered_map<void*, ComPtr<ID3D11Texture2D>> g_vr_submit_replacements; // this frame: game texture -> ours
   std::atomic<uint32_t> g_vr_submits_seen = 0;     // through our hook (since start)
   std::atomic<uint32_t> g_vr_submits_replaced = 0; // ... with our texture

   int32_t VRSubmitHook(void* self, int32_t eye, const VRTextureMin* texture, const void* bounds, int32_t flags)
   {
      const VRSubmitFn original = g_vr_submit_original.load();
      g_vr_submits_seen++;
      ComPtr<ID3D11Texture2D> replacement;
      if (texture && texture->type == 0 && texture->handle)
      {
         const std::lock_guard lock(g_vr_submit_mutex);
         const auto it = g_vr_submit_replacements.find(texture->handle);
         if (it != g_vr_submit_replacements.end())
            replacement = it->second;
      }
      if (!replacement)
         return original(self, eye, texture, bounds, flags);
      g_vr_submits_replaced++;
      if ((flags & (kVRSubmitTextureWithPose | kVRSubmitTextureWithDepth)) == 0)
      {
         VRTextureMin copy = *texture;
         copy.handle = replacement.get();
         return original(self, eye, &copy, bounds, flags);
      }
      // Larger structures (pose/depth after the texture): swapped in place for the call
      auto* writable = const_cast<VRTextureMin*>(texture);
      void* const game_handle = writable->handle;
      writable->handle = replacement.get();
      const int32_t result = original(self, eye, texture, bounds, flags);
      writable->handle = game_handle;
      return result;
   }

   // Through the game's openvr_api.dll, once OpenVR is up (again after the game restarts it: the runtime's vtable may change)
   // 0: failed, 1: already in place, 2: installed now
   int InstallVRSubmitHook()
   {
      const HMODULE openvr = GetModuleHandleW(L"openvr_api.dll");
      if (!openvr)
         return 0;
      using GetGenericInterfaceFn = void*(__cdecl*)(const char*, int*);
      const auto get_generic_interface = reinterpret_cast<GetGenericInterfaceFn>(GetProcAddress(openvr, "VR_GetGenericInterface"));
      if (!get_generic_interface)
         return 0;
      int error = 0;
      void* compositor = get_generic_interface("IVRCompositor_026", &error); // the version the game asks for
      if (!compositor || error != 0)
         return 0;
      void** vtable = *reinterpret_cast<void***>(compositor);
      void* const hook = reinterpret_cast<void*>(&VRSubmitHook);
      if (vtable[kVRSubmitVTableIndex] == hook)
         return 1;
      DWORD old_protect = 0;
      if (!VirtualProtect(&vtable[kVRSubmitVTableIndex], sizeof(void*), PAGE_READWRITE, &old_protect))
         return 0;
      g_vr_submit_original = reinterpret_cast<VRSubmitFn>(vtable[kVRSubmitVTableIndex]);
      vtable[kVRSubmitVTableIndex] = hook;
      VirtualProtect(&vtable[kVRSubmitVTableIndex], sizeof(void*), old_protect, &old_protect);
      return 2;
   }
   bool VRSubmitHookInstalled()
   {
      return g_vr_submit_original.load() != nullptr;
   }
   void ClearVRSubmitReplacements()
   {
      const std::lock_guard lock(g_vr_submit_mutex);
      g_vr_submit_replacements.clear();
   }

   // The camera position in world space: the projection maps it to (0, 0, z, 0) (its 4th column is (0, 0, z, 0), also
   // for the asymmetric per-eye frustums of VR), so it is inverse(VP) * (0, 0, 1, 0), dehomogenized.
   bool CameraPosition(const float* inv_view_projection, bool registers_are_rows, float (&out)[3])
   {
      const Mat4 m = LoadMatrix(inv_view_projection, registers_are_rows);
      const double v[4] = {0.0, 0.0, 1.0, 0.0};
      double o[4];
      Transform(m, v, o);
      if (!std::isfinite(o[3]) || std::fabs(o[3]) < 1e-20)
         return false;
      for (int i = 0; i < 3; ++i)
         out[i] = float(o[i] / o[3]);
      return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
   }
} // namespace

struct StarWarsSquadronsGameDeviceData final : public GameDeviceData
{
   // ---- CPU copies of the dynamic constant buffers (no GPU readback) ----
   // Large NO_OVERWRITE rings: the mapped pointer stays valid, read by bound offset (as in Mass Effect Andromeda).
   struct RingRec
   {
      uint64_t handle = 0;
      const uint8_t* data = nullptr; // nullptr = banned (seen DISCARD-mapped)
      uint64_t size = 0;
   };
   static constexpr int kMaxRings = 16;
   std::shared_mutex cb_mutex;
   RingRec rings[kMaxRings] = {};
   int ring_count = 0;
   // Small DISCARD-mapped CBs: copied at unmap, keyed by handle
   std::unordered_map<uint64_t, std::vector<uint8_t>> small_cb_shadows;
   // Other small DISCARD-mapped CBs whose contents we need (e.g. VR's UI constants), shadowed once asked for
   std::unordered_set<uint64_t> wanted_cb_handles;

   ID3D11DeviceContext1* immediate_context1 = nullptr; // non-owning

   // ---- SR ----
   bool sr_active = false;
   ComPtr<ID3D11ShaderResourceView> sr_output_srv;
   ComPtr<ID3D11Buffer> copy_cb; // Luma_SWS_CopyColor's constants (sharpness)
   float copy_cb_sharpness = -1.f;

   // ---- Upscaling (render scale < 100%) ----
   // This frame: DLSS produced an output resolution image, the tonemap and the final pass still have to pick it up
   bool upscaling_frame = false;
   // This frame: DLAA ran in place at a render size above the display (supersampling): the final pass downsamples the
   // game's own tonemap target
   bool downsample_frame = false;
   bool tonemap_upscaled = false;
   bool final_upscaled = false;
   bool upscaling_unsupported = false; // latched: the game's final pass is a permutation Luma doesn't replicate
   uint32_t unsupported_final_hash = 0;
   ComPtr<ID3D11Resource> scene_texture;    // the TAA resolve target (render resolution), this frame
   ComPtr<ID3D11Resource> tonemap_target;   // the game's render resolution tonemap target, this frame
   uint2 render_size = {0, 0};              // the resolve's real area
   uint2 render_texture_size = {0, 0};      // its (padded) textures
   uint2 upscale_output_size = {0, 0};
   ComPtr<ID3D11Texture2D> taa_copy;        // copy of the TAA output (render resolution)
   ComPtr<ID3D11ShaderResourceView> taa_copy_srv;
   // Copy of the scene right after the last draw that targets it after the TAA (lens flares / glow sprites), taken before the
   // bloom compute chain, which also writes into (or reuses) the scene texture: "post_draws_copy - taa_copy" = the sprites only
   ComPtr<ID3D11Texture2D> post_draws_copy;
   ComPtr<ID3D11ShaderResourceView> post_draws_copy_srv;
   uint32_t post_draws_count = 0; // this frame
   // The snapshot is taken once, after the last post-TAA draw: right before the next draw/dispatch that isn't one
   // (the bloom chain writes into the scene), instead of a full copy after each of them (up to 20 per eye in VR)
   bool post_copy_pending = false;
   ComPtr<ID3D11Resource> post_copy_source;
   D3D11_TEXTURE2D_DESC last_scene_desc = {}; // the TAA resolve target's description (diagnostics)
   ComPtr<ID3D11Texture2D> composed;        // DLSS + sharpening + post-TAA draws (output resolution, linear HDR)
   ComPtr<ID3D11ShaderResourceView> composed_srv;
   ComPtr<ID3D11UnorderedAccessView> composed_uav;
   ComPtr<ID3D11Texture2D> upscaled_tonemap; // the game's tonemap re-run at the output resolution
   ComPtr<ID3D11RenderTargetView> upscaled_tonemap_rtv;
   ComPtr<ID3D11ShaderResourceView> upscaled_tonemap_srv;
   DXGI_FORMAT upscaled_tonemap_format = DXGI_FORMAT_UNKNOWN;
   ComPtr<ID3D11Buffer> final_cb; // Luma_SWS_FinalComposite's constants
   uint32_t final_cb_values[4] = {~0u, ~0u, ~0u, ~0u};
   ComPtr<ID3D11Buffer> compose_cb;
   float compose_cb_values[4] = {-1.f, -1.f, -1.f, -1.f};
   bool sr_output_recreated = false;
   int jitter_layout = -1; // -1 unknown, 0 column registers, 1 row registers (picked every frame)
   double last_layout_errors[2] = {0.0, 0.0};

   // ---- Diagnostics (shown in the overlay) ----
   struct Stats
   {
      uint32_t taa_resolves = 0;
      uint32_t taa_deferred = 0;
      uint32_t taa_size_mismatch = 0;
      uint32_t cb_misses = 0;
      uint32_t jitter_misses = 0;
      uint32_t sr_draws = 0;
      uint32_t sr_failures = 0;
      uint32_t upscaled_draws = 0;
      uint32_t tonemaps_upscaled = 0;
      uint32_t finals_upscaled = 0;
      uint32_t downsampled_draws = 0;
      uint32_t finals_downsampled = 0;
      uint32_t upscale_incomplete = 0;
      uint32_t post_taa_draws = 0;
      uint32_t taa_vr = 0;      // resolves recognized as VR eyes
      uint32_t vr_eye_draws = 0; // DLSS draws on VR eyes
      uint32_t vr_eyes_upscaled = 0;   // eyes whose tonemap was re-run at the target size
      uint32_t vr_ui_upscaled = 0;     // UI draws re-run into our eye images
      uint32_t vr_ui_fallbacks = 0;    // eyes left to the game's image (UI constants unreadable or an unknown draw)
      uint32_t vr_compositions = 0;    // side-by-side composition draws also drawn into our twin texture
      uint32_t vr_compositions_upscaled = 0; // ... with our eye image
      uint32_t vr_cinema_upscaled = 0; // presentation "cinema" projections re-run at the target size
   };
   Stats frame_stats;      // being accumulated this frame
   Stats last_frame_stats; // shown
   float last_jitter_px_x = 0.f;
   float last_jitter_px_y = 0.f;
   uint2 last_taa_size = {0, 0};     // the resolve's real area (its constants)
   uint2 last_texture_size = {0, 0}; // its (padded) textures
   const char* last_cb_source = "none";
   float last_mip_lod_bias = 0.f;
   uint2 last_dlss_output_size = {0, 0}; // DLSS's output size, last frame it ran
   uint32_t unknown_downsample_final_hash = 0;
   // The last frames' jitter (in pixels), to show how many distinct sub-pixel positions the game cycles through
   static constexpr int kJitterHistory = 64;
   float jitter_history_x[kJitterHistory] = {};
   float jitter_history_y[kJitterHistory] = {};
   int jitter_history_count = 0;
   int jitter_history_next = 0;

   // ---- VR mode, detected from the TAA resolves themselves ----
   // ReShade's VR hook doesn't survive the game restarting OpenVR within a session, so VR is recognized by its rendering:
   // two resolves per frame (one per eye, rendered one after the other into the same textures) of the same area, from
   // two cameras about an IPD apart. The desktop window still presents once per frame, which delimits the frames.
   struct FrameResolve
   {
      uint2 area = {0, 0};
      float camera[3] = {};
      bool camera_ok = false;
   };
   static constexpr int kMaxFrameResolves = 4;
   FrameResolve frame_resolves[kMaxFrameResolves]; // this frame's (immediate context, readable constants)
   int frame_resolve_count = 0;
   int vr_eyes_this_frame = 0; // eye resolves seen so far this frame (0 = first eye, 1 = second eye)
   bool vr_mode = false;
   int vr_match_streak = 0;
   int vr_miss_streak = 0;
   uint2 vr_eye_size = {0, 0};
   float vr_camera_distance = 0.f; // last pair's (the IPD, in the game's units: metres)
   // DLSS for the second eye: a view of Core's instance (own feature and history), with its own output texture
   SR::InstanceData* vr_view = nullptr;
   SR::Type vr_view_type = SR::Type::None;
   ComPtr<ID3D11Texture2D> vr_view_output;
   ComPtr<ID3D11ShaderResourceView> vr_view_output_srv;
   bool vr_view_output_recreated = false;

   // ---- VR upscaling (the game's VR resolution scale below 100%) ----
   // The game renders each eye at its scale x the runtime's recommended size and submits them at that size (the compositor
   // stretches them). With DLSS, each eye is upscaled to the recommended size ("vr_target_size"): the eye's tonemap and UI
   // are re-run at that size into our own eye images, the composition draws them into a side-by-side texture of ours (a
   // "twin" of the game's, at the target size) and the submit hook hands that one to the runtime (see "VRSubmitHook").
   std::atomic<uint32_t> vr_target_w = 0, vr_target_h = 0; // DLSS's VR target: the runtime's recommended eye size x the VR resolution factor (0: unknown)
   uint32_t vr_recommended_w = 0, vr_recommended_h = 0;    // the runtime's recommended eye size
   float vr_target_factor = 1.0f;                          // the factor applied (the setting, lowered if the texture limit requires it)
   uint64_t vr_target_query_tick = 0;
   struct VRTwin
   {
      ComPtr<ID3D11Texture2D> texture;
      ComPtr<ID3D11RenderTargetView> rtv;
      DXGI_FORMAT rtv_format = DXGI_FORMAT_UNKNOWN;
      uint8_t eyes_drawn = 0; // this frame (bit per eye): submitted in place of the game's only with both
   };
   std::mutex vr_twins_mutex;
   std::unordered_map<uint64_t, VRTwin> vr_twins; // keyed by the game's side-by-side texture
   uint2 vr_twin_game_size = {0, 0};              // the game's side-by-side texture (last composed)
   // The submit hook: re-installed if OpenVR was restarted (no submits through it for a while)
   uint64_t vr_hook_check_tick = 0;
   uint32_t vr_hook_check_submits = 0;
   uint32_t vr_hook_installs = 0;
   // The presentations' "cinema" (a mono render projected on the UI cylinder into each eye image, "PS 9A5D520D"): re-run at
   // the target size into our eye images. Eyes found so far this frame.
   int vr_cinema_eyes = 0;
   bool vr_game_eye_frame[2] = {}; // this frame: "vr_game_eye_image" is this frame's eye image (tonemap or cinema re-run)
   // This frame's eye being processed after its TAA (-1: none), and what its chain has done so far
   int vr_up_eye = -1;
   bool vr_up_tonemapped = false;
   ID3D11ShaderResourceView* vr_up_dlss_srv = nullptr; // non-owning: the eye's DLSS output (Core's or the view's)
   // Per eye: the game's eye image (its tonemap target) and ours at the target size
   ComPtr<ID3D11Resource> vr_game_eye_image[2];
   ComPtr<ID3D11Texture2D> vr_eye_image[2];
   ComPtr<ID3D11RenderTargetView> vr_eye_image_rtv[2];
   ComPtr<ID3D11ShaderResourceView> vr_eye_image_srv[2];
   DXGI_FORMAT vr_eye_image_rtv_format[2] = {};
   DXGI_FORMAT vr_eye_image_srv_format[2] = {};
   bool vr_eye_ready[2] = {}; // this frame: our eye image holds the upscaled tonemap (+ UI)
   ComPtr<ID3D11Buffer> vr_ui_cb; // the UI's constants with the target size's inverse texel size
   uint32_t vr_unknown_eye_draw_ps = 0; // last pixel shader drawing into an eye image we can't re-run at the target size

   // ---- GPU time of the mod's DLSS work (DLSS + the copy/RCAS pass), per view: 0 = flat or first eye, 1 = second eye ----
   // Timestamp queries in a small ring of frames, read back without stalling a few frames later.
   struct GpuTimerFrame
   {
      ComPtr<ID3D11Query> disjoint;
      ComPtr<ID3D11Query> start[2];
      ComPtr<ID3D11Query> end[2];
      ComPtr<ID3D11Query> frame_start; // the frame's first draw/dispatch
      ComPtr<ID3D11Query> frame_end;   // the present
      bool used[2] = {};
      bool frame_started = false;
      bool began = false;   // the disjoint query is open (this frame)
      bool pending = false; // ended, waiting for the results
   };
   static constexpr int kGpuTimerFrames = 6;
   GpuTimerFrame gpu_timer_frames[kGpuTimerFrames];
   int gpu_timer_index = 0;
   bool gpu_timer_failed = false;
   float dlss_gpu_ms_last[2] = {};
   float dlss_gpu_ms_avg[2] = {};    // exponential moving average (about the last second)
   float dlss_gpu_ms_window_max[2] = {}; // since the last VR diagnostics window
   float dlss_gpu_ms_window_sum[2] = {};
   uint32_t dlss_gpu_window_count[2] = {};
   // The whole frame on the GPU: from the frame's first draw/dispatch to the present (see "GpuTimerFrameStart")
   bool gpu_frame_timer_armed = false; // this frame's start is recorded (or can't be): skip the check until the present
   float gpu_frame_ms_avg = 0.f;
   float gpu_frame_ms_window_max = 0.f;
   float gpu_frame_ms_window_sum = 0.f;
   uint32_t gpu_frame_window_count = 0;

   // ---- VR diagnostics (ReShade's OpenVR compositor hook, when it is there) ----
   // ReShade wraps "IVRCompositor::Submit" in a swapchain without a window, presented once per eye submit
   std::atomic<bool> vr_active = false;
   std::mutex vr_mutex; // everything below
   uint64_t vr_swapchain = 0;
   uint2 vr_back_buffer_size = {0, 0}; // ReShade's side-by-side copy: 2 x eye width
   uint32_t vr_back_buffer_format = 0;
   uint64_t vr_init_tick = 0;
   // One TAA resolve kind, as seen over the current diagnostics window
   struct VRTaaSig
   {
      uint32_t cb_w = 0, cb_h = 0;      // the resolve's real area
      uint32_t tex_w = 0, tex_h = 0;    // its scene color texture
      uint32_t tex_array = 0;           // array size of the scene color
      int color_slice = -1;             // array slice of the scene color view (-1: not an array view)
      uint32_t out_w = 0, out_h = 0;    // the resolved color target (u3)
      uint64_t out_id = 0;              // its identity (one per eye if the eyes use separate targets)
      uint32_t count = 0;
      float eye[3] = {};                // camera position from the unjittered inverse view projection (last one)
      float jx = 0.f, jy = 0.f;         // jitter in pixels (last one)
      bool jitter_ok = false;
   };
   static constexpr int kMaxVRTaaSigs = 8;
   VRTaaSig vr_taa_sigs[kMaxVRTaaSigs];
   int vr_taa_sig_count = 0;
   uint32_t vr_window_taa = 0;
   uint32_t vr_window_desktop_presents = 0;
   uint32_t vr_window_left_presents = 0;
   uint32_t vr_window_right_presents = 0;
   uint64_t vr_window_start_tick = 0;
   uint32_t vr_diag_lines = 0;
   std::string vr_last_summary; // shown in the overlay

   // ---- Frame pacing (desktop window): how long the game's Present call blocks, and the frame interval ----
   // In VR the window is a mirror presented once per frame: if presenting it waits for the monitor, it caps the headset.
   LARGE_INTEGER present_start = {};      // QPC at the desktop present event (just before the real Present)
   LARGE_INTEGER last_present_start = {};
   double present_block_ms_sum = 0.0, present_block_ms_max = 0.0;
   double frame_interval_ms_sum = 0.0, frame_interval_ms_max = 0.0;
   uint32_t present_block_count = 0, frame_interval_count = 0;
   std::string desktop_swapchain_info; // its DXGI description and the monitor's refresh rate
};

class StarWarsSquadrons final : public Game
{
   static StarWarsSquadronsGameDeviceData& GetGameDeviceData(DeviceData& device_data)
   {
      return *static_cast<StarWarsSquadronsGameDeviceData*>(device_data.game);
   }

   // ---------------------------------------------------------------- events ----------------------------------------------------------------

   static void OnInitPipeline(reshade::api::device* device, reshade::api::pipeline_layout layout, uint32_t subobject_count, const reshade::api::pipeline_subobject* subobjects, reshade::api::pipeline pipeline)
   {
      for (uint32_t i = 0; i < subobject_count; ++i)
      {
         if (subobjects[i].type != reshade::api::pipeline_subobject_type::compute_shader || subobjects[i].data == nullptr)
            continue;
         const auto* desc = static_cast<const reshade::api::shader_desc*>(subobjects[i].data);
         if (desc->code == nullptr || desc->code_size == 0)
            continue;
         const auto* code = static_cast<const uint8_t*>(desc->code);
         if (!IsTAAResolveBytecode(code, desc->code_size))
            continue;
         const uint32_t hash = Shader::BinToHash(code, desc->code_size);
         const std::unique_lock lock(g_taa_hashes_mutex);
         g_taa_hashes.insert(hash);
      }
   }

   // Per thread: the small DISCARD maps waiting for their unmap
   struct PendingMap
   {
      uint64_t handle;
      const uint8_t* data;
      uint32_t size;
   };
   static inline thread_local PendingMap tls_pending_maps[8] = {};
   static inline thread_local int tls_pending_count = 0;

   static void OnMapBufferRegion(reshade::api::device* device, reshade::api::resource resource, uint64_t offset, uint64_t size, reshade::api::map_access access, void** data)
   {
      if (data == nullptr || *data == nullptr)
         return;
      const bool discard = access == reshade::api::map_access::write_discard;
      const bool no_overwrite = access == reshade::api::map_access::write_only;
      if (!discard && !no_overwrite)
         return;
      DeviceData* device_data = device->get_private_data<DeviceData>();
      if (device_data == nullptr || !device_data->game)
         return;
      ID3D11Buffer* buffer = reinterpret_cast<ID3D11Buffer*>(resource.handle);
      D3D11_BUFFER_DESC bd = {};
      buffer->GetDesc(&bd);
      if ((bd.BindFlags & D3D11_BIND_CONSTANT_BUFFER) == 0 || bd.Usage != D3D11_USAGE_DYNAMIC)
         return;
      auto& gd = GetGameDeviceData(*device_data);

      if (bd.ByteWidth >= 65536)
      {
         const std::unique_lock lock(gd.cb_mutex);
         for (int i = 0; i < gd.ring_count; ++i)
         {
            if (gd.rings[i].handle != resource.handle)
               continue;
            if (discard)
               gd.rings[i].data = nullptr; // the old allocation may be freed: never read it again
            else if (gd.rings[i].data != nullptr)
               gd.rings[i].data = static_cast<const uint8_t*>(*data);
            return;
         }
         if (!discard && gd.ring_count < StarWarsSquadronsGameDeviceData::kMaxRings)
         {
            gd.rings[gd.ring_count++] = {.handle = resource.handle, .data = static_cast<const uint8_t*>(*data), .size = bd.ByteWidth};
         }
         return;
      }

      // Small per-pass CB of exactly the resolve's size, or one we asked for: copy its contents when the game unmaps it
      if (discard && tls_pending_count < int(std::size(tls_pending_maps)))
      {
         bool wanted = bd.ByteWidth == kTaaCbSize;
         if (!wanted && bd.ByteWidth <= 1024)
         {
            const std::shared_lock lock(gd.cb_mutex);
            wanted = gd.wanted_cb_handles.contains(resource.handle);
         }
         if (wanted)
            tls_pending_maps[tls_pending_count++] = {resource.handle, static_cast<const uint8_t*>(*data), bd.ByteWidth};
      }
   }

   static void OnUnmapBufferRegion(reshade::api::device* device, reshade::api::resource resource)
   {
      for (int i = 0; i < tls_pending_count; ++i)
      {
         if (tls_pending_maps[i].handle != resource.handle)
            continue;
         const PendingMap pending = tls_pending_maps[i];
         tls_pending_maps[i] = tls_pending_maps[--tls_pending_count];
         DeviceData* device_data = device->get_private_data<DeviceData>();
         if (device_data == nullptr || !device_data->game)
            return;
         auto& gd = GetGameDeviceData(*device_data);
         std::vector<uint8_t> copy(pending.data, pending.data + pending.size);
         const std::unique_lock lock(gd.cb_mutex);
         gd.small_cb_shadows[resource.handle] = std::move(copy);
         return;
      }
   }

   static void OnDestroyResource(reshade::api::device* device, reshade::api::resource resource)
   {
      DeviceData* device_data = device->get_private_data<DeviceData>();
      if (device_data == nullptr || !device_data->game)
         return;
      auto& gd = GetGameDeviceData(*device_data);
      const std::unique_lock lock(gd.cb_mutex);
      for (int i = 0; i < gd.ring_count; ++i)
      {
         if (gd.rings[i].handle == resource.handle)
         {
            gd.rings[i] = gd.rings[--gd.ring_count];
            break;
         }
      }
      gd.small_cb_shadows.erase(resource.handle);
      gd.wanted_cb_handles.erase(resource.handle);
      bool had_twin;
      {
         const std::lock_guard lock_twins(gd.vr_twins_mutex);
         had_twin = gd.vr_twins.erase(resource.handle) != 0;
      }
      if (had_twin)
      {
         const std::lock_guard lock_submit(g_vr_submit_mutex);
         g_vr_submit_replacements.erase(reinterpret_cast<void*>(resource.handle));
      }
   }

   // ---------------------------------------------------------------- TAA -> DLSS ----------------------------------------------------------------

   // Copies the resolve's cb0 (as bound at the dispatch) into "out". Returns the source name, or nullptr.
   static const char* ReadTaaConstants(ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd, uint8_t (&out)[kTaaCbSize])
   {
      if (!gd.immediate_context1)
      {
         ComPtr<ID3D11DeviceContext1> context1;
         if (SUCCEEDED(context->QueryInterface(context1.put())))
            gd.immediate_context1 = context1.get();
      }
      ID3D11Buffer* cb = nullptr;
      UINT first_constant = 0, num_constants = 0;
      if (gd.immediate_context1)
         gd.immediate_context1->CSGetConstantBuffers1(0, 1, &cb, &first_constant, &num_constants);
      else
         context->CSGetConstantBuffers(0, 1, &cb);
      if (!cb)
         return nullptr;
      const uint64_t handle = reinterpret_cast<uint64_t>(cb);
      cb->Release(); // only the handle is needed
      const uint64_t byte_offset = uint64_t(first_constant) * 16u;

      const std::shared_lock lock(gd.cb_mutex);
      for (int i = 0; i < gd.ring_count; ++i)
      {
         const auto& ring = gd.rings[i];
         if (ring.handle != handle || ring.data == nullptr || byte_offset + kTaaCbSize > ring.size)
            continue;
         memcpy(out, ring.data + byte_offset, kTaaCbSize);
         return "ring";
      }
      if (first_constant == 0)
      {
         if (const auto it = gd.small_cb_shadows.find(handle); it != gd.small_cb_shadows.end() && it->second.size() >= kTaaCbSize)
         {
            memcpy(out, it->second.data(), kTaaCbSize);
            return "discard";
         }
      }
      return nullptr;
   }

   // The pixel shader's constant buffer "slot" as bound at this draw, "size" bytes into "out" (from a CB ring or a small
   // DISCARD-mapped CB's shadow). If it can't be read yet, the CB is shadowed from its next map on (false until then).
   static bool ReadPSConstants(ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd, UINT slot, uint8_t* out, uint32_t size)
   {
      if (!gd.immediate_context1)
      {
         ComPtr<ID3D11DeviceContext1> context1;
         if (SUCCEEDED(context->QueryInterface(context1.put())))
            gd.immediate_context1 = context1.get();
      }
      ID3D11Buffer* cb = nullptr;
      UINT first_constant = 0, num_constants = 0;
      if (gd.immediate_context1)
         gd.immediate_context1->PSGetConstantBuffers1(slot, 1, &cb, &first_constant, &num_constants);
      else
         context->PSGetConstantBuffers(slot, 1, &cb);
      if (!cb)
         return false;
      D3D11_BUFFER_DESC bd = {};
      cb->GetDesc(&bd);
      const uint64_t handle = reinterpret_cast<uint64_t>(cb);
      cb->Release(); // only the handle is needed
      const uint64_t byte_offset = uint64_t(first_constant) * 16u;
      {
         const std::shared_lock lock(gd.cb_mutex);
         for (int i = 0; i < gd.ring_count; ++i)
         {
            const auto& ring = gd.rings[i];
            if (ring.handle != handle || ring.data == nullptr || byte_offset + size > ring.size)
               continue;
            memcpy(out, ring.data + byte_offset, size);
            return true;
         }
         if (first_constant == 0)
         {
            if (const auto it = gd.small_cb_shadows.find(handle); it != gd.small_cb_shadows.end() && it->second.size() >= size)
            {
               memcpy(out, it->second.data(), size);
               return true;
            }
         }
      }
      if (bd.Usage == D3D11_USAGE_DYNAMIC && bd.ByteWidth <= 1024 && bd.ByteWidth >= size)
      {
         const std::unique_lock lock(gd.cb_mutex);
         gd.wanted_cb_handles.insert(handle);
      }
      return false;
   }

   // Records a resolve for the VR detection (see "FrameResolve"). Returns its eye (0 or 1) in VR mode, -1 otherwise.
   static int ClassifyTaaResolve(ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd)
   {
      uint8_t cb_data[kTaaCbSize];
      if (!ReadTaaConstants(context, gd, cb_data))
         return -1;
      StarWarsSquadronsGameDeviceData::FrameResolve resolve;
      memcpy(&resolve.area.x, cb_data + kTaaCbWidthOffset, 4);
      memcpy(&resolve.area.y, cb_data + kTaaCbWidthOffset + 4, 4);
      if (resolve.area.x == 0 || resolve.area.y == 0)
         return -1;
      const float* inv_j = reinterpret_cast<const float*>(cb_data + kTaaCbInvJitteredVPOffset);
      const float* inv_u = reinterpret_cast<const float*>(cb_data + kTaaCbInvUnjitteredVPOffset);
      float jx, jy;
      int layout = -1;
      double errors[2];
      ComputeJitterNDCAutoLayout(inv_j, inv_u, resolve.area.x, resolve.area.y, jx, jy, layout, errors);
      resolve.camera_ok = CameraPosition(inv_u, (layout >= 0 ? layout : (std::max)(gd.jitter_layout, 0)) == 1, resolve.camera);
      if (gd.frame_resolve_count < StarWarsSquadronsGameDeviceData::kMaxFrameResolves)
         gd.frame_resolves[gd.frame_resolve_count] = resolve;
      gd.frame_resolve_count++;

      if (!gd.vr_mode || resolve.area.x != gd.vr_eye_size.x || resolve.area.y != gd.vr_eye_size.y || gd.vr_eyes_this_frame >= 2)
         return -1;
      return gd.vr_eyes_this_frame++;
   }

   // End of frame: was it a VR frame? A few in a row switch VR mode on, a longer run without (menus and loading screens
   // keep rendering both eyes in VR) switches it off.
   static void UpdateVRMode(StarWarsSquadronsGameDeviceData& gd)
   {
      bool pair = false;
      float distance = 0.f;
      if (gd.frame_resolve_count == 2)
      {
         const auto& a = gd.frame_resolves[0];
         const auto& b = gd.frame_resolves[1];
         if (a.area.x == b.area.x && a.area.y == b.area.y && a.camera_ok && b.camera_ok)
         {
            const float dx = a.camera[0] - b.camera[0], dy = a.camera[1] - b.camera[1], dz = a.camera[2] - b.camera[2];
            distance = std::sqrt(dx * dx + dy * dy + dz * dz);
            // An IPD in metres (with margin for world scale settings). A static picture-in-picture view would be farther.
            pair = distance > 0.02f && distance < 0.3f;
         }
      }
      constexpr int kFramesToEnter = 3;
      constexpr int kFramesToLeave = 60;
      if (pair)
      {
         gd.vr_miss_streak = 0;
         if (++gd.vr_match_streak >= kFramesToEnter)
         {
            gd.vr_mode = true;
            gd.vr_eye_size = gd.frame_resolves[0].area;
            gd.vr_camera_distance = distance;
         }
      }
      else
      {
         gd.vr_match_streak = 0;
         if (gd.vr_mode && ++gd.vr_miss_streak >= kFramesToLeave)
            gd.vr_mode = false;
      }
      gd.frame_resolve_count = 0;
      gd.vr_eyes_this_frame = 0;
   }

   // ---- GPU timing of the DLSS work (see "GpuTimerFrame") ----
   static StarWarsSquadronsGameDeviceData::GpuTimerFrame* GpuTimerCurrent(ID3D11Device* device, StarWarsSquadronsGameDeviceData& gd)
   {
      if (gd.gpu_timer_failed)
         return nullptr;
      auto& frame = gd.gpu_timer_frames[gd.gpu_timer_index];
      if (frame.pending)
         return nullptr; // results not back yet from kGpuTimerFrames frames ago: skip timing this frame
      if (!frame.disjoint)
      {
         D3D11_QUERY_DESC desc = {D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
         bool ok = SUCCEEDED(device->CreateQuery(&desc, frame.disjoint.put()));
         desc.Query = D3D11_QUERY_TIMESTAMP;
         for (int i = 0; i < 2 && ok; ++i)
            ok = SUCCEEDED(device->CreateQuery(&desc, frame.start[i].put())) && SUCCEEDED(device->CreateQuery(&desc, frame.end[i].put()));
         ok = ok && SUCCEEDED(device->CreateQuery(&desc, frame.frame_start.put())) && SUCCEEDED(device->CreateQuery(&desc, frame.frame_end.put()));
         if (!ok)
         {
            gd.gpu_timer_failed = true;
            return nullptr;
         }
      }
      return &frame;
   }

   static void GpuTimerStart(ID3D11Device* device, ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd, int slot)
   {
      auto* frame = GpuTimerCurrent(device, gd);
      if (!frame || frame->used[slot])
         return;
      if (!frame->began)
      {
         context->Begin(frame->disjoint.get());
         frame->began = true;
      }
      context->End(frame->start[slot].get());
   }

   // At the frame's first draw/dispatch on the immediate context (the game records nothing on deferred contexts): the
   // start of the whole frame's GPU time, which ends at the present. It spans the frame's GPU work, plus any gaps where
   // the GPU waited for the CPU to submit more (CPU bound) or was preempted (the VR compositor), but not the wait between
   // frames (the present, OpenVR's pacing).
   static void GpuTimerFrameStart(ID3D11Device* device, ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd)
   {
      gd.gpu_frame_timer_armed = true;
      auto* frame = GpuTimerCurrent(device, gd);
      if (!frame || frame->began)
         return;
      context->Begin(frame->disjoint.get());
      frame->began = true;
      context->End(frame->frame_start.get());
      frame->frame_started = true;
   }

   static void GpuTimerEnd(ID3D11Device* device, ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd, int slot)
   {
      auto* frame = GpuTimerCurrent(device, gd);
      if (!frame || !frame->began || frame->used[slot])
         return;
      context->End(frame->end[slot].get());
      frame->used[slot] = true;
   }

   // At the present: closes this frame's timing, then collects whatever earlier frames have ready (never waits)
   static void GpuTimerEndFrame(ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd)
   {
      gd.gpu_frame_timer_armed = false;
      auto& current = gd.gpu_timer_frames[gd.gpu_timer_index];
      if (current.began)
      {
         if (current.frame_started)
            context->End(current.frame_end.get());
         context->End(current.disjoint.get());
         current.began = false;
         current.pending = true;
         gd.gpu_timer_index = (gd.gpu_timer_index + 1) % StarWarsSquadronsGameDeviceData::kGpuTimerFrames;
      }
      for (int n = 0; n < StarWarsSquadronsGameDeviceData::kGpuTimerFrames; ++n)
      {
         // Oldest first
         auto& frame = gd.gpu_timer_frames[(gd.gpu_timer_index + n) % StarWarsSquadronsGameDeviceData::kGpuTimerFrames];
         if (!frame.pending)
            continue;
         D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint = {};
         if (context->GetData(frame.disjoint.get(), &disjoint, sizeof(disjoint), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK)
            continue;
         for (int slot = 0; slot < 2; ++slot)
         {
            if (!frame.used[slot])
               continue;
            UINT64 start = 0, end = 0;
            if (!disjoint.Disjoint && disjoint.Frequency > 0 && context->GetData(frame.start[slot].get(), &start, sizeof(start), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
                context->GetData(frame.end[slot].get(), &end, sizeof(end), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK && end >= start)
            {
               const float ms = float(double(end - start) * 1000.0 / double(disjoint.Frequency));
               gd.dlss_gpu_ms_last[slot] = ms;
               gd.dlss_gpu_ms_avg[slot] = gd.dlss_gpu_ms_avg[slot] > 0.f ? gd.dlss_gpu_ms_avg[slot] + (ms - gd.dlss_gpu_ms_avg[slot]) * 0.05f : ms;
               gd.dlss_gpu_ms_window_max[slot] = (std::max)(gd.dlss_gpu_ms_window_max[slot], ms);
               gd.dlss_gpu_ms_window_sum[slot] += ms;
               gd.dlss_gpu_window_count[slot]++;
            }
            frame.used[slot] = false;
         }
         if (frame.frame_started)
         {
            UINT64 start = 0, end = 0;
            if (!disjoint.Disjoint && disjoint.Frequency > 0 && context->GetData(frame.frame_start.get(), &start, sizeof(start), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
                context->GetData(frame.frame_end.get(), &end, sizeof(end), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK && end >= start)
            {
               const float ms = float(double(end - start) * 1000.0 / double(disjoint.Frequency));
               gd.gpu_frame_ms_avg = gd.gpu_frame_ms_avg > 0.f ? gd.gpu_frame_ms_avg + (ms - gd.gpu_frame_ms_avg) * 0.05f : ms;
               gd.gpu_frame_ms_window_max = (std::max)(gd.gpu_frame_ms_window_max, ms);
               gd.gpu_frame_ms_window_sum += ms;
               gd.gpu_frame_window_count++;
            }
            frame.frame_started = false;
         }
         frame.pending = false;
      }
   }

   static void DestroyVRView(StarWarsSquadronsGameDeviceData& gd)
   {
      if (gd.vr_view)
      {
         if (const auto it = sr_implementations.find(gd.vr_view_type); it != sr_implementations.end() && it->second)
            it->second->DestroyView(gd.vr_view);
         gd.vr_view = nullptr;
      }
      gd.vr_view_type = SR::Type::None;
      gd.vr_view_output_srv.reset();
      gd.vr_view_output.reset();
   }

   static DrawOrDispatchOverrideType ReplaceTAAResolve(ID3D11Device* native_device, ID3D11DeviceContext* native_device_context, DeviceData& device_data, StarWarsSquadronsGameDeviceData& gd,
      std::function<void()>* original_draw_dispatch_func, int vr_eye)
   {
      SR::InstanceData* const core_instance_data = (gd.sr_active ? device_data.GetSRInstanceData() : nullptr);
      if (!core_instance_data || original_draw_dispatch_func == nullptr || !*original_draw_dispatch_func)
         return DrawOrDispatchOverrideType::None;
      // VR: the first eye uses Core's instance, the second eye a view of it (its own DLSS feature, so its own history)
      SR::InstanceData* sr_instance_data = core_instance_data;
      if (vr_eye == 1)
      {
         if (gd.vr_view && gd.vr_view_type != device_data.sr_type)
            DestroyVRView(gd);
         if (!gd.vr_view)
         {
            gd.vr_view = sr_implementations[device_data.sr_type]->CreateView(core_instance_data);
            gd.vr_view_type = device_data.sr_type;
         }
         if (!gd.vr_view)
            return DrawOrDispatchOverrideType::None; // this SR implementation has no views: the second eye keeps the native TAA
         sr_instance_data = gd.vr_view;
      }

      ComPtr<ID3D11ShaderResourceView> srv_depth, srv_mvs, srv_color;
      native_device_context->CSGetShaderResources(0, 1, srv_depth.put()); // t0
      native_device_context->CSGetShaderResources(1, 1, srv_mvs.put());   // t1
      native_device_context->CSGetShaderResources(3, 1, srv_color.put()); // t3
      ComPtr<ID3D11UnorderedAccessView> uav_resolved;
      native_device_context->CSGetUnorderedAccessViews(3, 1, uav_resolved.put()); // u3
      if (!srv_depth || !srv_mvs || !srv_color || !uav_resolved)
         return DrawOrDispatchOverrideType::None;

      ComPtr<ID3D11Resource> res_depth, res_mvs, res_color, res_resolved;
      srv_depth->GetResource(res_depth.put());
      srv_mvs->GetResource(res_mvs.put());
      srv_color->GetResource(res_color.put());
      uav_resolved->GetResource(res_resolved.put());

      D3D11_TEXTURE2D_DESC color_desc = {}, resolved_desc = {};
      {
         ComPtr<ID3D11Texture2D> tex;
         if (SUCCEEDED(res_color->QueryInterface(tex.put())))
            tex->GetDesc(&color_desc);
      }
      {
         ComPtr<ID3D11Texture2D> tex;
         if (SUCCEEDED(res_resolved->QueryInterface(tex.put())))
            tex->GetDesc(&resolved_desc);
      }
      gd.last_texture_size = {color_desc.Width, color_desc.Height};

      // This frame's constants: the resolve's real size and its jitter
      uint8_t cb_data[kTaaCbSize];
      const char* cb_source = ReadTaaConstants(native_device_context, gd, cb_data);
      if (!cb_source)
      {
         gd.frame_stats.cb_misses++;
         return DrawOrDispatchOverrideType::None;
      }
      gd.last_cb_source = cb_source;
      uint32_t cb_width = 0, cb_height = 0;
      memcpy(&cb_width, cb_data + kTaaCbWidthOffset, 4);
      memcpy(&cb_height, cb_data + kTaaCbWidthOffset + 4, 4);
      gd.last_taa_size = {cb_width, cb_height};
      // Frostbite pads its render targets (e.g. a 1009 px tall window renders into 1012 px tall textures): the resolve's real
      // area is its constants' size, a sub-rectangle at the top left of the textures. Anything else is a stale/wrong buffer.
      constexpr uint32_t kMaxPadding = 64;
      if (cb_width == 0 || cb_height == 0 || cb_width > color_desc.Width || cb_height > color_desc.Height || color_desc.Width - cb_width > kMaxPadding ||
          color_desc.Height - cb_height > kMaxPadding || resolved_desc.Width < cb_width || resolved_desc.Height < cb_height)
      {
         gd.frame_stats.cb_misses++; // never feed DLSS a wrong jitter
         return DrawOrDispatchOverrideType::None;
      }
      const uint32_t w = cb_width, h = cb_height;
      // Only the main view is replaced. DLSS's target is the display size x the supersampling factor:
      // - In place (DLAA): the game renders at about the target, or above it. Not always exactly (a maximized window renders
      //   at 1920x1012 and presents at 1920x1009). DLSS outputs at the resolve's own size into the game's target; above the
      //   display the final pass downsamples the game's tonemap (see "TryReplaceFinal").
      // - Upscaling: the game renders below the target (same aspect ratio, at least 25% of it). DLSS outputs at the target,
      //   and the game's tonemap and final pass are redirected to that image (see "TryUpscaleTonemap" / "TryReplaceFinal").
      // Other views (smaller ones like holograms) keep the native TAA.
      const uint32_t display_w = uint32_t(device_data.output_resolution.x), display_h = uint32_t(device_data.output_resolution.y);
      const float ss = RoundSuperSampling(g_super_sampling);
      const uint32_t out_w = (std::max)(uint32_t(std::lround(display_w * ss)), 1u), out_h = (std::max)(uint32_t(std::lround(display_h * ss)), 1u);
      constexpr int kMainViewTolerance = 64;
      const float out_aspect = float(display_w) / float((std::max)(display_h, 1u));
      const bool main_aspect = std::fabs(float(w) / float(h) - out_aspect) < 0.03f * out_aspect;
      const bool near_target = std::abs(int(w) - int(out_w)) <= kMainViewTolerance && std::abs(int(h) - int(out_h)) <= kMainViewTolerance;
      const bool near_display = std::abs(int(w) - int(display_w)) <= kMainViewTolerance && std::abs(int(h) - int(display_h)) <= kMainViewTolerance;
      // Above the target (supersampling lowered live below the game's render scale): DLAA at the game's size, downsampled
      const bool above_target = main_aspect && w >= out_w && h >= out_h && w <= display_w * 4 && h <= display_h * 4;
      // VR eyes (the desktop window is only a mirror): upscaled to the runtime's recommended eye size when the game renders
      // below it and the submit hook is in place (the runtime then gets our side-by-side texture, see "VRSubmitHook"), else
      // DLAA in place at the eye's render size
      bool vr_upscale = false;
      uint32_t vr_out_w = 0, vr_out_h = 0;
      if (vr_eye >= 0)
      {
         vr_out_w = gd.vr_target_w.load();
         vr_out_h = gd.vr_target_h.load();
         const float vr_aspect = float(vr_out_w) / float((std::max)(vr_out_h, 1u));
         vr_upscale = VRSubmitHookInstalled() && vr_out_w > 0 && w < vr_out_w && h < vr_out_h && w * 4 >= vr_out_w && h * 4 >= vr_out_h && std::fabs(float(w) / float(h) - vr_aspect) < 0.03f * vr_aspect &&
                      FindNativeCS(device_data, CompileTimeStringHash("SWS Compose Upscaled CS")) != nullptr;
      }
      const bool in_place = (vr_eye >= 0 && !vr_upscale) || (vr_eye < 0 && (near_target || above_target || (ss <= 1.0f && near_display)));
      const bool upscale_size = vr_upscale || (vr_eye < 0 && !in_place && main_aspect && w < out_w && h < out_h && w * 4 >= out_w && h * 4 >= out_h);
      if (!in_place && !upscale_size)
      {
         gd.frame_stats.taa_size_mismatch++;
         return DrawOrDispatchOverrideType::None;
      }
      if (vr_eye < 0 && upscale_size && gd.upscaling_unsupported)
         return DrawOrDispatchOverrideType::None;
      const bool upscaling = upscale_size;
      // In place above the display (by more than the padding): the final pass has to downsample
      const bool downsampling = vr_eye < 0 && !upscaling && (w > display_w + kMainViewTolerance || h > display_h + kMainViewTolerance);
      const uint32_t ow = upscaling ? (vr_upscale ? vr_out_w : out_w) : w, oh = upscaling ? (vr_upscale ? vr_out_h : out_h) : h;
      const float* inv_j = reinterpret_cast<const float*>(cb_data + kTaaCbInvJitteredVPOffset);
      const float* inv_u = reinterpret_cast<const float*>(cb_data + kTaaCbInvUnjitteredVPOffset);
      float jx = 0.f, jy = 0.f;
      int layout = -1;
      const bool jitter_ok = ComputeJitterNDCAutoLayout(inv_j, inv_u, w, h, jx, jy, layout, gd.last_layout_errors);
      if (jitter_ok)
         gd.jitter_layout = layout;
      if (!jitter_ok)
      {
         gd.frame_stats.jitter_misses++;
         return DrawOrDispatchOverrideType::None;
      }

      // Looked up with "find": "operator[]" would insert on a miss, mutating a map Core reads concurrently
      const auto copy_cs_it = device_data.native_compute_shaders.find(CompileTimeStringHash("SWS SR Output Copy CS"));
      ID3D11ComputeShader* copy_cs = (copy_cs_it != device_data.native_compute_shaders.end()) ? copy_cs_it->second.get() : nullptr;
      if (copy_cs == nullptr)
         return DrawOrDispatchOverrideType::None;
      if (upscaling && (FindNativeCS(device_data, CompileTimeStringHash("SWS Compose Upscaled CS")) == nullptr || FindNativeCS(device_data, CompileTimeStringHash("SWS Final Composite CS")) == nullptr))
         return DrawOrDispatchOverrideType::None;

      // The native resolve first: it keeps the engine's history/velocity magnitude valid (seamless switch back to TAA)
      (*original_draw_dispatch_func)();
      // From here on we must return Replaced: the native dispatch already ran.

      if (upscaling)
      {
         // The TAA output as the native resolve left it: the post-TAA draws are later taken as "scene - this"
         D3D11_TEXTURE2D_DESC copy_desc = {};
         if (gd.taa_copy)
            gd.taa_copy->GetDesc(&copy_desc);
         if (!gd.taa_copy || copy_desc.Width != resolved_desc.Width || copy_desc.Height != resolved_desc.Height || copy_desc.Format != resolved_desc.Format)
         {
            gd.taa_copy.reset();
            gd.taa_copy_srv.reset();
            D3D11_TEXTURE2D_DESC desc = resolved_desc;
            desc.MipLevels = 1;
            desc.ArraySize = 1;
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            desc.CPUAccessFlags = 0;
            desc.MiscFlags = 0;
            if (SUCCEEDED(native_device->CreateTexture2D(&desc, nullptr, gd.taa_copy.put())))
               native_device->CreateShaderResourceView(gd.taa_copy.get(), nullptr, gd.taa_copy_srv.put());
         }
         if (!gd.taa_copy_srv)
         {
            gd.frame_stats.sr_failures++;
            return DrawOrDispatchOverrideType::Replaced;
         }
         // Mip 0 only: CopyResource silently does nothing unless both textures match exactly (mips, array size...)
         native_device_context->CopySubresourceRegion(gd.taa_copy.get(), 0, 0, 0, 0, res_resolved.get(), 0, nullptr);
         gd.last_scene_desc = resolved_desc;
         // Same layout for the post-TAA draws snapshot
         D3D11_TEXTURE2D_DESC post_desc = {};
         if (gd.post_draws_copy)
            gd.post_draws_copy->GetDesc(&post_desc);
         if (!gd.post_draws_copy || post_desc.Width != resolved_desc.Width || post_desc.Height != resolved_desc.Height || post_desc.Format != resolved_desc.Format)
         {
            gd.post_draws_copy.reset();
            gd.post_draws_copy_srv.reset();
            D3D11_TEXTURE2D_DESC desc;
            gd.taa_copy->GetDesc(&desc);
            if (SUCCEEDED(native_device->CreateTexture2D(&desc, nullptr, gd.post_draws_copy.put())))
               native_device->CreateShaderResourceView(gd.post_draws_copy.get(), nullptr, gd.post_draws_copy_srv.put());
         }
         gd.post_draws_count = 0;
      }

      // SR output (rgba16f): the scene size (DLAA) or the output size (upscaling). The second VR eye has its own.
      D3D11_TEXTURE2D_DESC output_texture_desc = {};
      output_texture_desc.Width = ow;
      output_texture_desc.Height = oh;
      output_texture_desc.MipLevels = 1;
      output_texture_desc.ArraySize = 1;
      output_texture_desc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
      output_texture_desc.SampleDesc.Count = 1;
      output_texture_desc.Usage = D3D11_USAGE_DEFAULT;
      output_texture_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
      ID3D11Texture2D* output_texture = nullptr;
      ID3D11ShaderResourceView* output_srv = nullptr;
      bool* output_recreated = nullptr;
      bool output_resized = false;
      if (vr_eye == 1)
      {
         D3D11_TEXTURE2D_DESC output_desc = {};
         if (gd.vr_view_output)
            gd.vr_view_output->GetDesc(&output_desc);
         output_resized = output_desc.Width != ow || output_desc.Height != oh;
         if (output_resized || !gd.vr_view_output_srv)
         {
            gd.vr_view_output_srv.reset();
            gd.vr_view_output.reset();
            if (SUCCEEDED(native_device->CreateTexture2D(&output_texture_desc, nullptr, gd.vr_view_output.put())))
               native_device->CreateShaderResourceView(gd.vr_view_output.get(), nullptr, gd.vr_view_output_srv.put());
            gd.vr_view_output_recreated = true;
         }
         output_texture = gd.vr_view_output.get();
         output_srv = gd.vr_view_output_srv.get();
         output_recreated = &gd.vr_view_output_recreated;
      }
      else
      {
         D3D11_TEXTURE2D_DESC output_desc = {};
         if (device_data.sr_output_color)
            device_data.sr_output_color->GetDesc(&output_desc);
         output_resized = output_desc.Width != ow || output_desc.Height != oh;
         if (output_resized || !gd.sr_output_srv)
         {
            gd.sr_output_srv.reset();
            device_data.sr_output_color.reset();
            if (SUCCEEDED(native_device->CreateTexture2D(&output_texture_desc, nullptr, &device_data.sr_output_color)))
               native_device->CreateShaderResourceView(device_data.sr_output_color.get(), nullptr, gd.sr_output_srv.put());
            gd.sr_output_recreated = true;
         }
         output_texture = device_data.sr_output_color.get();
         output_srv = gd.sr_output_srv.get();
         output_recreated = &gd.sr_output_recreated;
      }
      if (!output_srv)
      {
         gd.frame_stats.sr_failures++;
         return DrawOrDispatchOverrideType::Replaced;
      }

      const float rw = float(w), rh = float(h);
      const SR::SettingsData settings_data = {
         .output_width = ow,
         .output_height = oh,
         .render_width = w,
         .render_height = h,
         .hdr = true,            // scene color = linear HDR (the resolve log-encodes it itself)
         .inverted_depth = true, // reverse-Z
         .mvs_jittered = g_mv_jittered,
         .mvs_x_scale = (g_mv_flip_x ? -1.f : 1.f) * 0.5f * rw,
         .mvs_y_scale = (g_mv_flip_y ? 1.f : -1.f) * 0.5f * rh,
         .auto_exposure = g_auto_exposure,
         .render_preset = dlss_render_preset,
      };
      sr_implementations[device_data.sr_type]->UpdateSettings(sr_instance_data, native_device_context, settings_data);

      const float jitter_px_x = (g_jitter_flip_x ? 1.f : -1.f) * jx * 0.5f * rw;
      const float jitter_px_y = (g_jitter_flip_y ? 1.f : -1.f) * jy * 0.5f * rh;
      gd.last_jitter_px_x = jitter_px_x;
      gd.last_jitter_px_y = jitter_px_y;
      gd.jitter_history_x[gd.jitter_history_next] = jitter_px_x;
      gd.jitter_history_y[gd.jitter_history_next] = jitter_px_y;
      gd.jitter_history_next = (gd.jitter_history_next + 1) % StarWarsSquadronsGameDeviceData::kJitterHistory;
      gd.jitter_history_count = (std::min)(gd.jitter_history_count + 1, StarWarsSquadronsGameDeviceData::kJitterHistory);

      const SR::SuperResolutionImpl::DrawData draw_data = {
         .reset = device_data.force_reset_sr || output_resized,
         .output_color = output_texture,
         .source_color = res_color.get(),
         .motion_vectors = res_mvs.get(),
         .depth_buffer = res_depth.get(),
         .render_width = w,
         .render_height = h,
         .jitter_x = jitter_px_x,
         .jitter_y = jitter_px_y,
         .near_plane = 0.1f,
         .far_plane = 100000.f,
         .frame_index = cb_luma_global_settings.FrameIndex,
      };

      // NGX doesn't restore the state it touches
      DrawStateStack<DrawStateStackType::FullGraphics> graphics_state;
      DrawStateStack<DrawStateStackType::Compute> compute_state;
      graphics_state.Cache(native_device_context, device_data.uav_max_count);
      compute_state.Cache(native_device_context, device_data.uav_max_count);

      const int timer_slot = (vr_eye == 1) ? 1 : 0;
      GpuTimerStart(native_device, native_device_context, gd, timer_slot);
      const bool drawn = sr_implementations[device_data.sr_type]->Draw(sr_instance_data, native_device_context, draw_data);
      if (drawn && !upscaling)
      {
         native_device_context->CSSetShader(copy_cs, nullptr, 0);
         // UAV first, then SRV (an SRV whose resource is still UAV-bound gets silently NULLed). Clear the full UAV range:
         // the SR backend may have left its output on any slot.
         ID3D11UnorderedAccessView* uavs[D3D11_1_UAV_SLOT_COUNT] = {uav_resolved.get()};
         native_device_context->CSSetUnorderedAccessViews(0, device_data.uav_max_count, uavs, nullptr);
         native_device_context->CSSetShaderResources(0, 1, &output_srv);
         // Sharpness constants, re-uploaded only when the setting changes
         if (!gd.copy_cb)
         {
            const CD3D11_BUFFER_DESC cb_desc(16, D3D11_BIND_CONSTANT_BUFFER, D3D11_USAGE_DEFAULT);
            native_device->CreateBuffer(&cb_desc, nullptr, gd.copy_cb.put());
            gd.copy_cb_sharpness = -1.f;
         }
         if (gd.copy_cb && gd.copy_cb_sharpness != g_sharpness)
         {
            const float cb_values[4] = {std::clamp(g_sharpness, 0.f, kMaxSharpness), 0.f, 0.f, 0.f};
            native_device_context->UpdateSubresource(gd.copy_cb.get(), 0, nullptr, cb_values, 0, 0);
            gd.copy_cb_sharpness = g_sharpness;
         }
         ID3D11Buffer* cb = gd.copy_cb.get();
         native_device_context->CSSetConstantBuffers(0, 1, &cb);
         native_device_context->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
      }
      GpuTimerEnd(native_device, native_device_context, gd, timer_slot);
      compute_state.Restore(native_device_context);
      graphics_state.Restore(native_device_context);

      if (!drawn)
      {
         gd.frame_stats.sr_failures++;
         return DrawOrDispatchOverrideType::Replaced; // the native result is already in u3
      }
      // DLSS draws nothing into a new output texture until its feature is created again after a draw (see the MEA module)
      if (std::exchange(*output_recreated, false))
      {
         SR::SettingsData recreate_settings = settings_data;
         recreate_settings.mvs_jittered = !recreate_settings.mvs_jittered;
         sr_implementations[device_data.sr_type]->UpdateSettings(sr_instance_data, native_device_context, recreate_settings);
      }
      gd.frame_stats.sr_draws++;
      if (vr_eye >= 0)
         gd.frame_stats.vr_eye_draws++;
      if (upscaling && vr_eye >= 0)
      {
         // This eye's tonemap and UI are re-run at the target size later (see "TryVRUpscaleTonemap"), before the next eye
         gd.frame_stats.upscaled_draws++;
         gd.vr_up_eye = vr_eye;
         gd.vr_up_tonemapped = false;
         gd.vr_up_dlss_srv = output_srv;
         gd.vr_eye_ready[vr_eye] = false;
         gd.scene_texture = res_resolved;
         gd.render_size = {w, h};
         gd.render_texture_size = {resolved_desc.Width, resolved_desc.Height};
         gd.upscale_output_size = {ow, oh};
      }
      else if (upscaling)
      {
         // The tonemap and the final pass pick the output resolution image up later this frame
         gd.frame_stats.upscaled_draws++;
         gd.upscaling_frame = true;
         gd.tonemap_upscaled = false;
         gd.final_upscaled = false;
         gd.scene_texture = res_resolved;
         gd.render_size = {w, h};
         gd.render_texture_size = {resolved_desc.Width, resolved_desc.Height};
         gd.upscale_output_size = {ow, oh};
      }
      else if (downsampling && FindNativeCS(device_data, CompileTimeStringHash("SWS Final Composite CS")) != nullptr)
      {
         // The game's tonemap (render size) is found later this frame, then its final pass downsamples it
         gd.frame_stats.downsampled_draws++;
         gd.downsample_frame = true;
         gd.tonemap_upscaled = false;
         gd.final_upscaled = false;
         gd.scene_texture = res_resolved;
         gd.render_size = {w, h};
         gd.render_texture_size = {resolved_desc.Width, resolved_desc.Height};
      }
      gd.last_dlss_output_size = {ow, oh};
      device_data.render_resolution = {rw, rh};
      device_data.has_drawn_sr = true;
      device_data.has_drawn_main_post_processing = true;
      return DrawOrDispatchOverrideType::Replaced;
   }

   static ID3D11ComputeShader* FindNativeCS(DeviceData& device_data, uint32_t name)
   {
      // "find": "operator[]" would insert on a miss, mutating a map Core reads concurrently
      const auto it = device_data.native_compute_shaders.find(name);
      return (it != device_data.native_compute_shaders.end()) ? it->second.get() : nullptr;
   }

   static bool EnsureTexture(ID3D11Device* device, uint2 size, DXGI_FORMAT format, UINT bind_flags, ComPtr<ID3D11Texture2D>& texture, ComPtr<ID3D11ShaderResourceView>* srv,
      ComPtr<ID3D11UnorderedAccessView>* uav, ComPtr<ID3D11RenderTargetView>* rtv)
   {
      if (texture)
      {
         D3D11_TEXTURE2D_DESC desc;
         texture->GetDesc(&desc);
         if (desc.Width == size.x && desc.Height == size.y && desc.Format == format)
            return true;
      }
      texture.reset();
      if (srv) srv->reset();
      if (uav) uav->reset();
      if (rtv) rtv->reset();
      D3D11_TEXTURE2D_DESC desc = {};
      desc.Width = size.x;
      desc.Height = size.y;
      desc.MipLevels = 1;
      desc.ArraySize = 1;
      desc.Format = format;
      desc.SampleDesc.Count = 1;
      desc.Usage = D3D11_USAGE_DEFAULT;
      desc.BindFlags = bind_flags;
      if (FAILED(device->CreateTexture2D(&desc, nullptr, texture.put())))
         return false;
      bool ok = true;
      if (srv) ok &= SUCCEEDED(device->CreateShaderResourceView(texture.get(), nullptr, srv->put()));
      if (uav) ok &= SUCCEEDED(device->CreateUnorderedAccessView(texture.get(), nullptr, uav->put()));
      if (rtv) ok &= SUCCEEDED(device->CreateRenderTargetView(texture.get(), nullptr, rtv->put()));
      if (!ok)
         texture.reset();
      return ok;
   }

   // The game's tonemap: the draw that reads this frame's TAA resolve target and writes a render size 10 bit target
   static bool IsTonemapDraw(ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd, ComPtr<ID3D11Resource>& target, D3D11_RENDER_TARGET_VIEW_DESC& rtv_desc)
   {
      ComPtr<ID3D11ShaderResourceView> scene_srv;
      context->PSGetShaderResources(0, 1, scene_srv.put());
      if (!scene_srv)
         return false;
      ComPtr<ID3D11Resource> scene;
      scene_srv->GetResource(scene.put());
      if (scene.get() != gd.scene_texture.get())
         return false;
      ComPtr<ID3D11RenderTargetView> rtv;
      context->OMGetRenderTargets(1, rtv.put(), nullptr);
      if (!rtv)
         return false;
      rtv->GetDesc(&rtv_desc);
      target.reset();
      rtv->GetResource(target.put());
      ComPtr<ID3D11Texture2D> target_texture;
      if (FAILED(target->QueryInterface(target_texture.put())))
         return false;
      D3D11_TEXTURE2D_DESC target_desc;
      target_texture->GetDesc(&target_desc);
      if (target_desc.Width != gd.render_texture_size.x || target_desc.Height != gd.render_texture_size.y)
         return false;
      // Flat: a 10 bit target. VR: the eye image is 8 bit RGBA.
      const auto is_10bit = [](DXGI_FORMAT f) { return f == DXGI_FORMAT_R10G10B10A2_UNORM || f == DXGI_FORMAT_R10G10B10A2_TYPELESS; };
      const auto is_8bit = [](DXGI_FORMAT f) { return f == DXGI_FORMAT_R8G8B8A8_TYPELESS || f == DXGI_FORMAT_R8G8B8A8_UNORM || f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB; };
      if (!is_10bit(rtv_desc.Format) && !is_10bit(target_desc.Format) && !(gd.vr_up_eye >= 0 && (is_8bit(rtv_desc.Format) || is_8bit(target_desc.Format))))
         return false;
      return true;
   }

   // DLSS's output + sharpening + the post-TAA draws (their delta at the render size, upsampled), at the output size into
   // "gd.composed" (Luma_SWS_ComposeUpscaled.hlsl)
   static bool ComposeUpscaled(ID3D11Device* native_device, ID3D11DeviceContext* context, DeviceData& device_data, StarWarsSquadronsGameDeviceData& gd, ID3D11ShaderResourceView* dlss_output_srv)
   {
      ID3D11ComputeShader* compose_cs = FindNativeCS(device_data, CompileTimeStringHash("SWS Compose Upscaled CS"));
      const uint2 out_size = gd.upscale_output_size;
      if (!compose_cs || !dlss_output_srv || !gd.taa_copy_srv ||
          !EnsureTexture(native_device, out_size, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, gd.composed, std::addressof(gd.composed_srv), std::addressof(gd.composed_uav), nullptr))
         return false;
      DrawStateStack<DrawStateStackType::Compute> compute_state;
      compute_state.Cache(context, device_data.uav_max_count);
      const float cb_values[4] = {std::clamp(g_sharpness, 0.f, kMaxSharpness), float(gd.render_size.x) / float(gd.render_texture_size.x), float(gd.render_size.y) / float(gd.render_texture_size.y), float(g_upscale_debug_mode)};
      if (!gd.compose_cb)
      {
         const CD3D11_BUFFER_DESC cb_desc(16, D3D11_BIND_CONSTANT_BUFFER, D3D11_USAGE_DEFAULT);
         native_device->CreateBuffer(&cb_desc, nullptr, gd.compose_cb.put());
      }
      if (gd.compose_cb && memcmp(cb_values, gd.compose_cb_values, sizeof(cb_values)) != 0)
      {
         context->UpdateSubresource(gd.compose_cb.get(), 0, nullptr, cb_values, 0, 0);
         memcpy(gd.compose_cb_values, cb_values, sizeof(cb_values));
      }
      context->CSSetShader(compose_cs, nullptr, 0);
      ID3D11UnorderedAccessView* uavs[D3D11_1_UAV_SLOT_COUNT] = {gd.composed_uav.get()};
      context->CSSetUnorderedAccessViews(0, device_data.uav_max_count, uavs, nullptr);
      // Without post-TAA draws the TAA copy itself: the sprite delta is then 0
      ID3D11ShaderResourceView* post_draws = (gd.post_draws_count > 0 && gd.post_draws_copy_srv) ? gd.post_draws_copy_srv.get() : gd.taa_copy_srv.get();
      ID3D11ShaderResourceView* srvs[3] = {dlss_output_srv, post_draws, gd.taa_copy_srv.get()};
      context->CSSetShaderResources(0, 3, srvs);
      ID3D11SamplerState* sampler = device_data.sampler_state_linear.get();
      context->CSSetSamplers(0, 1, &sampler);
      ID3D11Buffer* cb = gd.compose_cb.get();
      context->CSSetConstantBuffers(0, 1, &cb);
      context->Dispatch((out_size.x + 7) / 8, (out_size.y + 7) / 8, 1);
      ID3D11UnorderedAccessView* null_uavs[D3D11_1_UAV_SLOT_COUNT] = {};
      context->CSSetUnorderedAccessViews(0, device_data.uav_max_count, null_uavs, nullptr);
      compute_state.Restore(context);
      return true;
   }

   // Supersampling in place: only remembers the game's tonemap target (the final pass downsamples it)
   static void TrackTonemap(ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd)
   {
      ComPtr<ID3D11Resource> target;
      D3D11_RENDER_TARGET_VIEW_DESC rtv_desc;
      if (!IsTonemapDraw(context, gd, target, rtv_desc))
         return;
      gd.tonemap_target = target;
      gd.tonemap_upscaled = true;
   }

   // The game's tonemap is re-run at DLSS's output size on the DLSS image. Its scene and bloom are sampled with normalized
   // UVs, so only the input, the target and the viewport change. The native draw runs too: its target identifies the final pass.
   static bool TryUpscaleTonemap(ID3D11Device* native_device, ID3D11DeviceContext* context, DeviceData& device_data, StarWarsSquadronsGameDeviceData& gd, std::function<void()>* original_draw)
   {
      if (original_draw == nullptr || !*original_draw)
         return false;
      ComPtr<ID3D11Resource> target;
      D3D11_RENDER_TARGET_VIEW_DESC rtv_desc;
      if (!IsTonemapDraw(context, gd, target, rtv_desc))
         return false;
      ID3D11ComputeShader* compose_cs = FindNativeCS(device_data, CompileTimeStringHash("SWS Compose Upscaled CS"));
      if (!compose_cs || !gd.sr_output_srv || !gd.taa_copy_srv)
         return false;

      const uint2 out_size = gd.upscale_output_size;
      const DXGI_FORMAT tonemap_format = (rtv_desc.Format == DXGI_FORMAT_R10G10B10A2_TYPELESS) ? DXGI_FORMAT_R10G10B10A2_UNORM : rtv_desc.Format;
      if (!EnsureTexture(native_device, out_size, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, gd.composed, std::addressof(gd.composed_srv), std::addressof(gd.composed_uav), nullptr) ||
          !EnsureTexture(native_device, out_size, tonemap_format, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, gd.upscaled_tonemap, std::addressof(gd.upscaled_tonemap_srv), nullptr, std::addressof(gd.upscaled_tonemap_rtv)))
         return false;

      // The native tonemap first (render resolution, into the game's target)
      (*original_draw)();

      // 1) DLSS + sharpening + post-TAA draws, at the output resolution
      {
         DrawStateStack<DrawStateStackType::Compute> compute_state;
         compute_state.Cache(context, device_data.uav_max_count);
         const float cb_values[4] = {std::clamp(g_sharpness, 0.f, kMaxSharpness), float(gd.render_size.x) / float(gd.render_texture_size.x), float(gd.render_size.y) / float(gd.render_texture_size.y), float(g_upscale_debug_mode)};
         if (!gd.compose_cb)
         {
            const CD3D11_BUFFER_DESC cb_desc(16, D3D11_BIND_CONSTANT_BUFFER, D3D11_USAGE_DEFAULT);
            native_device->CreateBuffer(&cb_desc, nullptr, gd.compose_cb.put());
         }
         if (gd.compose_cb && memcmp(cb_values, gd.compose_cb_values, sizeof(cb_values)) != 0)
         {
            context->UpdateSubresource(gd.compose_cb.get(), 0, nullptr, cb_values, 0, 0);
            memcpy(gd.compose_cb_values, cb_values, sizeof(cb_values));
         }
         context->CSSetShader(compose_cs, nullptr, 0);
         ID3D11UnorderedAccessView* uavs[D3D11_1_UAV_SLOT_COUNT] = {gd.composed_uav.get()};
         context->CSSetUnorderedAccessViews(0, device_data.uav_max_count, uavs, nullptr);
         // Without post-TAA draws this frame the TAA copy itself: the sprite delta is then 0
         ID3D11ShaderResourceView* post_draws = (gd.post_draws_count > 0 && gd.post_draws_copy_srv) ? gd.post_draws_copy_srv.get() : gd.taa_copy_srv.get();
         ID3D11ShaderResourceView* srvs[3] = {gd.sr_output_srv.get(), post_draws, gd.taa_copy_srv.get()};
         context->CSSetShaderResources(0, 3, srvs);
         ID3D11SamplerState* sampler = device_data.sampler_state_linear.get();
         context->CSSetSamplers(0, 1, &sampler);
         ID3D11Buffer* cb = gd.compose_cb.get();
         context->CSSetConstantBuffers(0, 1, &cb);
         context->Dispatch((out_size.x + 7) / 8, (out_size.y + 7) / 8, 1);
         ID3D11UnorderedAccessView* null_uavs[D3D11_1_UAV_SLOT_COUNT] = {};
         context->CSSetUnorderedAccessViews(0, device_data.uav_max_count, null_uavs, nullptr);
         compute_state.Restore(context);
      }

      // 2) The game's tonemap again, at the output resolution
      {
         DrawStateStack<DrawStateStackType::SimpleGraphics> graphics_state;
         graphics_state.Cache(context, device_data.uav_max_count);
         ID3D11ShaderResourceView* composed = gd.composed_srv.get();
         context->PSSetShaderResources(0, 1, &composed);
         ID3D11RenderTargetView* target_view = gd.upscaled_tonemap_rtv.get();
         context->OMSetRenderTargets(1, &target_view, nullptr);
         SetViewportFullscreen(context, out_size);
         const D3D11_RECT scissor = {0, 0, LONG(out_size.x), LONG(out_size.y)};
         context->RSSetScissorRects(1, &scissor);
         (*original_draw)();
         graphics_state.Restore(context);
      }

      gd.tonemap_target = target;
      gd.tonemap_upscaled = true;
      gd.frame_stats.tonemaps_upscaled++;
      return true;
   }

   // The game's final pass (scene + UI -> swapchain) is replaced by Luma's version (Luma_SWS_FinalComposite.hlsl), with all
   // the game's other bindings and constants:
   // - upscaling: it reads DLSS's output size tonemap (downsampled when supersampling, else loaded 1:1);
   // - supersampling in place: it downsamples the game's own (render size) tonemap.
   // "pixel": the windowed mode permutations, a pixel shader draw (same bindings and constants) instead of a dispatch
   static bool TryReplaceFinal(ID3D11DeviceContext* context, DeviceData& device_data, StarWarsSquadronsGameDeviceData& gd, uint32_t compute_hash, std::function<void()>* original_dispatch, bool pixel = false)
   {
      if (original_dispatch == nullptr || !*original_dispatch)
         return false;
      ComPtr<ID3D11ShaderResourceView> main_srv;
      if (pixel)
         context->PSGetShaderResources(0, 1, main_srv.put());
      else
         context->CSGetShaderResources(0, 1, main_srv.put());
      if (!main_srv)
         return false;
      ComPtr<ID3D11Resource> main_texture;
      main_srv->GetResource(main_texture.put());
      if (main_texture.get() != gd.tonemap_target.get())
         return false;
      const bool upscaled = gd.upscaling_frame;
      const int output_mode = GetFinalPassOutputMode(compute_hash);
      if (output_mode < 0)
      {
         if (upscaled)
         {
            // Not a permutation Luma replicates (e.g. HDR output): native TAA from now on
            gd.upscaling_unsupported = true;
            gd.unsupported_final_hash = compute_hash;
         }
         else
         {
            gd.unknown_downsample_final_hash = compute_hash; // the game downsamples itself
         }
         gd.final_upscaled = true; // done with this frame
         return false;
      }
      ID3D11ComputeShader* final_cs = pixel ? nullptr : FindNativeCS(device_data, CompileTimeStringHash("SWS Final Composite CS"));
      ID3D11PixelShader* final_ps = nullptr;
      if (pixel)
      {
         const auto it = device_data.native_pixel_shaders.find(CompileTimeStringHash("SWS Final Composite PS"));
         final_ps = (it != device_data.native_pixel_shaders.end()) ? it->second.get() : nullptr;
      }
      if ((!final_cs && !final_ps) || (upscaled && !gd.upscaled_tonemap_srv))
         return false;
      const uint2 source_size = upscaled ? gd.upscale_output_size : gd.render_size;
      const uint32_t display_w = uint32_t(device_data.output_resolution.x), display_h = uint32_t(device_data.output_resolution.y);
      const bool resample = source_size.x != display_w || source_size.y != display_h;

      DrawStateStack<DrawStateStackType::Compute> compute_state;
      DrawStateStack<DrawStateStackType::SimpleGraphics> graphics_state;
      if (pixel)
      {
         graphics_state.Cache(context, device_data.uav_max_count);
         context->PSSetShader(final_ps, nullptr, 0);
      }
      else
      {
         compute_state.Cache(context, device_data.uav_max_count);
         context->CSSetShader(final_cs, nullptr, 0);
      }
      if (upscaled)
      {
         ID3D11ShaderResourceView* upscaled_srv = gd.upscaled_tonemap_srv.get();
         if (pixel)
            context->PSSetShaderResources(0, 1, &upscaled_srv);
         else
            context->CSSetShaderResources(0, 1, &upscaled_srv);
      }
      // b1: output mode, resample, source area (the game's constants stay on b0)
      if (!gd.final_cb)
      {
         const CD3D11_BUFFER_DESC cb_desc(16, D3D11_BIND_CONSTANT_BUFFER, D3D11_USAGE_DEFAULT);
         ComPtr<ID3D11Device> device;
         context->GetDevice(device.put());
         device->CreateBuffer(&cb_desc, nullptr, gd.final_cb.put());
         memset(gd.final_cb_values, 0xFF, sizeof(gd.final_cb_values));
      }
      const uint32_t cb_values[4] = {uint32_t(output_mode), resample ? 1u : 0u, source_size.x, source_size.y};
      if (gd.final_cb && memcmp(cb_values, gd.final_cb_values, sizeof(cb_values)) != 0)
      {
         context->UpdateSubresource(gd.final_cb.get(), 0, nullptr, cb_values, 0, 0);
         memcpy(gd.final_cb_values, cb_values, sizeof(cb_values));
      }
      ID3D11Buffer* final_cb = gd.final_cb.get();
      if (pixel)
         context->PSSetConstantBuffers(1, 1, &final_cb);
      else
         context->CSSetConstantBuffers(1, 1, &final_cb);
      (*original_dispatch)(); // the game's own draw / dispatch size (64x1 thread groups over the output)
      if (pixel)
         graphics_state.Restore(context);
      else
         compute_state.Restore(context);
      gd.final_upscaled = true;
      if (upscaled)
         gd.frame_stats.finals_upscaled++;
      else
         gd.frame_stats.finals_downsampled++;
      return true;
   }

   // ---------------------------------------------------------------- VR upscaling ----------------------------------------------------------------
   // Per eye, after its TAA (DLSS upscaled it into its own output): the post-TAA pass, the tonemap and the UI, then at the
   // end of the frame the composition of both eyes into the side-by-side texture the game submits.

   // The post-TAA snapshot (see "post_copy_pending")
   static void MarkPostCopy(StarWarsSquadronsGameDeviceData& gd, ID3D11Resource* source)
   {
      gd.post_copy_pending = true;
      gd.post_copy_source = source;
   }
   static void FlushPostCopy(ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd)
   {
      if (!gd.post_copy_pending)
         return;
      gd.post_copy_pending = false;
      if (gd.post_draws_copy && gd.post_copy_source)
         context->CopySubresourceRegion(gd.post_draws_copy.get(), 0, 0, 0, 0, gd.post_copy_source.get(), 0, nullptr);
      gd.post_copy_source.reset();
   }

   // Post-TAA draws before the tonemap: into the scene itself (lens flares, as in flat mode), or VR's full screen pass that
   // reads the scene and writes a new render size scene the bloom and tonemap then use. Snapshot right after it: the
   // delta to the TAA output is added (upsampled) to the DLSS image.
   static bool TryVRPostPass(ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd, std::function<void()>* original_draw)
   {
      if (original_draw == nullptr || !*original_draw || !gd.post_draws_copy)
         return false;
      ComPtr<ID3D11RenderTargetView> rtv;
      ComPtr<ID3D11DepthStencilView> dsv;
      context->OMGetRenderTargets(1, rtv.put(), dsv.put());
      if (!rtv)
         return false;
      ComPtr<ID3D11Resource> target;
      rtv->GetResource(target.put());
      if (target.get() == gd.scene_texture.get())
      {
         (*original_draw)();
         MarkPostCopy(gd, target.get());
         gd.post_draws_count++;
         gd.frame_stats.post_taa_draws++;
         return true;
      }
      ComPtr<ID3D11ShaderResourceView> srv;
      context->PSGetShaderResources(0, 1, srv.put());
      if (!srv)
         return false;
      ComPtr<ID3D11Resource> source;
      srv->GetResource(source.put());
      if (source.get() != gd.scene_texture.get())
         return false;
      ComPtr<ID3D11Texture2D> target_texture;
      if (FAILED(target->QueryInterface(target_texture.put())))
         return false;
      D3D11_TEXTURE2D_DESC target_desc, copy_desc;
      target_texture->GetDesc(&target_desc);
      gd.post_draws_copy->GetDesc(&copy_desc);
      // Same size and format as the scene (the exposure and bloom pyramid draws read the scene into smaller targets)
      if (target_desc.Width != copy_desc.Width || target_desc.Height != copy_desc.Height || target_desc.Format != copy_desc.Format)
         return false;
      (*original_draw)();
      MarkPostCopy(gd, target.get());
      gd.post_draws_count++;
      gd.frame_stats.post_taa_draws++;
      gd.scene_texture = target; // the tonemap reads this one
      return true;
   }

   // Our eye image: the game's eye image format (typeless, for its RTV and SRV formats), at the target size
   static bool EnsureVREyeImage(ID3D11Device* native_device, StarWarsSquadronsGameDeviceData& gd, int eye, DXGI_FORMAT format, DXGI_FORMAT rtv_format, uint2 size)
   {
      D3D11_TEXTURE2D_DESC eye_desc = {};
      if (gd.vr_eye_image[eye])
         gd.vr_eye_image[eye]->GetDesc(&eye_desc);
      if (gd.vr_eye_image[eye] && eye_desc.Width == size.x && eye_desc.Height == size.y && eye_desc.Format == format && gd.vr_eye_image_rtv_format[eye] == rtv_format)
         return true;
      gd.vr_eye_image[eye].reset();
      gd.vr_eye_image_rtv[eye].reset();
      gd.vr_eye_image_srv[eye].reset();
      D3D11_TEXTURE2D_DESC desc = {};
      desc.Width = size.x;
      desc.Height = size.y;
      desc.MipLevels = 1;
      desc.ArraySize = 1;
      desc.Format = format;
      desc.SampleDesc.Count = 1;
      desc.Usage = D3D11_USAGE_DEFAULT;
      desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
      if (FAILED(native_device->CreateTexture2D(&desc, nullptr, gd.vr_eye_image[eye].put())))
         return false;
      D3D11_RENDER_TARGET_VIEW_DESC view_desc = {};
      view_desc.Format = rtv_format;
      view_desc.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
      if (FAILED(native_device->CreateRenderTargetView(gd.vr_eye_image[eye].get(), &view_desc, gd.vr_eye_image_rtv[eye].put())))
      {
         gd.vr_eye_image[eye].reset();
         return false;
      }
      gd.vr_eye_image_rtv_format[eye] = rtv_format;
      gd.vr_eye_image_srv_format[eye] = DXGI_FORMAT_UNKNOWN; // created at the composition, in the game's SRV format
      return true;
   }

   // The eye's tonemap: the native draw, then again at the target size on the composed DLSS image, into our eye image
   static bool TryVRUpscaleTonemap(ID3D11Device* native_device, ID3D11DeviceContext* context, DeviceData& device_data, StarWarsSquadronsGameDeviceData& gd, std::function<void()>* original_draw)
   {
      if (original_draw == nullptr || !*original_draw)
         return false;
      const int eye = gd.vr_up_eye;
      ComPtr<ID3D11Resource> target;
      D3D11_RENDER_TARGET_VIEW_DESC rtv_desc;
      if (eye < 0 || !IsTonemapDraw(context, gd, target, rtv_desc))
         return false;
      ComPtr<ID3D11Texture2D> target_texture;
      if (FAILED(target->QueryInterface(target_texture.put())))
         return false;
      D3D11_TEXTURE2D_DESC target_desc;
      target_texture->GetDesc(&target_desc);
      const uint2 out_size = gd.upscale_output_size;
      if (!EnsureVREyeImage(native_device, gd, eye, target_desc.Format, rtv_desc.Format, out_size))
         return false;

      // The native tonemap first (render size, into the game's eye image: the mirror window still shows it)
      (*original_draw)();
      // From here on the composition knows this eye's image (stretched into our side-by-side texture if not ready)
      gd.vr_game_eye_image[eye] = target;
      gd.vr_game_eye_frame[eye] = true;
      if (!ComposeUpscaled(native_device, context, device_data, gd, gd.vr_up_dlss_srv))
         return true;
      {
         DrawStateStack<DrawStateStackType::SimpleGraphics> graphics_state;
         graphics_state.Cache(context, device_data.uav_max_count);
         ID3D11ShaderResourceView* composed = gd.composed_srv.get();
         context->PSSetShaderResources(0, 1, &composed);
         ID3D11RenderTargetView* target_view = gd.vr_eye_image_rtv[eye].get();
         context->OMSetRenderTargets(1, &target_view, nullptr);
         SetViewportFullscreen(context, out_size);
         const D3D11_RECT scissor = {0, 0, LONG(out_size.x), LONG(out_size.y)};
         context->RSSetScissorRects(1, &scissor);
         (*original_draw)();
         graphics_state.Restore(context);
      }
      gd.vr_eye_ready[eye] = true;
      gd.vr_up_tonemapped = true;
      gd.frame_stats.vr_eyes_upscaled++;
      return true;
   }

   // VR's UI (menus and HUD projected on a cylinder, "PS 1C01D3DF"): its position comes from SV_Position x the inverse
   // texel size in its constants ("g_invTexSizeX/Y", cb0 at 44 and 48), the game's eye render size
   static constexpr uint32_t kVRUIPixelShader = 0x1C01D3DF;
   static constexpr uint32_t kVRUIConstantsSize = 176;
   static constexpr uint32_t kVRUIInvTexSizeOffset = 44;

   // Draws into the game's eye image after its tonemap (the UI): again into our eye image, at the target size. Only draws
   // whose resolution dependence is known are re-run; any other one leaves the eye to the game's image this frame.
   static bool TryVRUpscaleUI(ID3D11Device* native_device, ID3D11DeviceContext* context, DeviceData& device_data, StarWarsSquadronsGameDeviceData& gd, uint32_t ps_hash, std::function<void()>* original_draw)
   {
      const int eye = gd.vr_up_eye;
      if (original_draw == nullptr || !*original_draw || eye < 0 || !gd.vr_eye_ready[eye])
         return false;
      ComPtr<ID3D11RenderTargetView> rtv;
      ComPtr<ID3D11DepthStencilView> dsv;
      context->OMGetRenderTargets(1, rtv.put(), dsv.put());
      if (!rtv)
         return false;
      ComPtr<ID3D11Resource> target;
      rtv->GetResource(target.put());
      if (target.get() != gd.vr_game_eye_image[eye].get())
         return false;

      // The UI's constants, with the target size's inverse texel size
      bool constants_ok = false;
      if (ps_hash == kVRUIPixelShader && !dsv)
      {
         uint8_t constants[kVRUIConstantsSize];
         if (ReadPSConstants(context, gd, 0, constants, kVRUIConstantsSize))
         {
            float inv_size[2];
            memcpy(inv_size, constants + kVRUIInvTexSizeOffset, sizeof(inv_size));
            // Sanity: they are the render size's
            const bool expected = std::fabs(inv_size[0] * float(gd.render_size.x) - 1.f) < 0.02f && std::fabs(inv_size[1] * float(gd.render_size.y) - 1.f) < 0.02f;
            if (expected)
            {
               inv_size[0] = 1.f / float(gd.upscale_output_size.x);
               inv_size[1] = 1.f / float(gd.upscale_output_size.y);
               memcpy(constants + kVRUIInvTexSizeOffset, inv_size, sizeof(inv_size));
               if (!gd.vr_ui_cb)
               {
                  const CD3D11_BUFFER_DESC cb_desc(kVRUIConstantsSize, D3D11_BIND_CONSTANT_BUFFER, D3D11_USAGE_DEFAULT);
                  native_device->CreateBuffer(&cb_desc, nullptr, gd.vr_ui_cb.put());
               }
               if (gd.vr_ui_cb)
               {
                  context->UpdateSubresource(gd.vr_ui_cb.get(), 0, nullptr, constants, 0, 0);
                  constants_ok = true;
               }
            }
         }
      }
      (*original_draw)();
      if (!constants_ok)
      {
         // Not re-runnable: the composition uses the game's own eye image this frame (stretched), never a broken one
         gd.vr_eye_ready[eye] = false;
         if (ps_hash != kVRUIPixelShader)
            gd.vr_unknown_eye_draw_ps = ps_hash;
         gd.frame_stats.vr_ui_fallbacks++;
         return true;
      }
      DrawStateStack<DrawStateStackType::SimpleGraphics> graphics_state;
      graphics_state.Cache(context, device_data.uav_max_count);
      ID3D11Buffer* cb = gd.vr_ui_cb.get();
      context->PSSetConstantBuffers(0, 1, &cb);
      ID3D11RenderTargetView* target_view = gd.vr_eye_image_rtv[eye].get();
      context->OMSetRenderTargets(1, &target_view, nullptr);
      SetViewportFullscreen(context, gd.upscale_output_size);
      const D3D11_RECT scissor = {0, 0, LONG(gd.upscale_output_size.x), LONG(gd.upscale_output_size.y)};
      context->RSSetScissorRects(1, &scissor);
      (*original_draw)();
      graphics_state.Restore(context);
      gd.frame_stats.vr_ui_upscaled++;
      return true;
   }

   // The side-by-side composition: a draw from one of this frame's game eye images into a texture twice its width (the one the
   // game submits). The native draw runs (the game's texture stays valid: fallback when the submit hook misses a frame), then
   // the same draw into our "twin" of that texture at the target size, over its whole area (the vertex shader places each eye
   // in its half), with our eye image when ready (else the game's own, stretched like the compositor would). Once both eyes
   // are in it, the submit hook hands the twin to the runtime in place of the game's texture.
   static bool TryVRComposition(ID3D11Device* native_device, ID3D11DeviceContext* context, DeviceData& device_data, StarWarsSquadronsGameDeviceData& gd, std::function<void()>* original_draw)
   {
      if (original_draw == nullptr || !*original_draw || (!gd.vr_game_eye_frame[0] && !gd.vr_game_eye_frame[1]))
         return false;
      const uint32_t tw = gd.vr_target_w.load(), th = gd.vr_target_h.load();
      if (tw == 0 || th == 0)
         return false;
      ComPtr<ID3D11RenderTargetView> rtv;
      ComPtr<ID3D11DepthStencilView> dsv;
      context->OMGetRenderTargets(1, rtv.put(), dsv.put());
      if (!rtv || dsv)
         return false;
      ComPtr<ID3D11ShaderResourceView> source_srv;
      context->PSGetShaderResources(0, 1, source_srv.put());
      if (!source_srv)
         return false;
      ComPtr<ID3D11Resource> source;
      source_srv->GetResource(source.put());
      int eye = -1;
      for (int i = 0; i < 2; ++i)
      {
         if (gd.vr_game_eye_frame[i] && source.get() == gd.vr_game_eye_image[i].get())
         {
            eye = i;
            break;
         }
      }
      if (eye < 0)
         return false;
      ComPtr<ID3D11Resource> target;
      rtv->GetResource(target.put());
      ComPtr<ID3D11Texture2D> target_texture, source_texture;
      if (FAILED(target->QueryInterface(target_texture.put())) || FAILED(source->QueryInterface(source_texture.put())))
         return false;
      D3D11_TEXTURE2D_DESC target_desc, source_desc;
      target_texture->GetDesc(&target_desc);
      source_texture->GetDesc(&source_desc);
      // Two eyes wide (the mirror window, also drawn from the left eye, is left alone)
      if (target_desc.Width != source_desc.Width * 2 || target_desc.Height != source_desc.Height || target_desc.ArraySize != 1 || target_desc.SampleDesc.Count != 1)
         return false;
      D3D11_RENDER_TARGET_VIEW_DESC rtv_desc;
      rtv->GetDesc(&rtv_desc);

      // Our twin: the game's format, at the target size
      const uint2 twin_size = {tw * 2, th};
      ComPtr<ID3D11Texture2D> twin_texture;
      ComPtr<ID3D11RenderTargetView> twin_rtv;
      {
         const std::lock_guard lock(gd.vr_twins_mutex);
         auto& twin = gd.vr_twins[reinterpret_cast<uint64_t>(target.get())];
         D3D11_TEXTURE2D_DESC twin_desc = {};
         if (twin.texture)
            twin.texture->GetDesc(&twin_desc);
         if (!twin.texture || twin_desc.Width != twin_size.x || twin_desc.Height != twin_size.y || twin_desc.Format != target_desc.Format || twin.rtv_format != rtv_desc.Format)
         {
            twin = {};
            D3D11_TEXTURE2D_DESC desc = {};
            desc.Width = twin_size.x;
            desc.Height = twin_size.y;
            desc.MipLevels = 1;
            desc.ArraySize = 1;
            desc.Format = target_desc.Format;
            desc.SampleDesc.Count = 1;
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
            desc.MiscFlags = target_desc.MiscFlags & D3D11_RESOURCE_MISC_SHARED;
            D3D11_RENDER_TARGET_VIEW_DESC view_desc = {};
            view_desc.Format = rtv_desc.Format;
            view_desc.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
            if (FAILED(native_device->CreateTexture2D(&desc, nullptr, twin.texture.put())) || FAILED(native_device->CreateRenderTargetView(twin.texture.get(), &view_desc, twin.rtv.put())))
            {
               gd.vr_twins.erase(reinterpret_cast<uint64_t>(target.get()));
               return false;
            }
            twin.rtv_format = rtv_desc.Format;
            char line[160];
            snprintf(line, sizeof(line), "side-by-side twin created: game %ux%u -> ours %ux%u", target_desc.Width, target_desc.Height, twin_size.x, twin_size.y);
            VRDiagWrite(line);
         }
         twin_texture = twin.texture;
         twin_rtv = twin.rtv;
         gd.vr_twin_game_size = {target_desc.Width, target_desc.Height};
      }

      ID3D11ShaderResourceView* replacement = nullptr;
      if (gd.vr_eye_ready[eye] && gd.vr_eye_image[eye])
      {
         D3D11_SHADER_RESOURCE_VIEW_DESC game_desc;
         source_srv->GetDesc(&game_desc);
         if (!gd.vr_eye_image_srv[eye] || gd.vr_eye_image_srv_format[eye] != game_desc.Format)
         {
            gd.vr_eye_image_srv[eye].reset();
            D3D11_SHADER_RESOURCE_VIEW_DESC view_desc = {};
            view_desc.Format = game_desc.Format;
            view_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            view_desc.Texture2D.MipLevels = 1;
            if (SUCCEEDED(native_device->CreateShaderResourceView(gd.vr_eye_image[eye].get(), &view_desc, gd.vr_eye_image_srv[eye].put())))
               gd.vr_eye_image_srv_format[eye] = game_desc.Format;
         }
         replacement = gd.vr_eye_image_srv[eye].get();
      }

      // The game's own composition first
      (*original_draw)();
      {
         DrawStateStack<DrawStateStackType::SimpleGraphics> graphics_state;
         graphics_state.Cache(context, device_data.uav_max_count);
         if (replacement)
            context->PSSetShaderResources(0, 1, &replacement);
         ID3D11RenderTargetView* target_view = twin_rtv.get();
         context->OMSetRenderTargets(1, &target_view, nullptr);
         SetViewportFullscreen(context, twin_size);
         const D3D11_RECT scissor = {0, 0, LONG(twin_size.x), LONG(twin_size.y)};
         context->RSSetScissorRects(1, &scissor);
         (*original_draw)();
         graphics_state.Restore(context);
      }
      bool complete = false;
      {
         const std::lock_guard lock(gd.vr_twins_mutex);
         const auto it = gd.vr_twins.find(reinterpret_cast<uint64_t>(target.get()));
         if (it != gd.vr_twins.end())
         {
            it->second.eyes_drawn |= uint8_t(1u << eye);
            complete = it->second.eyes_drawn == 3;
         }
      }
      if (complete)
      {
         const std::lock_guard lock(g_vr_submit_mutex);
         g_vr_submit_replacements[target.get()] = twin_texture;
      }
      gd.frame_stats.vr_compositions++;
      if (replacement)
         gd.frame_stats.vr_compositions_upscaled++;
      return true;
   }

   // The presentations (ship introductions): the game renders them mono into a "cinema" texture and projects it on the UI
   // cylinder into each eye image ("PS 9A5D520D": a full screen triangle, the cinema and the UI overlay sampled with
   // normalized coordinates from a ray/cylinder intersection, nothing tied to the render size). Without a TAA there is no
   // DLSS, but the projection is re-run at the target size into our eye image: the cinema (2 eyes wide) keeps more detail
   // than the eye render size shows of it. Any other draw into that eye image afterwards leaves the eye to the game's image.
   static constexpr uint32_t kVRCinemaPixelShader = 0x9A5D520D;
   static bool TryVRCinema(ID3D11Device* native_device, ID3D11DeviceContext* context, DeviceData& device_data, StarWarsSquadronsGameDeviceData& gd, uint32_t ps_hash, std::function<void()>* original_draw)
   {
      if (original_draw == nullptr || !*original_draw || !VRSubmitHookInstalled())
         return false;
      const uint32_t tw = gd.vr_target_w.load(), th = gd.vr_target_h.load();
      if (tw == 0 || th == 0)
         return false;
      ComPtr<ID3D11RenderTargetView> rtv;
      ComPtr<ID3D11DepthStencilView> dsv;
      context->OMGetRenderTargets(1, rtv.put(), dsv.put());
      if (!rtv)
         return false;
      ComPtr<ID3D11Resource> target;
      rtv->GetResource(target.put());
      int eye = -1;
      for (int i = 0; i < gd.vr_cinema_eyes; ++i)
      {
         if (gd.vr_game_eye_frame[i] && target.get() == gd.vr_game_eye_image[i].get())
            eye = i;
      }
      if (ps_hash != kVRCinemaPixelShader || dsv)
      {
         // Something else drawn over a cinema eye image: not re-runnable
         if (eye >= 0 && gd.vr_eye_ready[eye])
         {
            gd.vr_eye_ready[eye] = false;
            gd.vr_unknown_eye_draw_ps = ps_hash;
            gd.frame_stats.vr_ui_fallbacks++;
         }
         return false;
      }
      if (eye < 0)
      {
         if (gd.vr_cinema_eyes >= 2)
            return false;
         eye = gd.vr_cinema_eyes;
      }
      ComPtr<ID3D11Texture2D> target_texture;
      if (FAILED(target->QueryInterface(target_texture.put())))
         return false;
      D3D11_TEXTURE2D_DESC target_desc;
      target_texture->GetDesc(&target_desc);
      // An eye image below the target size, with its aspect ratio
      const float target_aspect = float(tw) / float(th);
      if (target_desc.Width >= tw || target_desc.Height >= th || target_desc.Height * 4 < th || target_desc.ArraySize != 1 || target_desc.SampleDesc.Count != 1 ||
          std::fabs(float(target_desc.Width) / float(target_desc.Height) - target_aspect) > 0.01f * target_aspect)
         return false;
      D3D11_RENDER_TARGET_VIEW_DESC rtv_desc;
      rtv->GetDesc(&rtv_desc);
      const uint2 out_size = {tw, th};
      if (!EnsureVREyeImage(native_device, gd, eye, target_desc.Format, rtv_desc.Format, out_size))
         return false;
      (*original_draw)();
      {
         DrawStateStack<DrawStateStackType::SimpleGraphics> graphics_state;
         graphics_state.Cache(context, device_data.uav_max_count);
         ID3D11RenderTargetView* target_view = gd.vr_eye_image_rtv[eye].get();
         context->OMSetRenderTargets(1, &target_view, nullptr);
         SetViewportFullscreen(context, out_size);
         const D3D11_RECT scissor = {0, 0, LONG(out_size.x), LONG(out_size.y)};
         context->RSSetScissorRects(1, &scissor);
         (*original_draw)();
         graphics_state.Restore(context);
      }
      if (eye == gd.vr_cinema_eyes)
         gd.vr_cinema_eyes++;
      gd.vr_game_eye_image[eye] = target;
      gd.vr_game_eye_frame[eye] = true;
      gd.vr_eye_ready[eye] = true;
      gd.frame_stats.vr_cinema_upscaled++;
      return true;
   }

   // The submit hook, once OpenVR is up, and again if no submit went through it for a few seconds in VR (the game restarted
   // OpenVR: the runtime's vtable may be a new one). Rate limited: ReShade logs every OpenVR interface query.
   static void UpdateVRSubmitHook(StarWarsSquadronsGameDeviceData& gd)
   {
      if (gd.vr_target_w.load() == 0)
         return;
      const uint64_t now = GetTickCount64();
      if (gd.vr_hook_check_tick != 0 && now - gd.vr_hook_check_tick < 3000)
         return;
      const uint32_t submits = g_vr_submits_seen.load();
      const bool check = !VRSubmitHookInstalled() || submits == gd.vr_hook_check_submits;
      gd.vr_hook_check_tick = now;
      gd.vr_hook_check_submits = submits;
      if (check && InstallVRSubmitHook() == 2)
      {
         gd.vr_hook_installs++;
         VRDiagWrite("OpenVR submit hook installed (IVRCompositor_026::Submit)");
      }
   }

   // The runtime's recommended eye size, queried once VR is up (ReShade logs every OpenVR interface query: not every frame)
   static void UpdateVRTarget(StarWarsSquadronsGameDeviceData& gd)
   {
      if (gd.vr_target_w.load() != 0)
         return;
      const uint64_t now = GetTickCount64();
      if (gd.vr_target_query_tick != 0 && now - gd.vr_target_query_tick < 5000)
         return;
      gd.vr_target_query_tick = now;
      uint32_t w = 0, h = 0;
      if (QueryVRRecommendedSize(w, h))
      {
         // x the VR resolution factor, within the texture limit (the side-by-side texture is twice an eye wide)
         const float factor = (std::min)({g_vr_resolution_factor, float(kMaxTextureSize / 2) / float(w), float(kMaxTextureSize) / float(h)});
         gd.vr_recommended_w = w;
         gd.vr_recommended_h = h;
         gd.vr_target_factor = (std::max)(factor, 1.0f);
         gd.vr_target_w = (std::min)(uint32_t(std::lround(w * gd.vr_target_factor)), kMaxTextureSize / 2);
         gd.vr_target_h = (std::min)(uint32_t(std::lround(h * gd.vr_target_factor)), kMaxTextureSize);
      }
   }

   static void LogDrawOrDispatch(ID3D11DeviceContext* context, reshade::api::shader_stage stages, const ShaderHashesList<OneShaderPerPipeline>& hashes)
   {
      const bool compute = (stages & reshade::api::shader_stage::compute) != 0;
      std::string line;
      char head[160];
      if (compute)
      {
         snprintf(head, sizeof(head), "%s CS %08X%s", context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE ? "I" : "D", hashes.compute_shaders[0],
            IsTAAResolveHash(hashes.compute_shaders[0]) ? " [TAA]" : "");
         line = head;
         ID3D11UnorderedAccessView* uavs[8] = {};
         context->CSGetUnorderedAccessViews(0, 8, uavs);
         ID3D11ShaderResourceView* srvs[16] = {};
         context->CSGetShaderResources(0, 16, srvs);
         AppendViews(line, "UAV", uavs, 8);
         AppendViews(line, "SRV", srvs, 16);
         for (auto* v : uavs)
            if (v) v->Release();
         for (auto* v : srvs)
            if (v) v->Release();
      }
      else
      {
         snprintf(head, sizeof(head), "%s VS %08X PS %08X", context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE ? "I" : "D", hashes.vertex_shaders[0], hashes.pixel_shaders[0]);
         line = head;
         ID3D11RenderTargetView* rtvs[8] = {};
         ID3D11DepthStencilView* dsv = nullptr;
         context->OMGetRenderTargets(8, rtvs, &dsv);
         ID3D11ShaderResourceView* srvs[16] = {};
         context->PSGetShaderResources(0, 16, srvs);
         D3D11_VIEWPORT viewport = {};
         UINT viewport_count = 1;
         context->RSGetViewports(&viewport_count, &viewport);
         char vp[64];
         if (viewport.TopLeftX != 0.f || viewport.TopLeftY != 0.f)
            snprintf(vp, sizeof(vp), " | VP %.0fx%.0f+%.0f,%.0f", viewport.Width, viewport.Height, viewport.TopLeftX, viewport.TopLeftY);
         else
            snprintf(vp, sizeof(vp), " | VP %.0fx%.0f", viewport.Width, viewport.Height);
         line += vp;
         AppendViews(line, "RT", rtvs, 8);
         if (dsv)
         {
            line += " | DS " + DescribeView(dsv);
            dsv->Release();
         }
         AppendViews(line, "SRV", srvs, 16);
         for (auto* v : rtvs)
            if (v) v->Release();
         for (auto* v : srvs)
            if (v) v->Release();
      }
      FrameLogLine(line);
   }

   // ---------------------------------------------------------------- frame log / VR diagnostics ----------------------------------------------------------------

   enum class PresentKind
   {
      Desktop,
      VRLeft,
      VRRight,
   };
   static const char* PresentKindName(PresentKind kind)
   {
      return kind == PresentKind::Desktop ? "desktop" : kind == PresentKind::VRLeft ? "VR left eye" : "VR right eye";
   }

   // Every present (the game's window and ReShade's per-eye VR submits) drives the capture. A capture spans one frame,
   // from a desktop present to the next one: the window presents once per frame in VR too (the VR presents in between
   // are marked in the log).
   static void UpdateFrameLog(PresentKind kind, bool vr)
   {
      const int state = g_frame_log_state.load();
      if (state == 0)
         return;
      const bool boundary = kind == PresentKind::Desktop;
      if (state == 2 && !boundary)
      {
         FrameLogLine(std::string("=== present: ") + PresentKindName(kind) + " ===");
         return;
      }
      if (!boundary)
         return;
      if (state == 1)
      {
         {
            const std::lock_guard lock(g_frame_log_mutex);
            g_frame_log.clear();
            g_frame_log_count = 0;
            g_frame_log_vr = vr;
         }
         FrameLogLine(std::string("=== capture starts after: ") + PresentKindName(kind) + " ===");
         g_frame_log_state = 2;
         return;
      }
      FrameLogLine(std::string("=== capture ends at: ") + PresentKindName(kind) + " ===");
      g_frame_log_state = 0;
      std::filesystem::path path;
      if (g_frame_log_vr)
      {
         SYSTEMTIME t;
         GetLocalTime(&t);
         wchar_t name[64];
         swprintf_s(name, L"SWS_FrameLog_VR_%02u%02u%02u.txt", t.wHour, t.wMinute, t.wSecond);
         path = GameFolderFile(name);
      }
      else
      {
         path = GameFolderFile(L"SWS_FrameLog.txt");
      }
      const std::lock_guard lock(g_frame_log_mutex);
      if (FILE* file = _wfopen(path.c_str(), L"wb"))
      {
         fwrite(g_frame_log.data(), 1, g_frame_log.size(), file);
         fclose(file);
         g_frame_log_last_path = path.string();
         if (g_frame_log_vr)
            VRDiagWrite("frame log written: " + path.filename().string());
      }
   }

   // Ctrl+Shift+L arms a frame capture (the overlay is hard to reach with a headset on)
   static void PollFrameLogHotkey()
   {
#if !DEVELOPMENT // development builds only (the panel's button stays)
      return;
#endif
      static bool was_down = false;
      const bool down = (GetAsyncKeyState(VK_CONTROL) & 0x8000) && (GetAsyncKeyState(VK_SHIFT) & 0x8000) && (GetAsyncKeyState('L') & 0x8000);
      if (down && !was_down && g_frame_log_state.load() == 0)
         g_frame_log_state = 1;
      was_down = down;
   }

#if SWS_WINDOW_PRESENT_HOOK
   // Ctrl+Shift+M toggles "skip mirror" (saved, as from the panel)
   static void PollSkipMirrorHotkey()
   {
      static bool was_down = false;
      const bool down = (GetAsyncKeyState(VK_CONTROL) & 0x8000) && (GetAsyncKeyState(VK_SHIFT) & 0x8000) && (GetAsyncKeyState('M') & 0x8000);
      if (down && !was_down)
         SetSkipMirror(!g_vr_skip_mirror.load(), kSkipMirrorHotkeyName);
      was_down = down;
   }

   static void SetSkipMirror(bool skip, const char* source)
   {
      g_vr_skip_mirror = skip;
      reshade::set_config_value(nullptr, NAME, "SWS_VRSkipMirror", skip);
      VRDiagWrite(std::string("skip mirror ") + (skip ? "on" : "off") + " (" + source + ")");
   }
#endif

   static StarWarsSquadronsGameDeviceData* GetGameDeviceData(reshade::api::device* device)
   {
      DeviceData* device_data = device ? device->get_private_data<DeviceData>() : nullptr;
      return (device_data && device_data->game) ? static_cast<StarWarsSquadronsGameDeviceData*>(device_data->game) : nullptr;
   }

   // ReShade's VR swapchain (no window): its back buffer is ReShade's side-by-side copy of the two submitted eye textures
   static void OnInitAnySwapchain(reshade::api::swapchain* swapchain, bool resize)
   {
      auto* gd = GetGameDeviceData(swapchain->get_device());
      if (!gd)
         return;
      if (swapchain->get_hwnd() != nullptr)
      {
         DescribeDesktopSwapchain(swapchain, *gd);
#if SWS_WINDOW_PRESENT_HOOK
         if (auto* native = reinterpret_cast<IDXGISwapChain*>(swapchain->get_native()))
            InstallWindowPresentHook(native);
#endif
         return;
      }
      const reshade::api::resource_desc desc = swapchain->get_device()->get_resource_desc(swapchain->get_back_buffer(0));
      char line[192];
      {
         const std::lock_guard lock(gd->vr_mutex);
         gd->vr_swapchain = reinterpret_cast<uint64_t>(swapchain);
         gd->vr_back_buffer_size = {desc.texture.width, desc.texture.height};
         gd->vr_back_buffer_format = uint32_t(desc.texture.format);
         if (gd->vr_init_tick == 0)
            gd->vr_init_tick = GetTickCount64();
         snprintf(line, sizeof(line), "VR swapchain init%s: side-by-side %ux%u format %u (eye %ux%u)", resize ? " (resize)" : "", desc.texture.width, desc.texture.height,
            unsigned(desc.texture.format), desc.texture.width / 2, desc.texture.height);
      }
      gd->vr_active = true;
      VRDiagWrite(line);
   }

   static void OnDestroyAnySwapchain(reshade::api::swapchain* swapchain, bool resize)
   {
      if (swapchain->get_hwnd() != nullptr)
      {
#if SWS_WINDOW_PRESENT_HOOK
         if (!resize && swapchain->get_native() == reinterpret_cast<uint64_t>(g_window_swapchain.load()))
            g_window_swapchain = nullptr;
#endif
         return;
      }
      auto* gd = GetGameDeviceData(swapchain->get_device());
      if (!gd)
         return;
      gd->vr_active = false;
      VRDiagWrite(resize ? "VR swapchain destroyed (resize)" : "VR swapchain destroyed");
   }

   // Writes the last window's summary (vr_mutex held)
   static void FlushVRWindow(StarWarsSquadronsGameDeviceData& gd, uint64_t now)
   {
      const double seconds = double(now - gd.vr_window_start_tick) / 1000.0;
      const double since_init = gd.vr_init_tick ? double(now - gd.vr_init_tick) / 1000.0 : 0.0;
      char head[192];
      snprintf(head, sizeof(head), "t=%.0fs per second: desktop presents %.1f, VR left %.1f, VR right %.1f, TAA resolves %.1f", since_init, gd.vr_window_desktop_presents / seconds,
         gd.vr_window_left_presents / seconds, gd.vr_window_right_presents / seconds, gd.vr_window_taa / seconds);
      std::string text = head;
      char mode[192];
      snprintf(mode, sizeof(mode), "\r\n      VR mode %s (eye %ux%u, camera distance %.4f), DLSS eye draws last frame %u, DLSS failures %u", gd.vr_mode ? "ON" : "off", gd.vr_eye_size.x, gd.vr_eye_size.y,
         gd.vr_camera_distance, gd.last_frame_stats.vr_eye_draws, gd.last_frame_stats.sr_failures);
      text += mode;
      {
         uint2 twin_game;
         size_t twin_count;
         {
            const std::lock_guard lock_twins(gd.vr_twins_mutex);
            twin_game = gd.vr_twin_game_size;
            twin_count = gd.vr_twins.size();
         }
         const auto& ls = gd.last_frame_stats;
         char up[512];
         snprintf(up, sizeof(up), "\r\n      VR target %ux%u (recommended %ux%u x %.2f), submit hook %s (installs %u, submits %u, ours %u), side-by-side twins %zu (game %ux%u); last frame: DLSS upscaled %u, post-TAA %u, tonemaps %u, UI %u (fallbacks %u, unknown PS %08X), cinema %u, compositions %u (with our eye image %u), incomplete %u",
            gd.vr_target_w.load(), gd.vr_target_h.load(), gd.vr_recommended_w, gd.vr_recommended_h, gd.vr_target_factor, VRSubmitHookInstalled() ? "on" : "off", gd.vr_hook_installs, g_vr_submits_seen.load(), g_vr_submits_replaced.load(),
            twin_count, twin_game.x, twin_game.y, ls.upscaled_draws, ls.post_taa_draws, ls.vr_eyes_upscaled, ls.vr_ui_upscaled, ls.vr_ui_fallbacks, gd.vr_unknown_eye_draw_ps, ls.vr_cinema_upscaled, ls.vr_compositions, ls.vr_compositions_upscaled, ls.upscale_incomplete);
         text += up;
      }
      // Frame pacing: the window's Present (a mirror in VR) blocking means it waits for the monitor
      if (gd.present_block_count > 0 && gd.frame_interval_count > 0)
      {
         char pacing[384];
         snprintf(pacing, sizeof(pacing), "\r\n      frame interval %.2f ms avg (%.2f max), desktop Present call %.2f ms avg (%.2f max); %s", gd.frame_interval_ms_sum / gd.frame_interval_count, gd.frame_interval_ms_max,
            gd.present_block_ms_sum / gd.present_block_count, gd.present_block_ms_max, gd.desktop_swapchain_info.c_str());
         text += pacing;
      }
#if SWS_WINDOW_PRESENT_HOOK
      // How the game presents its window (DXGI's own Present, below ReShade): in VR this window, and before it in flat
      {
         std::string line = "\r\n      window Present (DXGI hook ";
         {
            const std::lock_guard lock_hook(g_window_present_hook_mutex);
            line += !g_window_present_hook_tried ? "not installed" : g_window_present_hook_ok ? (g_window_present1_hook_ok ? "Present+Present1" : "Present only") : "FAILED";
         }
         line += std::string(", skip mirror ") + (g_vr_skip_mirror.load() ? "on" : "off") + ")";
         const std::lock_guard lock_stats(g_window_present_stats_mutex);
         line += " VR: " + DescribeWindowPresentStats(g_window_present_stats[1], seconds);
         if (g_window_present_stats[0].calls > 0)
            line += "\r\n      window Present flat (since the last window): " + DescribeWindowPresentStats(g_window_present_stats[0], 0.0);
         if (g_other_swapchain_presents > 0)
            line += "\r\n      other DXGI swapchains presented: " + std::to_string(g_other_swapchain_presents);
         g_window_present_stats[0] = {};
         g_window_present_stats[1] = {};
         g_other_swapchain_presents = 0;
         text += line;
      }
#endif
      gd.present_block_ms_sum = gd.present_block_ms_max = 0.0;
      gd.frame_interval_ms_sum = gd.frame_interval_ms_max = 0.0;
      gd.present_block_count = gd.frame_interval_count = 0;
      // The whole frame's GPU time over this window (first draw/dispatch to the present)
      if (gd.gpu_frame_window_count > 0)
      {
         char part[128];
         snprintf(part, sizeof(part), "\r\n      GPU frame %.2f ms avg, %.2f ms max (first draw to present)", gd.gpu_frame_ms_window_sum / float(gd.gpu_frame_window_count), gd.gpu_frame_ms_window_max);
         text += part;
         gd.gpu_frame_ms_window_sum = 0.f;
         gd.gpu_frame_ms_window_max = 0.f;
         gd.gpu_frame_window_count = 0;
      }
      // The DLSS GPU time over this window (per eye)
      for (int slot = 0; slot < 2; ++slot)
      {
         if (gd.dlss_gpu_window_count[slot] == 0)
            continue;
         char part[128];
         snprintf(part, sizeof(part), "%s eye %d: DLSS GPU %.2f ms avg, %.2f ms max", slot == 0 ? "\r\n     " : ",", slot + 1, gd.dlss_gpu_ms_window_sum[slot] / float(gd.dlss_gpu_window_count[slot]),
            gd.dlss_gpu_ms_window_max[slot]);
         text += part;
         gd.dlss_gpu_ms_window_sum[slot] = 0.f;
         gd.dlss_gpu_ms_window_max[slot] = 0.f;
         gd.dlss_gpu_window_count[slot] = 0;
      }
      for (int i = 0; i < gd.vr_taa_sig_count; ++i)
      {
         const auto& sig = gd.vr_taa_sigs[i];
         char part[320];
         snprintf(part, sizeof(part), "\r\n      TAA[%d] x%.1f/s: area %ux%u, color %ux%u arr%u slice %d, out %ux%u @%04X, camera (%.4f, %.4f, %.4f), jitter %s(%+.3f, %+.3f) px", i, sig.count / seconds, sig.cb_w,
            sig.cb_h, sig.tex_w, sig.tex_h, sig.tex_array, sig.color_slice, sig.out_w, sig.out_h, unsigned((sig.out_id >> 4) & 0xFFFF), sig.eye[0], sig.eye[1], sig.eye[2], sig.jitter_ok ? "" : "FAILED ", sig.jx, sig.jy);
         text += part;
      }
      // Distance between the first two views' cameras: about the IPD (in the game's units) if they are the two eyes
      if (gd.vr_taa_sig_count >= 2)
      {
         const float* a = gd.vr_taa_sigs[0].eye;
         const float* b = gd.vr_taa_sigs[1].eye;
         char part[96];
         snprintf(part, sizeof(part), "\r\n      camera distance TAA[0]-TAA[1]: %.4f", std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])));
         text += part;
      }
      gd.vr_last_summary = text;
      gd.vr_taa_sig_count = 0;
      gd.vr_window_taa = 0;
      gd.vr_window_desktop_presents = gd.vr_window_left_presents = gd.vr_window_right_presents = 0;
      gd.vr_window_start_tick = now;
      // About 10 minutes of 2 second windows
      if (gd.vr_diag_lines++ < 300)
         VRDiagWrite(text);
   }

   // After the real Present returned (desktop window): the time spent inside it
   static void OnFinishPresent(reshade::api::command_queue* queue, reshade::api::swapchain* swapchain)
   {
      if (swapchain->get_hwnd() == nullptr)
         return;
      auto* gd = GetGameDeviceData(swapchain->get_device());
      if (!gd || gd->present_start.QuadPart == 0)
         return;
      LARGE_INTEGER now, frequency;
      QueryPerformanceCounter(&now);
      QueryPerformanceFrequency(&frequency);
      const double blocked = double(now.QuadPart - gd->present_start.QuadPart) * 1000.0 / double(frequency.QuadPart);
      gd->present_start.QuadPart = 0;
      const std::lock_guard lock(gd->vr_mutex);
      gd->present_block_ms_sum += blocked;
      gd->present_block_ms_max = (std::max)(gd->present_block_ms_max, blocked);
      gd->present_block_count++;
   }

   // The game's window swapchain: its DXGI description and its monitor's refresh rate (frame pacing diagnostics)
   static void DescribeDesktopSwapchain(reshade::api::swapchain* swapchain, StarWarsSquadronsGameDeviceData& gd)
   {
      auto* native = reinterpret_cast<IDXGISwapChain*>(swapchain->get_native());
      DXGI_SWAP_CHAIN_DESC desc = {};
      if (!native || FAILED(native->GetDesc(&desc)))
         return;
      BOOL fullscreen = FALSE;
      native->GetFullscreenState(&fullscreen, nullptr);
      DEVMODEW mode = {};
      mode.dmSize = sizeof(mode);
      MONITORINFOEXW monitor = {};
      monitor.cbSize = sizeof(monitor);
      DWORD monitor_hz = 0;
      if (GetMonitorInfoW(MonitorFromWindow(desc.OutputWindow, MONITOR_DEFAULTTONEAREST), &monitor) && EnumDisplaySettingsW(monitor.szDevice, ENUM_CURRENT_SETTINGS, &mode))
         monitor_hz = mode.dmDisplayFrequency;
      UINT max_latency = 0;
      if (ComPtr<IDXGIDevice1> dxgi_device; SUCCEEDED(reinterpret_cast<ID3D11Device*>(swapchain->get_device()->get_native())->QueryInterface(dxgi_device.put())))
         dxgi_device->GetMaximumFrameLatency(&max_latency);
      char text[256];
      snprintf(text, sizeof(text), "desktop swapchain %ux%u format %u, %u buffers, swap effect %d, flags 0x%X, %s, max frame latency %u; monitor %u Hz", desc.BufferDesc.Width, desc.BufferDesc.Height,
         unsigned(desc.BufferDesc.Format), desc.BufferCount, int(desc.SwapEffect), desc.Flags, fullscreen ? "exclusive fullscreen" : "windowed", max_latency, unsigned(monitor_hz));
      const std::lock_guard lock(gd.vr_mutex);
      gd.desktop_swapchain_info = text;
   }

   static void OnAnyPresent(reshade::api::command_queue* queue, reshade::api::swapchain* swapchain, const reshade::api::rect* source_rect, const reshade::api::rect* dest_rect, uint32_t dirty_rect_count, const reshade::api::rect* dirty_rects)
   {
      auto* gd = GetGameDeviceData(swapchain->get_device());
      if (!gd)
         return;
      const bool is_vr = swapchain->get_hwnd() == nullptr;
      // ReShade presents the VR swapchain once per eye, with that eye's half of the side-by-side texture as the rect
      const PresentKind kind = !is_vr ? PresentKind::Desktop : (dest_rect && dest_rect->left > 0) ? PresentKind::VRRight : PresentKind::VRLeft;
      const bool vr = gd->vr_active.load() || gd->vr_mode;

      if (kind == PresentKind::Desktop)
      {
         LARGE_INTEGER now;
         QueryPerformanceCounter(&now);
         if (gd->last_present_start.QuadPart != 0)
         {
            LARGE_INTEGER frequency;
            QueryPerformanceFrequency(&frequency);
            const double interval = double(now.QuadPart - gd->last_present_start.QuadPart) * 1000.0 / double(frequency.QuadPart);
            const std::lock_guard lock(gd->vr_mutex);
            gd->frame_interval_ms_sum += interval;
            gd->frame_interval_ms_max = (std::max)(gd->frame_interval_ms_max, interval);
            gd->frame_interval_count++;
         }
         gd->last_present_start = now;
         gd->present_start = now;
#if SWS_WINDOW_PRESENT_HOOK
         g_window_present_vr = vr; // the test mode only touches the window's Present in VR
#endif
      }

      PollFrameLogHotkey();
#if SWS_WINDOW_PRESENT_HOOK
      PollSkipMirrorHotkey();
#endif
      if (vr)
      {
         const uint64_t now = GetTickCount64();
         {
            const std::lock_guard lock(gd->vr_mutex);
            if (gd->vr_window_start_tick == 0)
               gd->vr_window_start_tick = now;
            if (kind == PresentKind::Desktop)
               gd->vr_window_desktop_presents++;
            else if (kind == PresentKind::VRLeft)
               gd->vr_window_left_presents++;
            else
               gd->vr_window_right_presents++;
            if (gd->vr_init_tick == 0)
               gd->vr_init_tick = now;
            if (now - gd->vr_window_start_tick >= 2000)
               FlushVRWindow(*gd, now);
         }
      }
      UpdateFrameLog(kind, vr);
   }

   // A TAA resolve while VR is active: recorded for the diagnostics, then left to the game
   static void RecordVRTaaResolve(ID3D11DeviceContext* context, StarWarsSquadronsGameDeviceData& gd)
   {
      StarWarsSquadronsGameDeviceData::VRTaaSig sig;
      ComPtr<ID3D11ShaderResourceView> srv_color;
      context->CSGetShaderResources(3, 1, srv_color.put());
      ComPtr<ID3D11UnorderedAccessView> uav_resolved;
      context->CSGetUnorderedAccessViews(3, 1, uav_resolved.put());
      if (srv_color)
      {
         ComPtr<ID3D11Resource> resource;
         srv_color->GetResource(resource.put());
         ComPtr<ID3D11Texture2D> texture;
         if (resource && SUCCEEDED(resource->QueryInterface(texture.put())))
         {
            D3D11_TEXTURE2D_DESC desc;
            texture->GetDesc(&desc);
            sig.tex_w = desc.Width;
            sig.tex_h = desc.Height;
            sig.tex_array = desc.ArraySize;
         }
         D3D11_SHADER_RESOURCE_VIEW_DESC view_desc;
         srv_color->GetDesc(&view_desc);
         if (view_desc.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2DARRAY)
            sig.color_slice = int(view_desc.Texture2DArray.FirstArraySlice);
      }
      if (uav_resolved)
      {
         ComPtr<ID3D11Resource> resource;
         uav_resolved->GetResource(resource.put());
         sig.out_id = reinterpret_cast<uint64_t>(resource.get());
         ComPtr<ID3D11Texture2D> texture;
         if (resource && SUCCEEDED(resource->QueryInterface(texture.put())))
         {
            D3D11_TEXTURE2D_DESC desc;
            texture->GetDesc(&desc);
            sig.out_w = desc.Width;
            sig.out_h = desc.Height;
         }
      }
      // The constants (immediate context only: the CB shadows are read through it)
      uint8_t cb_data[kTaaCbSize];
      if (context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE && ReadTaaConstants(context, gd, cb_data))
      {
         memcpy(&sig.cb_w, cb_data + kTaaCbWidthOffset, 4);
         memcpy(&sig.cb_h, cb_data + kTaaCbWidthOffset + 4, 4);
         const float* inv_j = reinterpret_cast<const float*>(cb_data + kTaaCbInvJitteredVPOffset);
         const float* inv_u = reinterpret_cast<const float*>(cb_data + kTaaCbInvUnjitteredVPOffset);
         float jx = 0.f, jy = 0.f;
         int layout = -1;
         double errors[2];
         if (sig.cb_w > 0 && sig.cb_h > 0 && ComputeJitterNDCAutoLayout(inv_j, inv_u, sig.cb_w, sig.cb_h, jx, jy, layout, errors))
         {
            sig.jitter_ok = true;
            sig.jx = (g_jitter_flip_x ? 1.f : -1.f) * jx * 0.5f * float(sig.cb_w);
            sig.jy = (g_jitter_flip_y ? 1.f : -1.f) * jy * 0.5f * float(sig.cb_h);
         }
         CameraPosition(inv_u, (layout >= 0 ? layout : (std::max)(gd.jitter_layout, 0)) == 1, sig.eye);
      }
      if (g_frame_log_state.load(std::memory_order_relaxed) == 2)
      {
         char line[256];
         snprintf(line, sizeof(line), "    TAA area %ux%u, camera (%.4f, %.4f, %.4f), jitter %s(%+.3f, %+.3f) px", sig.cb_w, sig.cb_h, sig.eye[0], sig.eye[1], sig.eye[2], sig.jitter_ok ? "" : "FAILED ", sig.jx, sig.jy);
         FrameLogLine(line);
      }

      const std::lock_guard lock(gd.vr_mutex);
      gd.vr_window_taa++;
      for (int i = 0; i < gd.vr_taa_sig_count; ++i)
      {
         auto& known = gd.vr_taa_sigs[i];
         if (known.cb_w == sig.cb_w && known.cb_h == sig.cb_h && known.tex_w == sig.tex_w && known.tex_h == sig.tex_h && known.color_slice == sig.color_slice && known.out_id == sig.out_id)
         {
            sig.count = known.count + 1;
            known = sig;
            return;
         }
      }
      if (gd.vr_taa_sig_count < StarWarsSquadronsGameDeviceData::kMaxVRTaaSigs)
      {
         sig.count = 1;
         gd.vr_taa_sigs[gd.vr_taa_sig_count++] = sig;
      }
   }

   // Copies, for the frame log (the eye textures may be filled by copies rather than draws)
   static void LogCopy(const char* what, reshade::api::command_list* cmd_list, reshade::api::resource source, reshade::api::resource dest)
   {
      auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
      const bool immediate = context && context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE;
      FrameLogLine(std::string(immediate ? "I " : "D ") + what + " " + DescribeResource(reinterpret_cast<ID3D11Resource*>(source.handle)) + " -> " +
                   DescribeResource(reinterpret_cast<ID3D11Resource*>(dest.handle)));
   }
   static bool OnLogCopyResource(reshade::api::command_list* cmd_list, reshade::api::resource source, reshade::api::resource dest)
   {
      if (g_frame_log_state.load(std::memory_order_relaxed) == 2)
         LogCopy("COPY", cmd_list, source, dest);
      return false;
   }
   static bool OnLogCopyTextureRegion(reshade::api::command_list* cmd_list, reshade::api::resource source, uint32_t source_subresource, const reshade::api::subresource_box* source_box, reshade::api::resource dest,
      uint32_t dest_subresource, const reshade::api::subresource_box* dest_box, reshade::api::filter_mode filter)
   {
      if (g_frame_log_state.load(std::memory_order_relaxed) == 2)
      {
         char what[96];
         if (source_box)
            snprintf(what, sizeof(what), "COPY REGION sub %u->%u box %u,%u-%u,%u", source_subresource, dest_subresource, source_box->left, source_box->top, source_box->right, source_box->bottom);
         else
            snprintf(what, sizeof(what), "COPY REGION sub %u->%u", source_subresource, dest_subresource);
         LogCopy(what, cmd_list, source, dest);
      }
      return false;
   }
   static bool OnLogResolveTextureRegion(reshade::api::command_list* cmd_list, reshade::api::resource source, uint32_t source_subresource, const reshade::api::subresource_box* source_box, reshade::api::resource dest,
      uint32_t dest_subresource, uint32_t dest_x, uint32_t dest_y, uint32_t dest_z, reshade::api::format format)
   {
      if (g_frame_log_state.load(std::memory_order_relaxed) == 2)
         LogCopy("RESOLVE (MSAA)", cmd_list, source, dest);
      return false;
   }

   static void DrawSettingCheckbox(const char* label, const char* key, bool& value, bool default_value, const char* tooltip)
   {
      if (ImGui::Checkbox(label, &value))
         reshade::set_config_value(nullptr, NAME, key, value);
      if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
         ImGui::SetTooltip("%s", tooltip);
      DrawResetButton(value, default_value, key);
   }

public:
   void OnInit(bool async) override
   {
      luma_settings_cbuffer_index = 13;
      luma_data_cbuffer_index = 12;

      native_shaders_definitions.emplace(CompileTimeStringHash("SWS SR Output Copy CS"),
         ShaderDefinition{"Luma_SWS_CopyColor", reshade::api::pipeline_subobject_type::compute_shader});
      native_shaders_definitions.emplace(CompileTimeStringHash("SWS Compose Upscaled CS"),
         ShaderDefinition{"Luma_SWS_ComposeUpscaled", reshade::api::pipeline_subobject_type::compute_shader});
      native_shaders_definitions.emplace(CompileTimeStringHash("SWS Final Composite CS"),
         ShaderDefinition{"Luma_SWS_FinalComposite", reshade::api::pipeline_subobject_type::compute_shader});
      native_shaders_definitions.emplace(CompileTimeStringHash("SWS Final Composite PS"),
         ShaderDefinition{"Luma_SWS_FinalComposite", reshade::api::pipeline_subobject_type::pixel_shader, nullptr, "main_ps"});

      reshade::register_event<reshade::addon_event::init_pipeline>(OnInitPipeline);
      reshade::register_event<reshade::addon_event::map_buffer_region>(OnMapBufferRegion);
      reshade::register_event<reshade::addon_event::unmap_buffer_region>(OnUnmapBufferRegion);
      reshade::register_event<reshade::addon_event::destroy_resource>(OnDestroyResource);
      // VR diagnostics and the frame log (every present, including ReShade's VR swapchain, which Core ignores)
      reshade::register_event<reshade::addon_event::init_swapchain>(OnInitAnySwapchain);
      reshade::register_event<reshade::addon_event::destroy_swapchain>(OnDestroyAnySwapchain);
      reshade::register_event<reshade::addon_event::present>(OnAnyPresent);
      reshade::register_event<reshade::addon_event::finish_present>(OnFinishPresent);
      reshade::register_event<reshade::addon_event::copy_resource>(OnLogCopyResource);
      reshade::register_event<reshade::addon_event::copy_texture_region>(OnLogCopyTextureRegion);
      reshade::register_event<reshade::addon_event::resolve_texture_region>(OnLogResolveTextureRegion);
   }

   void OnCreateDevice(ID3D11Device* native_device, DeviceData& device_data) override
   {
      device_data.game = new StarWarsSquadronsGameDeviceData;
   }

   void OnDestroyDeviceData(DeviceData& device_data) override
   {
      // Before Core deinitializes the SR implementations: the second eye's view shares their runtime
      if (device_data.game)
         DestroyVRView(GetGameDeviceData(device_data));
      ClearVRSubmitReplacements(); // they reference this device's textures
      delete static_cast<StarWarsSquadronsGameDeviceData*>(device_data.game);
      device_data.game = nullptr;
   }

   DrawOrDispatchOverrideType OnDrawOrDispatch(ID3D11Device* native_device, ID3D11DeviceContext* native_device_context, CommandListData& cmd_list_data, DeviceData& device_data, reshade::api::shader_stage stages, const ShaderHashesList<OneShaderPerPipeline>& original_shader_hashes, bool is_custom_pass, bool& updated_cbuffers, std::function<void()>* original_draw_dispatch_func) override
   {
      if (!is_custom_pass && g_frame_log_state.load(std::memory_order_relaxed) == 2)
         LogDrawOrDispatch(native_device_context, stages, original_shader_hashes);

      if (is_custom_pass)
         return DrawOrDispatchOverrideType::None;
      auto& gd = GetGameDeviceData(device_data);

      if (!gd.gpu_frame_timer_armed && native_device_context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE)
         GpuTimerFrameStart(native_device, native_device_context, gd);

      // A pending post-TAA snapshot is taken before anything but another draw into the same scene
      if (gd.post_copy_pending && native_device_context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE)
      {
         bool another_post_draw = false;
         if ((stages & reshade::api::shader_stage::pixel) != 0)
         {
            ComPtr<ID3D11RenderTargetView> rtv;
            native_device_context->OMGetRenderTargets(1, rtv.put(), nullptr);
            if (rtv)
            {
               ComPtr<ID3D11Resource> target;
               rtv->GetResource(target.put());
               another_post_draw = target.get() == gd.post_copy_source.get();
            }
         }
         if (!another_post_draw)
            FlushPostCopy(native_device_context, gd);
      }

      // VR upscaling: the side-by-side composition (also into our twin texture), the current eye's chain after its TAA, or
      // the presentations' cinema projection
      if ((stages & reshade::api::shader_stage::pixel) != 0 && native_device_context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE)
      {
         if (TryVRComposition(native_device, native_device_context, device_data, gd, original_draw_dispatch_func))
            return DrawOrDispatchOverrideType::Replaced;
         if (gd.vr_up_eye < 0)
         {
            const uint32_t ps_hash = original_shader_hashes.pixel_shaders[0];
            if ((ps_hash == kVRCinemaPixelShader || gd.vr_cinema_eyes > 0) && TryVRCinema(native_device, native_device_context, device_data, gd, ps_hash, original_draw_dispatch_func))
               return DrawOrDispatchOverrideType::Replaced;
         }
         else
         {
            if (!gd.vr_up_tonemapped)
            {
               if (TryVRPostPass(native_device_context, gd, original_draw_dispatch_func))
                  return DrawOrDispatchOverrideType::Replaced;
               if (TryVRUpscaleTonemap(native_device, native_device_context, device_data, gd, original_draw_dispatch_func))
                  return DrawOrDispatchOverrideType::Replaced;
            }
            else if (TryVRUpscaleUI(native_device, native_device_context, device_data, gd, original_shader_hashes.pixel_shaders[0], original_draw_dispatch_func))
            {
               return DrawOrDispatchOverrideType::Replaced;
            }
         }
      }

      // Upscaling: after DLSS ran this frame, redirect the tonemap and the final pass to the output resolution image
      if (gd.upscaling_frame && native_device_context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE)
      {
         if ((stages & reshade::api::shader_stage::pixel) != 0 && !gd.tonemap_upscaled && original_draw_dispatch_func && *original_draw_dispatch_func && gd.post_draws_copy)
         {
            // A post-TAA draw into the scene (lens flares / glow sprites): snapshot the scene right after it
            ComPtr<ID3D11RenderTargetView> rtv;
            native_device_context->OMGetRenderTargets(1, rtv.put(), nullptr);
            if (rtv)
            {
               ComPtr<ID3D11Resource> target;
               rtv->GetResource(target.put());
               if (target.get() == gd.scene_texture.get())
               {
                  (*original_draw_dispatch_func)();
                  MarkPostCopy(gd, target.get());
                  gd.post_draws_count++;
                  gd.frame_stats.post_taa_draws++;
                  return DrawOrDispatchOverrideType::Replaced;
               }
            }
         }
         if ((stages & reshade::api::shader_stage::pixel) != 0 && !gd.tonemap_upscaled)
         {
            if (TryUpscaleTonemap(native_device, native_device_context, device_data, gd, original_draw_dispatch_func))
               return DrawOrDispatchOverrideType::Replaced;
         }
         else if ((stages & reshade::api::shader_stage::pixel) != 0 && gd.tonemap_upscaled && !gd.final_upscaled)
         {
            if (TryReplaceFinal(native_device_context, device_data, gd, original_shader_hashes.pixel_shaders[0], original_draw_dispatch_func, true))
               return DrawOrDispatchOverrideType::Replaced;
         }
         else if ((stages & reshade::api::shader_stage::compute) != 0 && gd.tonemap_upscaled && !gd.final_upscaled)
         {
            if (TryReplaceFinal(native_device_context, device_data, gd, original_shader_hashes.compute_shaders[0], original_draw_dispatch_func))
               return DrawOrDispatchOverrideType::Replaced;
         }
      }
      // Supersampling in place: find the game's tonemap target, then downsample it in the final pass
      else if (gd.downsample_frame && native_device_context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE)
      {
         if ((stages & reshade::api::shader_stage::pixel) != 0 && !gd.tonemap_upscaled)
            TrackTonemap(native_device_context, gd);
         else if ((stages & reshade::api::shader_stage::pixel) != 0 && gd.tonemap_upscaled && !gd.final_upscaled)
         {
            if (TryReplaceFinal(native_device_context, device_data, gd, original_shader_hashes.pixel_shaders[0], original_draw_dispatch_func, true))
               return DrawOrDispatchOverrideType::Replaced;
         }
         else if ((stages & reshade::api::shader_stage::compute) != 0 && gd.tonemap_upscaled && !gd.final_upscaled)
         {
            if (TryReplaceFinal(native_device_context, device_data, gd, original_shader_hashes.compute_shaders[0], original_draw_dispatch_func))
               return DrawOrDispatchOverrideType::Replaced;
         }
      }

      if ((stages & reshade::api::shader_stage::compute) == 0)
         return DrawOrDispatchOverrideType::None;
      const uint32_t compute_hash = original_shader_hashes.compute_shaders[0];
      if (!IsTAAResolveHash(compute_hash))
         return DrawOrDispatchOverrideType::None;

      device_data.taa_detected = true;
      gd.frame_stats.taa_resolves++;
      if (native_device_context->GetType() != D3D11_DEVICE_CONTEXT_IMMEDIATE)
      {
         gd.frame_stats.taa_deferred++;
         return DrawOrDispatchOverrideType::None; // SR can't run on a deferred context: native TAA
      }
      const int vr_eye = ClassifyTaaResolve(native_device_context, gd);
      if (vr_eye >= 0)
         gd.frame_stats.taa_vr++;
      if (gd.vr_mode || gd.vr_active.load(std::memory_order_relaxed))
         RecordVRTaaResolve(native_device_context, gd);
      // In VR mode only the eyes are replaced (anything else keeps the native TAA)
      if (gd.vr_mode && vr_eye < 0)
         return DrawOrDispatchOverrideType::None;
      // DLSS switched off for this target (flat screen or VR) in the configurator: native TAA
      if (vr_eye >= 0 ? g_vr_dlss_off : g_flat_dlss_off)
         return DrawOrDispatchOverrideType::None;
      return ReplaceTAAResolve(native_device, native_device_context, device_data, gd, original_draw_dispatch_func, vr_eye);
   }

   void OnPresent(ID3D11Device* native_device, DeviceData& device_data) override
   {
      auto& gd = GetGameDeviceData(device_data);
      // The upscaler's history restarts after any frame it didn't draw (menus, loading, just enabled)
      device_data.force_reset_sr = !device_data.has_drawn_sr;
      device_data.has_drawn_sr = false;
      gd.sr_active = device_data.sr_type != SR::Type::None && !device_data.sr_suppressed;
      UpdateVRMode(gd);
      {
         ComPtr<ID3D11DeviceContext> immediate_context;
         native_device->GetImmediateContext(immediate_context.put());
         if (immediate_context)
            FlushPostCopy(immediate_context.get(), gd);
      }
      // VR upscaling: the eyes start over next frame; the target size is known once OpenVR is up
      if (gd.vr_up_eye >= 0 && !gd.vr_up_tonemapped)
         gd.frame_stats.upscale_incomplete++;
      gd.vr_up_eye = -1;
      gd.vr_up_tonemapped = false;
      gd.vr_up_dlss_srv = nullptr;
      gd.vr_eye_ready[0] = gd.vr_eye_ready[1] = false;
      gd.vr_game_eye_frame[0] = gd.vr_game_eye_frame[1] = false;
      gd.vr_cinema_eyes = 0;
      // The desktop present comes after both submits: next frame's composition fills the twins again
      ClearVRSubmitReplacements();
      {
         const std::lock_guard lock(gd.vr_twins_mutex);
         for (auto& [handle, twin] : gd.vr_twins)
            twin.eyes_drawn = 0;
      }
      if (gd.vr_mode)
      {
         UpdateVRTarget(gd);
         UpdateVRSubmitHook(gd);
      }
      {
         ComPtr<ID3D11DeviceContext> immediate_context;
         native_device->GetImmediateContext(immediate_context.put());
         if (immediate_context)
            GpuTimerEndFrame(immediate_context.get(), gd);
      }
      if ((gd.upscaling_frame || gd.downsample_frame) && !gd.final_upscaled)
         gd.frame_stats.upscale_incomplete++;
      gd.upscaling_frame = false;
      gd.downsample_frame = false;
      gd.tonemap_upscaled = false;
      gd.final_upscaled = false;
      gd.scene_texture.reset();
      gd.tonemap_target.reset();
      gd.last_frame_stats = gd.frame_stats;
      gd.frame_stats = {};

      // Texture mip LOD bias, picked up by the game's (anisotropic) samplers as they are bound. Vanilla (0) without DLSS.
      const bool sr_drawing = gd.sr_active && gd.last_frame_stats.sr_draws > 0;
      const float render_height = (std::max)(device_data.render_resolution.y, 1.f);
      // DLSS's output, not the display: with supersampling it is larger
      const float output_height = (std::max)(float(gd.last_dlss_output_size.y), 1.f);
      const float mip_lod_bias = sr_drawing ? (std::log2(render_height / (std::max)(render_height, output_height)) + g_lod_bias) : 0.f;
      gd.last_mip_lod_bias = mip_lod_bias;
      if (!custom_texture_mip_lod_bias_offset && device_data.texture_mip_lod_bias_offset != mip_lod_bias)
      {
         const std::unique_lock lock(s_mutex_samplers);
         device_data.texture_mip_lod_bias_offset = mip_lod_bias;
      }
   }

   void CleanExtraSRResources(DeviceData& device_data) override
   {
      auto& gd = GetGameDeviceData(device_data);
      gd.sr_output_srv.reset();
      DestroyVRView(gd);
   }

   void LoadConfigs() override
   {
      reshade::get_config_value(nullptr, NAME, "SWS_MVFlipX", g_mv_flip_x);
      reshade::get_config_value(nullptr, NAME, "SWS_MVFlipY", g_mv_flip_y);
      reshade::get_config_value(nullptr, NAME, "SWS_JitterFlipX", g_jitter_flip_x);
      reshade::get_config_value(nullptr, NAME, "SWS_JitterFlipY", g_jitter_flip_y);
      reshade::get_config_value(nullptr, NAME, "SWS_MVJittered", g_mv_jittered);
      reshade::get_config_value(nullptr, NAME, "SWS_AutoExposure", g_auto_exposure);
      reshade::get_config_value(nullptr, NAME, "SWS_Sharpness", g_sharpness);
      reshade::get_config_value(nullptr, NAME, "SWS_LodBias", g_lod_bias);
      g_lod_bias = std::clamp(g_lod_bias, -2.f, 0.f);
      g_sharpness = std::clamp(g_sharpness, 0.f, kMaxSharpness);
      reshade::get_config_value(nullptr, NAME, "SWS_DebugOverlay", g_debug_overlay);
      reshade::get_config_value(nullptr, NAME, "SWS_SuperSampling", g_super_sampling);
      g_super_sampling = RoundSuperSampling(g_super_sampling);
      reshade::get_config_value(nullptr, NAME, "SWS_VRResolutionFactor", g_vr_resolution_factor);
      g_vr_resolution_factor = RoundVRResolutionFactor(g_vr_resolution_factor);
      int flat_mode = 0, vr_mode = 0;
      reshade::get_config_value(nullptr, NAME, "SWS_QualityMode", flat_mode);
      reshade::get_config_value(nullptr, NAME, "SWS_VRQualityMode", vr_mode);
      g_flat_dlss_off = flat_mode == kQualityModeOff;
      g_vr_dlss_off = vr_mode == kQualityModeOff;
#if SWS_WINDOW_PRESENT_HOOK
      bool skip_mirror = false;
      reshade::get_config_value(nullptr, NAME, "SWS_VRSkipMirror", skip_mirror);
      g_vr_skip_mirror = skip_mirror;
#endif
   }

   void DrawImGuiSettings(DeviceData& device_data) override
   {
      auto& gd = GetGameDeviceData(device_data);
      const auto& s = gd.last_frame_stats;

      ImGui::NewLine();
      ImGui::Text("%s", kModDisplayName);
      const bool dlss_selected = device_data.sr_type == SR::Type::DLSS;
      if (gd.vr_mode && dlss_selected && s.vr_eye_draws >= 2 && s.vr_compositions_upscaled >= 2)
         ImGui::TextColored(ImVec4(0.3f, 1.f, 0.3f, 1.f), "Status: DLSS active in VR (upscaling per eye %ux%u -> %ux%u, %.0f%%)", gd.vr_eye_size.x, gd.vr_eye_size.y, gd.upscale_output_size.x, gd.upscale_output_size.y,
            100.f * float(gd.vr_eye_size.x) / float((std::max)(gd.upscale_output_size.x, 1u)));
      else if (gd.vr_mode && dlss_selected && s.vr_eye_draws >= 2 && s.upscaled_draws > 0)
         ImGui::TextColored(ImVec4(1.f, 0.4f, 0.4f, 1.f), "Status: DLSS upscaling in VR incomplete (tonemaps %u, UI %u, compositions %u/%u) - see diagnostics.", s.vr_eyes_upscaled, s.vr_ui_upscaled, s.vr_compositions_upscaled, s.vr_compositions);
      else if (gd.vr_mode && dlss_selected && s.vr_eye_draws >= 2)
         ImGui::TextColored(ImVec4(0.3f, 1.f, 0.3f, 1.f), "Status: DLSS active in VR (DLAA per eye, %ux%u)", gd.vr_eye_size.x, gd.vr_eye_size.y);
      else if (gd.vr_mode && dlss_selected)
         ImGui::TextColored(ImVec4(1.f, 0.4f, 0.4f, 1.f), "Status: VR detected (eye %ux%u), DLSS on %u of 2 eyes - see diagnostics.", gd.vr_eye_size.x, gd.vr_eye_size.y, s.vr_eye_draws);
      else if (gd.vr_mode)
         ImGui::TextColored(ImVec4(1.f, 0.7f, 0.2f, 1.f), "Status: VR detected (eye %ux%u) - native TAA (select DLSS in \"Super Resolution\" above).", gd.vr_eye_size.x, gd.vr_eye_size.y);
      else if (!device_data.taa_detected)
         ImGui::TextColored(ImVec4(1.f, 0.7f, 0.2f, 1.f), "Status: waiting for the game's TAA (set Anti-Aliasing to High/Low in the game options).");
      else if (!dlss_selected)
         ImGui::TextColored(ImVec4(1.f, 0.7f, 0.2f, 1.f), "Status: native TAA (select DLSS in \"Super Resolution\" above).");
      else if (gd.upscaling_unsupported)
         ImGui::TextColored(ImVec4(1.f, 0.7f, 0.2f, 1.f), "Status: native TAA - upscaling isn't supported with this output mode yet (final pass %08X).\nSet the game's Resolution Scale to 100%% to use DLAA.", gd.unsupported_final_hash);
      else if (s.upscaled_draws > 0 && s.finals_upscaled > 0)
      {
         const float ratio = float(gd.render_size.x) / float((std::max)(gd.upscale_output_size.x, 1u));
         const char* mode = (ratio >= 0.95f) ? "DLAA" : (std::fabs(ratio - 0.667f) < 0.03f) ? "Quality" : (std::fabs(ratio - 0.58f) < 0.03f) ? "Balanced" : (std::fabs(ratio - 0.5f) < 0.03f) ? "Performance" : (std::fabs(ratio - 0.333f) < 0.03f) ? "Ultra Performance" : "Custom";
         const uint32_t display_w = uint32_t(device_data.output_resolution.x), display_h = uint32_t(device_data.output_resolution.y);
         if (gd.upscale_output_size.x != display_w || gd.upscale_output_size.y != display_h)
            ImGui::TextColored(ImVec4(0.3f, 1.f, 0.3f, 1.f), "Status: DLSS active (%s %.0f%%: %ux%u -> %ux%u, supersampled to %ux%u)", mode, ratio * 100.f, gd.render_size.x, gd.render_size.y, gd.upscale_output_size.x,
               gd.upscale_output_size.y, display_w, display_h);
         else
            ImGui::TextColored(ImVec4(0.3f, 1.f, 0.3f, 1.f), "Status: DLSS active (%s %.0f%%: %ux%u -> %ux%u)", mode, ratio * 100.f, gd.render_size.x, gd.render_size.y, gd.upscale_output_size.x, gd.upscale_output_size.y);
      }
      else if (s.downsampled_draws > 0 && s.finals_downsampled > 0)
         ImGui::TextColored(ImVec4(0.3f, 1.f, 0.3f, 1.f), "Status: DLSS active (DLAA %ux%u, supersampled to %ux%u)", gd.render_size.x, gd.render_size.y, uint32_t(device_data.output_resolution.x), uint32_t(device_data.output_resolution.y));
      else if (s.upscaled_draws > 0)
         ImGui::TextColored(ImVec4(1.f, 0.4f, 0.4f, 1.f), "Status: DLSS upscaling incomplete (tonemap %u, final %u) - see diagnostics.", s.tonemaps_upscaled, s.finals_upscaled);
      else if (s.sr_draws > 0)
         ImGui::TextColored(ImVec4(0.3f, 1.f, 0.3f, 1.f), "Status: DLSS active (DLAA %ux%u)", gd.last_taa_size.x, gd.last_taa_size.y);
      else if (s.taa_size_mismatch > 0)
         ImGui::TextColored(ImVec4(1.f, 0.7f, 0.2f, 1.f), "Status: native TAA - unsupported render size %ux%u for a display of %ux%u.\nDisable Dynamic Resolution; set the game's Resolution Scale with the configurator.", gd.last_taa_size.x, gd.last_taa_size.y, uint32_t(device_data.output_resolution.x), uint32_t(device_data.output_resolution.y));
      else
         ImGui::TextColored(ImVec4(1.f, 0.4f, 0.4f, 1.f), "Status: DLSS selected but not running (see diagnostics).");

      if (ImGui::SliderFloat("Supersampling (flat screen only)", &g_super_sampling, 1.f, kMaxSuperSampling, "%.1fx"))
         g_super_sampling = RoundSuperSampling(g_super_sampling);
      if (ImGui::IsItemDeactivatedAfterEdit())
         reshade::set_config_value(nullptr, NAME, "SWS_SuperSampling", g_super_sampling);
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
         ImGui::SetTooltip("DLSS outputs at the display resolution x this factor, then the image is downsampled to the display.\n"
                           "Flat screen only: in VR, DLSS outputs at the headset's recommended eye resolution.\n"
                           "Changing it here keeps the game's render resolution, so it changes the DLSS ratio, not the render cost.\n"
                           "To keep the quality mode's ratio, set it in the configurator (it also sets the game's Resolution Scale).");
      DrawResetButton(g_super_sampling, 1.0f, "SWS_SuperSampling");
      // VR resolution factor: set in the configurator (with the game's VR render scale), applied when VR starts
      if (gd.vr_recommended_w > 0)
         ImGui::Text("VR resolution: headset %ux%u x %.1f = %ux%u per eye (DLSS output)", gd.vr_recommended_w, gd.vr_recommended_h, gd.vr_target_factor, gd.vr_target_w.load(), gd.vr_target_h.load());
      else
         ImGui::Text("VR resolution factor: %.1fx", g_vr_resolution_factor);
      if (ImGui::IsItemHovered())
         ImGui::SetTooltip("DLSS's output in VR: the headset's recommended eye resolution (from the VR runtime) x the factor.\n"
                           "Set it in the configurator, which also sets the game's VR render scale to match; it applies when the game starts.\n"
                           "Limited so that both eyes fit in one texture (16384 pixels wide).");
      if (gd.last_dlss_output_size.x > 0 && s.sr_draws > 0)
         ImGui::Text("DLSS: %ux%u -> %ux%u (ratio %.0f%%), display %ux%u", uint32_t(device_data.render_resolution.x), uint32_t(device_data.render_resolution.y), gd.last_dlss_output_size.x, gd.last_dlss_output_size.y,
            100.f * device_data.render_resolution.x / float(gd.last_dlss_output_size.x), uint32_t(device_data.output_resolution.x), uint32_t(device_data.output_resolution.y));

      // The GPU time of the mod's DLSS work (DLSS + sharpening), averaged over about a second
      if (s.sr_draws > 0 && gd.dlss_gpu_ms_avg[0] > 0.f)
      {
         if (gd.vr_mode && s.vr_eye_draws >= 2)
            ImGui::Text("DLSS GPU time: %.2f ms per frame (eye 1 %.2f ms, eye 2 %.2f ms)", gd.dlss_gpu_ms_avg[0] + gd.dlss_gpu_ms_avg[1], gd.dlss_gpu_ms_avg[0], gd.dlss_gpu_ms_avg[1]);
         else
            ImGui::Text("DLSS GPU time: %.2f ms per frame", gd.dlss_gpu_ms_avg[0]);
         if (ImGui::IsItemHovered())
            ImGui::SetTooltip("GPU time of DLSS plus the sharpening pass, measured with GPU timestamps (about the last second).\n"
                              "At 60 fps a frame has 16.7 ms in total, at 90 fps 11.1 ms.");
      }
      else if (gd.gpu_timer_failed)
         ImGui::TextDisabled("DLSS GPU time: unavailable (timestamp queries failed)");
      // The whole frame's GPU time (with or without DLSS), to compare settings
      if (gd.gpu_frame_ms_avg > 0.f && !gd.gpu_timer_failed)
      {
         ImGui::Text("GPU frame time: %.2f ms", gd.gpu_frame_ms_avg);
         if (ImGui::IsItemHovered())
            ImGui::SetTooltip("GPU time of the whole frame, from its first draw to the present (about the last second), with or without DLSS:\n"
                              "use it to compare settings in the same scene. It doesn't include the wait for the display or the headset,\n"
                              "but it does include moments where the GPU waits for the CPU or the VR compositor interrupts it.\n"
                              "At 60 fps a frame has 16.7 ms in total, at 90 fps 11.1 ms.");
      }

      ImGui::SliderFloat("Sharpness", &g_sharpness, 0.f, kMaxSharpness, "%.2f");
      if (ImGui::IsItemDeactivatedAfterEdit())
         reshade::set_config_value(nullptr, NAME, "SWS_Sharpness", g_sharpness);
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
         ImGui::SetTooltip("RCAS sharpening applied to the DLSS output.\nThe game's TAA sharpens its own image, DLSS doesn't: raise this to recover texture crispness.\n0 = off, 1 = standard RCAS maximum, up to 2 = extra strong.");
      DrawResetButton(g_sharpness, kDefaultSharpness, "SWS_Sharpness");
      ImGui::SliderFloat("Texture LOD Bias", &g_lod_bias, -2.f, 0.f, "%.2f");
      if (ImGui::IsItemDeactivatedAfterEdit())
         reshade::set_config_value(nullptr, NAME, "SWS_LodBias", g_lod_bias);
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
         ImGui::SetTooltip("Makes the game sample sharper texture mips while DLSS is active.\nDLSS turns the extra detail into real texture detail (NVIDIA recommends -1).\nLower values = more detail, but can shimmer. 0 = game default.");
      DrawResetButton(g_lod_bias, kDefaultLodBias, "SWS_LodBias");
      DrawSettingCheckbox("DLSS Auto Exposure", "SWS_AutoExposure", g_auto_exposure, true, "Let DLSS compute the exposure itself (recommended).");
#if SWS_WINDOW_PRESENT_HOOK
      {
         bool skip_mirror = g_vr_skip_mirror.load();
         if (ImGui::Checkbox("VR: skip the desktop mirror (Ctrl+Shift+M)", &skip_mirror))
            SetSkipMirror(skip_mirror, "panel");
         if (ImGui::IsItemHovered())
            ImGui::SetTooltip("In VR the game's window on the monitor only mirrors the headset, but presenting it waits for the monitor:\n"
                              "VR runs at most at the monitor's refresh rate (e.g. 60 fps on a 60 Hz monitor).\n"
                              "Skipping it lets VR run at the headset's refresh rate; the window keeps its last image.\n"
                              "Ctrl+Shift+M toggles it in game (this panel only updates in the window while the mirror isn't skipped).");
         if (gd.vr_mode || gd.vr_active.load())
         {
            ImGui::SameLine();
            if (g_vr_skip_mirror.load())
               ImGui::TextColored(ImVec4(0.3f, 1.f, 0.3f, 1.f), "VR: mirror skipped, the headset sets the frame rate");
            else
               ImGui::TextColored(ImVec4(1.f, 0.7f, 0.2f, 1.f), "VR: frame rate limited to the monitor's refresh rate");
         }
      }
#endif

      if (ImGui::TreeNode("Diagnostics"))
      {
         ImGui::Text("TAA resolves/frame: %u (deferred %u, other size %u, VR %u)", s.taa_resolves, s.taa_deferred, s.taa_size_mismatch, s.taa_vr);
         {
            ImGui::Text("VR mode: %s (eye %ux%u, camera distance %.4f), DLSS eye draws/frame %u, second eye view %s", gd.vr_mode ? "on" : "off", gd.vr_eye_size.x, gd.vr_eye_size.y, gd.vr_camera_distance,
               s.vr_eye_draws, gd.vr_view ? "created" : "none");
            const std::lock_guard lock(gd.vr_mutex);
            if (gd.vr_swapchain != 0)
               ImGui::Text("ReShade VR swapchain: %s, side-by-side %ux%u format %u", gd.vr_active.load() ? "active" : "destroyed", gd.vr_back_buffer_size.x, gd.vr_back_buffer_size.y, gd.vr_back_buffer_format);
            if (!gd.vr_last_summary.empty())
               ImGui::TextUnformatted(gd.vr_last_summary.c_str());
         }
#if SWS_WINDOW_PRESENT_HOOK
         {
            const std::lock_guard lock(g_window_present_stats_mutex);
            ImGui::Text("Window Present (last call): %s, sync interval %u, flags 0x%X, %.2f ms inside DXGI, result 0x%08X", g_window_present_last_present1 ? "Present1" : "Present", g_window_present_last_sync,
               g_window_present_last_flags, g_window_present_last_ms, unsigned(g_window_present_last_hr));
         }
#endif
         ImGui::Text("TAA size: %ux%u (textures %ux%u), output size: %ux%u", gd.last_taa_size.x, gd.last_taa_size.y, gd.last_texture_size.x, gd.last_texture_size.y,
            uint32_t(device_data.output_resolution.x), uint32_t(device_data.output_resolution.y));
         ImGui::Text("DLSS draws/frame: %u, failures %u", s.sr_draws, s.sr_failures);
         ImGui::Text("Texture mip LOD bias applied: %.2f", gd.last_mip_lod_bias);
         ImGui::Text("Upscaling/frame: DLSS %u, post-TAA draws %u, tonemap %u, final %u, incomplete %u", s.upscaled_draws, s.post_taa_draws, s.tonemaps_upscaled, s.finals_upscaled, s.upscale_incomplete);
         ImGui::Text("Supersampling in place/frame: DLAA %u, final downsampled %u", s.downsampled_draws, s.finals_downsampled);
         if (gd.unknown_downsample_final_hash)
            ImGui::Text("Unknown final pass permutation (in place, the game downsamples itself): %08X", gd.unknown_downsample_final_hash);
         ImGui::Text("Scene texture: %ux%u fmt %u mips %u array %u misc 0x%X bind 0x%X", gd.last_scene_desc.Width, gd.last_scene_desc.Height, unsigned(gd.last_scene_desc.Format), gd.last_scene_desc.MipLevels,
            gd.last_scene_desc.ArraySize, gd.last_scene_desc.MiscFlags, gd.last_scene_desc.BindFlags);
         {
            // Distinct sub-pixel positions over the last frames (rounded to 1/1000 px)
            int unique = 0;
            float min_x = 1e9f, max_x = -1e9f, min_y = 1e9f, max_y = -1e9f;
            int32_t seen[StarWarsSquadronsGameDeviceData::kJitterHistory][2];
            for (int i = 0; i < gd.jitter_history_count; ++i)
            {
               const float x = gd.jitter_history_x[i], y = gd.jitter_history_y[i];
               min_x = (std::min)(min_x, x);
               max_x = (std::max)(max_x, x);
               min_y = (std::min)(min_y, y);
               max_y = (std::max)(max_y, y);
               const int32_t qx = int32_t(std::lround(x * 1000.f)), qy = int32_t(std::lround(y * 1000.f));
               bool found = false;
               for (int k = 0; k < unique && !found; ++k)
                  found = (seen[k][0] == qx && seen[k][1] == qy);
               if (!found)
               {
                  seen[unique][0] = qx;
                  seen[unique][1] = qy;
                  ++unique;
               }
            }
            if (gd.jitter_history_count > 0)
               ImGui::Text("Jitter phases (last %d frames): %d distinct, x [%+.3f, %+.3f], y [%+.3f, %+.3f] px", gd.jitter_history_count, unique, min_x, max_x, min_y, max_y);
         }
         ImGui::Text("Constants: source %s, misses %u, jitter misses %u", gd.last_cb_source, s.cb_misses, s.jitter_misses);
         ImGui::Text("Jitter (px): %+.4f, %+.4f  layout %d (shape error: %.2e / %.2e)", gd.last_jitter_px_x, gd.last_jitter_px_y, gd.jitter_layout, gd.last_layout_errors[0], gd.last_layout_errors[1]);
         {
            const std::shared_lock lock(g_taa_hashes_mutex);
            ImGui::Text("TAA shader permutations seen: %zu", g_taa_hashes.size());
         }
         if (ImGui::Button("Log frame (dev)"))
            g_frame_log_state = 1;
         if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Writes every draw/dispatch of the next frame (shaders, targets, inputs) to SWS_FrameLog.txt in the game folder.\n"
                              "In VR the capture spans one VR frame and goes to SWS_FrameLog_VR_<time>.txt (hotkey Ctrl+Shift+L in development builds).");
         if (!g_frame_log_last_path.empty())
         {
            ImGui::SameLine();
            ImGui::Text("Saved: %s", g_frame_log_last_path.c_str());
         }
         ImGui::TreePop();
      }
      if (ImGui::TreeNode("Calibration (advanced)"))
      {
         ImGui::TextWrapped("Only change these if DLSS shows ghosting, trails or a shaking image. Changes apply instantly.");
         DrawSettingCheckbox("Flip motion vectors X", "SWS_MVFlipX", g_mv_flip_x, true, nullptr);
         DrawSettingCheckbox("Flip motion vectors Y", "SWS_MVFlipY", g_mv_flip_y, true, nullptr);
         DrawSettingCheckbox("Flip jitter X", "SWS_JitterFlipX", g_jitter_flip_x, false, nullptr);
         DrawSettingCheckbox("Flip jitter Y", "SWS_JitterFlipY", g_jitter_flip_y, true, nullptr);
         DrawSettingCheckbox("Motion vectors include jitter", "SWS_MVJittered", g_mv_jittered, false, nullptr);
         ImGui::Combo("Upscaling debug view", &g_upscale_debug_mode, "Normal\0DLSS only (no post-TAA draws)\0Game scene upsampled (no DLSS)\0\0");
         if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Development: isolates the upscaling stages. Not saved.");
         ImGui::TreePop();
      }
   }

   void PrintImGuiAbout() override
   {
      ImGui::Text("%s", kModDisplayName);
      ImGui::Text("Created by %s", kModAuthor);
      ImGui::Text("%s", kModWebsite);
      ImGui::NewLine();
      ImGui::Text("Credits:");
      ImGui::BulletText("Luma Framework - Filippo Tarpini (Filoppi) and contributors (MIT license)");
      ImGui::BulletText("Mass Effect Andromeda Luma mod - DristoforColumb (Frostbite TAA replacement reference)");
      ImGui::BulletText("ReShade - crosire");
      ImGui::BulletText("NVIDIA DLSS - NVIDIA Corporation");
   }
};

BOOL APIENTRY DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID lpReserved)
{
   if (ul_reason_for_call == DLL_PROCESS_ATTACH)
   {
      Globals::SetGlobals(PROJECT_NAME, "Star Wars Squadrons DLSS Mod (by Harlock)", kModWebsite, 1);
      Globals::DEVELOPMENT_STATE = Globals::ModDevelopmentState::WorkInProgress;

      // No HDR/texture format upgrades: this mod only replaces the anti-aliasing, the game's look stays untouched.
      swapchain_format_upgrade_type = TextureFormatUpgradesType::None;
      swapchain_upgrade_type = SwapchainUpgradeType::None;
      texture_format_upgrades_type = TextureFormatUpgradesType::None;
      // Core's display composition (HDR encoding, gamma correction, UI composition) is meant for upgraded swapchains: on
      // the game's 8 bit SDR one it would only alter the image (and asserts on the format)
      force_disable_display_composition = true;
      // Exclusive fullscreen stays the game's choice (Frostbite quits when its fullscreen request is denied)
      prevent_fullscreen_state = false;
      // Lets Core override the game's samplers (mip LOD bias while DLSS runs, see "SWS_LodBias"). Boot time only.
      enable_samplers_upgrade = true;
      // Only material textures: shadow map (comparison) sampling must keep its original bias
      upgrade_comparison_samplers = false;

      game = new StarWarsSquadrons();
   }

   CoreMain(hModule, ul_reason_for_call, lpReserved);

   return TRUE;
}
