// Star Wars Squadrons DLSS Mod - created by Harlock.
// Luma Framework module for STAR WARS: Squadrons (Frostbite 3, D3D11).
// Goal: replace the game's TAA resolve with DLSS (DLAA or upscaling), with live settings in the ReShade overlay.
//
// Stage 1 (current): discovery build. Development builds dump every shader the game compiles (by hash) to
// "Shaders/Star Wars Squadrons" and Luma's graphics analyzer (ReShade overlay -> Luma -> Dev) can capture a frame,
// so we can identify the TAA resolve pass, its inputs (color, history, depth, velocity) and the camera jitter.
// The DLSS replacement itself will be ported from the "Mass Effect Andromeda" module (same engine family).

#define GAME_STAR_WARS_SQUADRONS 1

// Frostbite input quirks (same as Mass Effect Andromeda / Mirror's Edge Catalyst):
// any message box permanently breaks the game's input, and focus-loss handling interferes too.
#define DISABLE_AUTO_DEBUGGER 1
#define DISABLE_FOCUS_LOSS_SUPPRESSION 1
#define AVOID_INPUT_LOSS 1

#define GEOMETRY_SHADER_SUPPORT 0

#include "..\..\Core\core.hpp"

namespace
{
   constexpr const char* kModDisplayName = "Star Wars Squadrons DLSS Mod";
   constexpr const char* kModAuthor = "Harlock";
   constexpr const char* kModWebsite = "https://github.com/HarlockBcn/swsquadrons_dlss_mod";
}

class StarWarsSquadrons final : public Game
{
public:
   void OnInit(bool async) override
   {
      luma_settings_cbuffer_index = 13;
      luma_data_cbuffer_index = 12;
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

      game = new StarWarsSquadrons();
   }

   CoreMain(hModule, ul_reason_for_call, lpReserved);

   return TRUE;
}
