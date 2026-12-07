// Star Wars Squadrons DLSS Mod - hands the DLSS output over to the game's TAA resolve target, with optional sharpening.
// The resolve writes its result through a typed UAV (u3, declared float3: r11g11b10_float or rgba16f depending on the
// game's buffer format). A CopyResource across formats silently no-ops, so the copy goes through the game's own UAV,
// where the typed store converts.
//
// Sharpening: RCAS (Robust Contrast Adaptive Sharpening, AMD FidelityFX FSR 1, MIT license). The game's own TAA sharpens
// its output (GstRender.TemporalAASharpening); DLSS doesn't, so this restores a comparable texture crispness.
// RCAS expects [0, 1] colors, but Frostbite's scene color is linear HDR with values up to ~100 (the TAA log-encodes it
// around log2(100)). A global tonemap would squash it all near 1 (no sharpening, and sparkles when inverted), so each 3x3
// neighbourhood is normalized by its own maximum instead: scale independent and exactly reversible, and bounded (a pixel can
// at most reach twice its neighbourhood's maximum, so no sparkles are fed to the game's bloom).
Texture2D<float4> src : register(t0);   // Luma SR output (rgba16f), the resolve's real area
RWTexture2D<float4> dst : register(u0); // the game's resolve target (can be padded, larger than "src")

cbuffer SWSCopyConstants : register(b0)
{
   float sharpness; // 0 = plain copy, 1 = standard RCAS maximum, up to 2 = stronger (still min/max limited)
   float3 padding;
};

static const float kRcasLimit = 0.25 - (1.0 / 16.0); // FSR_RCAS_LIMIT

float3 LoadColor(int2 p, int2 size)
{
   float3 c = src.Load(int3(clamp(p, int2(0, 0), size - 1), 0)).rgb;
   return (c == c) ? max(c, 0.0) : 0.0; // no negatives or NaNs into the game's following passes
}

[numthreads(8, 8, 1)]
void main(uint2 dtid : SV_DispatchThreadID)
{
   // The game's targets can be padded (larger than the resolve's real area): only the area DLSS produced is written
   uint dst_w, dst_h, src_w, src_h;
   dst.GetDimensions(dst_w, dst_h);
   src.GetDimensions(src_w, src_h);
   if (dtid.x >= min(dst_w, src_w) || dtid.y >= min(dst_h, src_h))
      return;

   const int2 size = int2(src_w, src_h);
   const int2 p = int2(dtid);
   const float3 center = LoadColor(p, size);

   [branch] if (sharpness <= 0.0)
   {
      dst[dtid] = float4(center, 1.0);
      return;
   }

   //  b
   // d e f
   //  h
   float3 b = LoadColor(p + int2(0, -1), size);
   float3 d = LoadColor(p + int2(-1, 0), size);
   float3 f = LoadColor(p + int2(1, 0), size);
   float3 h = LoadColor(p + int2(0, 1), size);
   float3 e = center;

   // Normalize the neighbourhood into [0, 0.5] (headroom for RCAS' upper limiter)
   const float3 mx_raw = max(max(max(b, d), max(f, h)), e);
   const float scale = max(max(mx_raw.r, max(mx_raw.g, mx_raw.b)) * 2.0, 1e-6);
   const float inv_scale = 1.0 / scale;
   b *= inv_scale;
   d *= inv_scale;
   f *= inv_scale;
   h *= inv_scale;
   e *= inv_scale;

   const float3 mn = min(min(min(b, d), min(f, h)), e);
   const float3 mx = max(max(max(b, d), max(f, h)), e);
   // Limiters: the lobe that keeps the result inside [0, 1] around the local min/max
   const float3 hit_min = mn / max(4.0 * mx, 1e-5);
   const float3 hit_max = (1.0 - mx) / min(4.0 * mn - 4.0, -1e-5);
   const float3 lobe_rgb = max(-hit_min, hit_max);
   float lobe = max(-kRcasLimit, min(max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b)), 0.0)) * clamp(sharpness, 0.0, 2.0);
   lobe = max(lobe, -0.22); // keep "4 * lobe + 1" well above 0 (at -0.25 it divides by zero)
   float3 sharpened = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
   // Bounded overshoot: sharpening fine texture detail means pushing a local peak past its neighbours, so a strict
   // [min, max] clamp would cancel it. Allow up to 75% of the local range beyond it (never negative).
   const float3 overshoot = (mx - mn) * 0.75;
   sharpened = clamp(sharpened, max(mn - overshoot, 0.0), mx + overshoot);

   dst[dtid] = float4(sharpened * scale, 1.0);
}
