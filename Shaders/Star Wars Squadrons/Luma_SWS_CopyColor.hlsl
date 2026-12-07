// Star Wars Squadrons DLSS Mod - hands the DLSS output over to the game's TAA resolve target, with optional sharpening.
// The resolve writes its result through a typed UAV (u3, declared float3: r11g11b10_float or rgba16f depending on the
// game's buffer format). A CopyResource across formats silently no-ops, so the copy goes through the game's own UAV,
// where the typed store converts.
//
// Sharpening: RCAS (Robust Contrast Adaptive Sharpening, AMD FidelityFX FSR 1, MIT license), run on a Reinhard-tonemapped
// copy of the linear HDR color so its [0, 1] limiter works, then mapped back. The game's own TAA sharpens its output
// (GstRender.TemporalAASharpening); DLSS doesn't, so this restores a comparable texture crispness.
Texture2D<float4> src : register(t0);   // Luma SR output (rgba16f), the resolve's real area
RWTexture2D<float4> dst : register(u0); // the game's resolve target (can be padded, larger than "src")

cbuffer SWSCopyConstants : register(b0)
{
   float sharpness; // 0 = plain copy, 1 = standard RCAS maximum, up to 2 = past the RCAS limit
   float3 padding;
};

static const float kRcasLimit = 0.25 - (1.0 / 16.0); // FSR_RCAS_LIMIT

float3 Tonemap(float3 c) { return c / (1.0 + c); }
float3 InverseTonemap(float3 t) { return t / max(1.0 - t, 1e-4); }

float3 LoadTonemapped(int2 p, int2 size)
{
   float3 c = src.Load(int3(clamp(p, int2(0, 0), size - 1), 0)).rgb;
   c = (c == c) ? max(c, 0.0) : 0.0; // no negatives or NaNs into the game's following passes
   return Tonemap(c);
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

   [branch] if (sharpness <= 0.0)
   {
      float3 c = src.Load(int3(p, 0)).rgb;
      dst[dtid] = float4((c == c) ? max(c, 0.0) : 0.0, 1.0);
   }
   else
   {
      float3 e = LoadTonemapped(p, size);
      //  b
      // d e f
      //  h
      const float3 b = LoadTonemapped(p + int2(0, -1), size);
      const float3 d = LoadTonemapped(p + int2(-1, 0), size);
      const float3 f = LoadTonemapped(p + int2(1, 0), size);
      const float3 h = LoadTonemapped(p + int2(0, 1), size);

      const float3 mn = min(min(min(b, d), min(f, h)), e);
      const float3 mx = max(max(max(b, d), max(f, h)), e);
      // Limiters: the lobe that keeps the result inside the local min/max (no ringing)
      const float3 hit_min = mn / max(4.0 * mx, 1e-5);
      const float3 hit_max = (1.0 - mx) / min(4.0 * mn - 4.0, -1e-5);
      const float3 lobe_rgb = max(-hit_min, hit_max);
      float lobe = max(-kRcasLimit, min(max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b)), 0.0)) * clamp(sharpness, 0.0, 2.0);
      // Past sharpness 1 the lobe can exceed RCAS' limit: keep "4 * lobe + 1" well above 0 (at -0.25 it divides by zero)
      lobe = max(lobe, -0.22);
      e = saturate((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0));
      dst[dtid] = float4(InverseTonemap(e), 1.0);
   }
}
