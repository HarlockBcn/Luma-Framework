// Star Wars Squadrons DLSS Mod - upscaling: the game's final pass (scene + UI overlay -> swapchain), without its resample.
//
// With a render scale below 100% the game's final pass (a "resample" compute shader permutation) upsamples the render
// resolution tonemapped scene with a separable 4-tap filter while compositing the UI. With DLSS the tonemapped scene is
// already at the output resolution, so this replaces that dispatch with the game's own 1:1 permutation logic, transcribed
// from its bytecode (SDR and scRGB output permutations): same constant buffer ("Constants"), same UI overlay, LUT and samplers as bound by
// the game; only the scene input (t0) is Luma's output resolution tonemap. Feature toggles (UI distortion, chromostereopsis,
// scanlines, color blindness filters, watermark) stay driven by the game's constants.
Texture2D<float4> g_mainTexture : register(t0);       // Luma: output resolution tonemapped scene
Texture2D<float4> g_overlayTexture : register(t1);    // UI
Texture1D<float4> g_pqToLinearTexture : register(t2);
Texture2D<float4> g_distortionTexture : register(t10);
Texture2D<float4> g_watermarkTexture : register(t12);
SamplerState g_linearSampler : register(s1);
SamplerState g_overlaySampler : register(s2);
SamplerState g_linearWrapSampler : register(s3);
RWTexture2D<float4> g_output : register(u0);

// The game's "Constants" layout (see the dumped permutations), read as registers
cbuffer Constants : register(b0)
{
   float4 cb0[10];
   // [0] mainTexSize, mainTexInvSize
   // [1] outputTexSize, outputTexInvSize
   // [2] planeWeights
   // [3] x CmaskBufferStride, y modifyAlphaDuringUiComposite, z distortionEnabled, w distortionScale
   // [4] xy distortionOffset, z scanlinesDir, w scanlineWidth
   // [5] x scanlineAlpha, z chromostereopsisEnabled
   // [6] xy chromostereopsisRedMult, zw chromostereopsisGreenMult
   // [7] x dynamicBranchFlags
   // [8] colorBlind: protanopia, deuteranopia, tritanopia, daltonize
   // [9] x accessibilityBrightness, y accessibilityContrast
};

// Luma: which permutation of the game's final pass this replaces (they only differ in their very last step)
cbuffer SWSFinalConstants : register(b1)
{
   uint output_mode; // 0 = SDR swapchain (saturate + sRGB encode), 1 = scRGB swapchain (linear x1.25, unclamped)
   uint3 padding;
};

float3 EncodeSRGB(float3 c)
{
   const float3 lo = c * 12.92;
   const float3 hi = exp(log(abs(c)) * (1.0 / 2.4)) * 1.055 - 0.055;
   return (0.003131 >= c) ? lo : hi;
}

float3 DecodeSRGB(float3 c)
{
   const float3 lo = c * 0.077399;
   const float3 hi = exp(log((c + 0.055) * 0.947867) * 2.4);
   return (0.04045 >= c) ? lo : hi;
}

[numthreads(64, 1, 1)]
void main(uint2 tid : SV_DispatchThreadID)
{
   const float2 pos = float2(tid) + 0.5;
   const float2 uv = pos * cb0[1].zw;

   // The game point-samples its 1:1 main texture at the pixel centre: an exact load
   const float3 main_color = g_mainTexture.Load(int3(tid, 0)).rgb * cb0[2].x;
   float3 color;
   color.r = g_pqToLinearTexture.SampleLevel(g_linearSampler, main_color.r, 0).x;
   color.g = g_pqToLinearTexture.SampleLevel(g_linearSampler, main_color.g, 0).x;
   color.b = g_pqToLinearTexture.SampleLevel(g_linearSampler, main_color.b, 0).x;

   const bool has_overlay = 0.0 < cb0[2].y;
   float overlay_u = uv.x;
   if (asuint(cb0[3].z) != 0)
   {
      const float distortion = g_distortionTexture.SampleLevel(g_linearWrapSampler, float2(uv.y + cb0[4].x, cb0[4].y), 0).x;
      overlay_u = distortion * cb0[3].w + uv.x;
   }

   if (has_overlay)
   {
      const float2 overlay_uv = float2(overlay_u, uv.y);
      float4 overlay;
      if (asuint(cb0[5].z) != 0)
      {
         overlay.zw = g_overlayTexture.SampleLevel(g_overlaySampler, overlay_uv, 0).zw;
         const float4 q = (float4(overlay_uv, overlay_uv) - 0.5) * cb0[6] + 0.5;
         overlay.x = g_overlayTexture.SampleLevel(g_linearSampler, q.xy, 0).x;
         overlay.y = g_overlayTexture.SampleLevel(g_linearSampler, q.zw, 0).y;
      }
      else
      {
         overlay = g_overlayTexture.SampleLevel(g_overlaySampler, overlay_uv, 0);
      }

      // Scanlines
      const uint coords[3] = {0, tid.y, tid.x};
      const uint scanline_coord = coords[min(asuint(cb0[4].z), 2u)];
      const uint scanline_width = asuint(cb0[4].w);
      const uint remainder = (scanline_width != 0) ? (scanline_coord % scanline_width) : 0xFFFFFFFFu;
      const float scanline = (remainder < (scanline_width >> 1)) ? 1.0 : cb0[5].x;
      const float3 overlay_color = scanline * overlay.rgb;

      float alpha = overlay.w * cb0[2].z;
      if (asuint(cb0[3].y) != 0)
      {
         const float t = 1.0 - overlay.w * cb0[2].z;
         alpha = 1.0 - t * t;
      }
      color = overlay_color * cb0[2].y + (1.0 - alpha) * color;
   }

   const uint flags = asuint(cb0[7].x);
   if ((flags & 1u) != 0) // Color blindness filters + accessibility brightness/contrast
   {
      float3 s = EncodeSRGB(color);
      s = (s - 0.5) * (cb0[8].w * 0.112 + 1.0) + 0.5;
      s = s - cb0[8].w * 0.075;
      const float L = dot(s, float3(17.882401, 43.516102, 4.119350));
      const float M = dot(s, float3(3.455650, 27.155399, 3.867140));
      const float S = dot(s, float3(0.029957, 0.184309, 1.467090));
      const float4 inv = 1.0 - cb0[8];
      const float L_p = (M * 2.023440 - S * 2.528100) * cb0[8].x + L * inv.x;
      const float M_p = (L * 0.494207 + S * 1.248270) * cb0[8].y + M * inv.y;
      const float S_p = (L * -0.395913 + M * 0.801109) * cb0[8].z + S * inv.z;
      const float3 simulated = float3(
         L_p * 0.080944 + M_p * -0.130504 + S_p * 0.116721,
         L_p * -0.010249 + M_p * 0.054019 + S_p * -0.113615,
         L_p * -0.000365 + M_p * -0.004122 + S_p * 0.693511);
      float3 error = s - simulated;
      error.yz += error.x * 0.7;
      error.x = 0.0;
      const float3 corrected = saturate(s + error);
      float3 r = s * inv.w + corrected * cb0[8].w;
      r = (r - 0.5) * (cb0[9].y + 1.0) + 0.5;
      r += cb0[8].w * 0.08 + cb0[9].x;
      color = DecodeSRGB(r);
   }
   if ((flags & 4u) != 0) // Watermark
   {
      const float3 s = EncodeSRGB(color);
      const float3 watermark = g_watermarkTexture.SampleLevel(g_linearSampler, float2(tid) * cb0[1].zw, 0).rgb;
      const float Y = dot(s, float3(0.299, 0.587, 0.114));
      float Cb = dot(s, float3(-0.1687, -0.3313, 0.5));
      float Cr = dot(s, float3(0.5, -0.4187, -0.0813));
      const float a = saturate(watermark.x + watermark.y + watermark.z);
      Cb += a * (watermark.y * 0.5 - frac(Cb * 18.0)) * 0.055556;
      Cr += a * (watermark.z * 0.5 - frac(Cr * 18.0)) * 0.055556;
      const float3 rgb = float3(Y + 1.402 * Cr, Y - 0.34414 * Cb - 0.71414 * Cr, Y + 1.772 * Cb);
      color = DecodeSRGB(s * (1.0 - a) + a * rgb);
   }

   [branch] if (output_mode == 1)
   {
      g_output[tid] = float4(color * 1.25, 1.0);
   }
   else
   {
      color = saturate(color);
      const float3 lo = color * 12.92;
      const float3 hi = exp(log(color) * (1.0 / 2.4)) * 1.055 - 0.055;
      g_output[tid] = float4((0.003131 >= color) ? lo : hi, 1.0);
   }
}
