// Star Wars Squadrons DLSS Mod - upscaling: builds the output resolution scene the tonemap is re-run on.
// = DLSS output (optionally RCAS sharpened) + what the game drew onto its render resolution scene after the TAA resolve
// (lens flares / glow sprites), taken as "scene now - TAA output" at the render resolution and upsampled bilinearly
// (these effects are soft, so the upsampling doesn't lose anything visible).
Texture2D<float4> dlss_output : register(t0); // output resolution, linear HDR
Texture2D<float4> scene_now : register(t1);   // render resolution (possibly padded): TAA output + post-TAA draws
Texture2D<float4> taa_output : register(t2);  // render resolution (possibly padded): copy of the TAA output
SamplerState linear_sampler : register(s0);
RWTexture2D<float4> output : register(u0);    // output resolution, linear HDR

cbuffer SWSComposeConstants : register(b0)
{
   float sharpness;  // 0 = off, 1 = standard RCAS maximum, up to 2 = stronger
   float2 uv_scale;  // the render area within the (padded) render textures: render size / texture size
   float debug_mode; // 0 normal, 1 DLSS only (no post-TAA draws), 2 the game's scene upsampled (no DLSS)
};

static const float kRcasLimit = 0.25 - (1.0 / 16.0); // FSR_RCAS_LIMIT

float3 LoadColor(int2 p, int2 size)
{
   float3 c = dlss_output.Load(int3(clamp(p, int2(0, 0), size - 1), 0)).rgb;
   return (c == c) ? max(c, 0.0) : 0.0;
}

// Same scale-independent RCAS as Luma_SWS_CopyColor.hlsl (per 3x3 neighbourhood normalization, bounded overshoot)
float3 SharpenedDLSS(int2 p, int2 size)
{
   const float3 center = LoadColor(p, size);
   float3 result = center;
   [branch] if (sharpness > 0.0)
   {
   float3 e = center;
   float3 b = LoadColor(p + int2(0, -1), size);
   float3 d = LoadColor(p + int2(-1, 0), size);
   float3 f = LoadColor(p + int2(1, 0), size);
   float3 h = LoadColor(p + int2(0, 1), size);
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
   const float3 hit_min = mn / max(4.0 * mx, 1e-5);
   const float3 hit_max = (1.0 - mx) / min(4.0 * mn - 4.0, -1e-5);
   const float3 lobe_rgb = max(-hit_min, hit_max);
   float lobe = max(-kRcasLimit, min(max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b)), 0.0)) * clamp(sharpness, 0.0, 2.0);
   lobe = max(lobe, -0.22);
   float3 sharpened = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
   const float3 overshoot = (mx - mn) * 0.75;
   sharpened = clamp(sharpened, max(mn - overshoot, 0.0), mx + overshoot);
   result = sharpened * scale;
   }
   return result; // single exit: an early return in an inlined helper trips fxc's X4000
}

[numthreads(8, 8, 1)]
void main(uint2 dtid : SV_DispatchThreadID)
{
   uint w, h;
   output.GetDimensions(w, h);
   if (dtid.x >= w || dtid.y >= h)
      return;

   const float2 uv = (float2(dtid) + 0.5) / float2(w, h) * uv_scale;
   const float3 scene = scene_now.SampleLevel(linear_sampler, uv, 0).rgb;
   float3 color;
   [branch] if (debug_mode >= 1.5)
   {
      color = scene;
   }
   else
   {
      color = SharpenedDLSS(int2(dtid), int2(w, h));
      // Post-TAA draws (additive glows), upsampled
      const float3 post_taa = scene - taa_output.SampleLevel(linear_sampler, uv, 0).rgb;
      if (debug_mode < 0.5)
         color += (post_taa == post_taa) ? post_taa : 0.0;
   }

   output[dtid] = float4(max(color, 0.0), 1.0);
}
