// Star Wars Squadrons DLSS Mod - hands the DLSS output over to the game's TAA resolve target.
// The resolve writes its result through a typed UAV (u3, declared float3: r11g11b10_float or rgba16f depending on the
// game's buffer format). A CopyResource across formats silently no-ops, so the copy goes through the game's own UAV,
// where the typed store converts.
Texture2D<float4> src : register(t0);   // Luma SR output (rgba16f), same size as the target (DLAA)
RWTexture2D<float4> dst : register(u0); // the game's resolve target

[numthreads(8, 8, 1)]
void main(uint2 dtid : SV_DispatchThreadID)
{
   // The game's targets can be padded (larger than the resolve's real area): only the area DLSS produced is written
   uint dst_w, dst_h, src_w, src_h;
   dst.GetDimensions(dst_w, dst_h);
   src.GetDimensions(src_w, src_h);
   if (dtid.x >= min(dst_w, src_w) || dtid.y >= min(dst_h, src_h))
      return;
   // Negative or NaN values would poison the game's following passes (bloom/tonemap)
   float3 c = src.Load(int3(dtid, 0)).rgb;
   c = (c == c) ? max(c, 0.0) : 0.0;
   dst[dtid] = float4(c, 1.0);
}
