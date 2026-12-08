---
name: gpu-terrain-raymarching-vt
description: Architecture, algorithms, and codebase reference for WebGL 2.0 real-time heightfield raymarching paired with native XYZ multi-tile Virtual Texturing (page table + TEXTURE_2D_ARRAY LRU pool) in ychsin/dem. Use when an agent needs to understand, debug, optimize, or port GPU terrain ray tracing, Earth-curvature heightfield marching, silhouette AA, or streaming orthophoto virtual textures.
---

# WebGL 2.0 GPU Terrain Raymarching + Virtual Texturing Skill

> Reference repository: `https://github.com/ychsin/dem` (branch `main`)

This skill documents how the browser-based 3D DEM viewer renders continent-scale terrain at 60 FPS **without building any 3D polygon mesh**, by combining:
1. **Per-pixel Heightfield Raymarching** in a WebGL 2.0 Fragment Shader on a full-screen quad.
2. **Native XYZ Multi-Tile Virtual Texturing (VT)** using a fixed-VRAM `TEXTURE_2D_ARRAY` tile pool + `R16UI` multi-zoom indirection page table + occlusion-aware CPU sparse raycasting.

---

## 1. Core Rendering Pipeline Overview

```text
Full-screen Quad (2 triangles, no 3D mesh)
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Fragment Shader (GPU, per pixel, 60 FPS)                             │
│ 1. Generate ENU ray (ro, rd) [Perspective or Equirectangular]        │
│ 2. 2D AABB box intersection -> [tEnter, tExit]                       │
│ 3. Clearance-adaptive Lipschitz raymarching + Earth curvature        │
│ 4. 8-step binary refinement -> exact surface hit pHit, tHit          │
│ 5. 1-pixel grazing ridge silhouette AA tracker                       │
│ 6. Screen-space derivatives dFdx/dFdy (uniform control flow, clamped)│
│ 7. Virtual Texture lookup: ENU -> Lon/Lat -> Web Mercator -> desiredZ│
│    -> texelFetch(u_vtPageTable) -> slot -> textureGrad(u_vtAtlas)    │
│    (fallback down zoom pyramid -> static far/near/fg orthophoto)     │
│ 8. Exponential atmospheric haze + world-space box-wall edge fade     │
└──────────────────────────────────────────────────────────────────────┘
        ▲                                      │ (GPU uniforms & textures)
        │ texSubImage3D + FBO mipmap blit      │
┌──────────────────────────────────────────────────────────────────────┐
│ Tile Manager (CPU, every ~140 ms)                                    │
│ 1. Cast 22x14 sparse occlusion-aware rays against CPU DEM buffer     │
│ 2. Compute isotropic desiredZ (matching shader's u_vt_pixel_scale)   │
│ 3. Prioritize center-biased visible tiles + 4-neighbors + preview    │
│ 4. Fetch /api/tile/ortho/{z}/{x}/{y}.jpg -> createImageBitmap        │
│ 5. Allocate/evict LRU slot (age + distance) -> upload -> close bitmap│
└──────────────────────────────────────────────────────────────────────┘
```

---

## 2. Algorithm 1: Heightfield Raymarching

### 2.1 Coordinate System & Ray Generation
- Terrain operates in local **ENU (East, North, Up) meters** around scene origin `(lat0, lon0)`.
- Camera pose: `u_camera_pos` `(e, n, z_msl)`, `u_azimuth`, `u_elevation`, `u_hfov`, `u_vfov`, `u_projection` (`0` = perspective, `1` = equirectangular).
- Each pixel evaluates `P(t) = ro + t * rd` after intersecting `(ro.xy, rd.xy)` with the DEM 2D AABB `u_bounds` (`[x0, y0, x1, y1]`) and clamping entry to `zCeiling = u_z_bounds.y + 120.0`.

### 2.2 Multi-Resolution Height Sampling + Earth Curvature
- `sampleHeightAt(pxy)` performs manual bilinear `texelFetch` on `R32F` DEM textures: high-res `u_nearHeightMap` inside `u_near_bounds` (6% smooth edge blend via `boxBlendWeight`), falling back to global `u_heightMap`.
- **Earth curvature + atmospheric refraction** applied analytically per step (`u_r_eff ≈ 7,315,000 m`):
  ```glsl
  float elevCurv = sampleHeightAt(p.xy) - (p.x * p.x + p.y * p.y) / (2.0 * u_r_eff);
  float hDiff = p.z - elevCurv;
  ```

### 2.3 Clearance-Adaptive Lipschitz Stepping
- Step size uses terrain slope Lipschitz bound `u_slope_bound`:
  ```glsl
  float closeRate = max(0.35, u_slope_bound * length(rd.xy) - rd.z);
  float minStep   = min(35.0, max(2.5, t * u_min_step_factor));
  float maxStep   = clamp(t * u_step_factor, 80.0, 1800.0);
  float stepSize  = clamp(hDiff / closeRate, minStep, maxStep);
  ```
- High `maxStep` (`1800 m`) leaps across deep valleys to reach `100–200 km` peaks within `700–1200` steps (paired with up to `4096×4096` far DEM); capped `minStep <= 35 m` prevents distant rays from tunneling past narrow sharp summits.

### 2.4 Binary Refinement & Silhouette Anti-Aliasing
- **Hit refinement**: When `hDiff <= 0`, 8 bisection iterations on `[tPrev, t]` + linear interpolation narrow precision to `< 0.5 m`.
- **1-pixel Grazing Ridge AA**: Any step within `hDiff < t * u_pixel_scale` records coverage `cov = 1 - hDiff / pxH`. After shading the background hit (or sky), foreground ridge color is alpha-blended if depth-separated (`tHit - bestGrazeT > max(150, 0.06 * bestGrazeT)`).
- **Safe MIP Derivatives**: `dFdx(pHit.xy)` and `dFdy(pHit.xy)` are computed in **uniform control flow** outside `if (hit)`, then clamped to isotropic `pxMeters` across depth discontinuities to avoid silhouette mipmap seams.

---

## 3. Algorithm 2: Native XYZ Multi-Tile Virtual Texturing (VT)

### 3.1 GPU Memory Layout (Fixed VRAM, Zero JS Pixel Retention)
All decoded tile pixels live in VRAM via immutable `gl.texStorage3D`:
- **`atlasTex` (`TEXTURE_2D_ARRAY`, `RGBA8`, `256 x 256 x maxLayers`, 9 mip levels)**:
  - Fixed pool (`default 1024`, YAML `64..2048`, clamped by `MAX_ARRAY_TEXTURE_LAYERS`).
  - ~`349 KB` / layer with mipmaps -> ~`341 MiB` VRAM for 1024 tiles.
  - Per-layer mipmaps generated on GPU via `gl.blitFramebuffer` (`_generateLayerMipmaps`).
- **`pageTableTex` (`TEXTURE_2D_ARRAY`, `R16UI`, `512 x 512 x 7`)**:
  - Covers Web Mercator `z = 11..17` (`NUM_Z = 7`), centered on `ptOrigin[zi]`.
  - Stores resident `slot` (`0 .. maxLayers-1`) or `65535` (`EMPTY_SLOT`). ~`3.5 MiB` VRAM + matching `3.5 MiB` CPU `Uint16Array` shadow copy.
- **Zero JS Bitmap Retention**: `createImageBitmap(blob)` -> `gl.texSubImage3D` -> immediate `bitmap.close()`.

### 3.2 Shader-Side Indirection & Graceful Fallback (`sampleVirtualOrtho`)
1. Convert hit ENU `pxy` -> `(lat, lon)` via `(u_vt_inv_radii)` -> normalized Web Mercator `(mercX, mercY)` and transform `(dPdx, dPdy) -> (dMdx, dMdy)`.
2. Select target zoom `desiredZ in [11, u_vt_max_zoom]` from **isotropic distance footprint** `tHit * u_vt_pixel_scale` (invariant under `autoScale` and grazing angles, matching `tile_manager.js`):
   ```glsl
   float isoMeters    = max(0.4, tHit * u_vt_pixel_scale);
   float isoFootprint = isoMeters * 0.9 * dMx_dE * 256.0;
   int desiredZ       = clamp(int(round(-log2(max(isoFootprint, 1e-9)) + u_vt_zoom_bias)), 11, maxZ);
   ```
3. **Pyramid Fallback Loop**: Iterate `z` from `desiredZ` down to `11`:
   - `rel = floor(vec2(mercX, mercY) * 2^z) - u_vt_pt_origin[zi]`.
   - `slot = texelFetch(u_vtPageTable, ivec3(rel, zi), 0).r`.
   - If `slot != 65535u`, clamp `localUV` to `[0.5/256, 255.5/256]` and sample `textureGrad(u_vtAtlas, vec3(localUV, float(slot)), dMdx * scale, dMdy * scale)`.
   - If no VT tile is resident, `sampleOrthoAt` seamlessly falls back to static `u_orthoMap` / `u_nearOrthoMap` / `u_fgOrthoMap`.

### 3.3 Occlusion-Aware Streaming & LRU Eviction (`tile_manager.js`)
- Every `140 ms`, `update()` casts a `22 x 14` sparse grid of rays against CPU DEM (`sampleHeightAt`, up to `260 km`, 96 steps) so occluded valleys behind foreground ridges are skipped while distant `100–200 km` peaks still trigger tile loads.
- Registers `targetZ` (priority `hitT * centerBias`), 4-neighbors for `hitT < 16 km`, a single `targetZ - 2` preview ancestor only when `targetZ` is missing, plus a `3x3` `z=15` ring around camera for instant 360° panning.
- **LRU (`_allocateSlot`)**: Protects tiles seen within last `8` updates or `2.5 s`; evicts max `ageSec * 4.0 + distKm * 1.5` and resets its `pageTableTex` cell to `65535`.
- **Seamless Background Auto-Recenter**: When flying past 55% of the active terrain radius (`maybeAutoRecenter`), the viewer requests a non-blocking background recenter (`skip_detail_ortho=true`, `save_cache=false`, sequence-guarded via `_gpu_recenter_seq`) and hands off live camera pose via WGS84 `enuToGeodetic` / `geodeticToEnu` without freezing frames.

### 3.4 Peak Visibility (GPU LOS)
- `isPointVisibleLOS` mirrors the raymarcher on CPU (`clear = pz - terrZ < -3.0 m` fails, stopping `max(80 m, 0.6% * dist)` before summit).
- `collectVisiblePoints` culls peaks within `550 m` of DEM walls (aligned with `edgeFade = smoothstep(80, 1600, edgeDist)`) and clamps label height to `[hSurf, hSurf + 25 m]`.

---

## 4. Codebase Map (GitHub Paths)

Base URL: `https://github.com/ychsin/dem/blob/main/`

| Functional Unit | GitHub Path | Key Symbols / Lines | Responsibility |
| :--- | :--- | :--- | :--- |
| **WebGL Fragment Shader (Raymarcher + VT Sampler)** | [`src/dem_renderer/viewer_static/gpu_viewer.js`](https://github.com/ychsin/dem/blob/main/src/dem_renderer/viewer_static/gpu_viewer.js#L102-L461) | `initShaders` (L102), `intersectBox2D` (L168), `sampleHeightAt` (L201), `sampleVirtualOrtho` (L226), `sampleOrthoAt` (L268), `shadeTerrain` (L297), `main` (L311–L458) | Full-screen raymarcher, Earth curvature, binary refinement, grazing AA, uniform-flow `dFdx/dFdy`, VT page-table lookup, haze & edge fade |
| **GPU Frame Loop & Quality Uniforms** | [`src/dem_renderer/viewer_static/gpu_viewer.js`](https://github.com/ychsin/dem/blob/main/src/dem_renderer/viewer_static/gpu_viewer.js#L1265-L1360) | `getVtPixelScale` (L1265), `renderFrame` (L1278) | Quality presets (`high`/`auto`/`perf`), step uniforms (`u_max_steps`, `u_step_factor`, `u_min_step_factor`), `autoScale`-invariant `u_vt_pixel_scale` |
| **GPU Peak LOS & Overlay** | [`src/dem_renderer/viewer_static/gpu_viewer.js`](https://github.com/ychsin/dem/blob/main/src/dem_renderer/viewer_static/gpu_viewer.js#L1819-L1930) | `isPointVisibleLOS` (L1819), `collectVisiblePoints` (L1854) | Clearance-adaptive CPU LOS occlusion check, DEM wall culling, summit height clamping |
| **Virtual Texture Pool & Streaming Manager** | [`src/dem_renderer/viewer_static/tile_manager.js`](https://github.com/ychsin/dem/blob/main/src/dem_renderer/viewer_static/tile_manager.js#L7-L550) | `OrthoVirtualTexture` (L7), `_initGL` (L67), `_allocateSlot` (L252), `_generateLayerMipmaps` (L284), `_uploadTileBitmap` (L312), `update` (L366), `_fetchTile` (L505) | `TEXTURE_2D_ARRAY` atlas + `R16UI` page table, sparse 22x14 occlusion raycast, age+distance LRU eviction, FBO mipmap blitting, async fetch & `bitmap.close()` |
| **Backend Tile Proxy Endpoint** | [`src/dem_renderer/viewer_server.py`](https://github.com/ychsin/dem/blob/main/src/dem_renderer/viewer_server.py#L153-L185) | `/api/tile/ortho/{z}/{x}/{y}.jpg?src=...` (L153) | Serves cached 256x256 JPEG tiles with `Cache-Control` headers for browser `force-cache` |
| **Multi-Provider Tile Fetcher & Disk Cache** | [`src/dem_renderer/imagery.py`](https://github.com/ychsin/dem/blob/main/src/dem_renderer/imagery.py#L151) | `fetch_tile_jpeg_bytes` (L151) | Regional routing (`esri`, `nlsc`, `gsi`, `auto`), single-flight dedup, local disk cache |
| **GPU Terrain Pack Builder (DEM + Patches)** | [`src/dem_renderer/gpu_terrain.py`](https://github.com/ychsin/dem/blob/main/src/dem_renderer/gpu_terrain.py#L148) | `build_gpu_terrain` (L148), `build_gpu_fg_patch` (L484), `build_gpu_near_patch` (L520) | Packages `R32F` global/near heightmaps and fallback orthophoto patches into binary payloads |
| **VT & GPU Runtime Config** | [`config/dem_sources.yaml`](https://github.com/ychsin/dem/blob/main/config/dem_sources.yaml#L22-L28) & [`src/dem_renderer/dem/registry.py`](https://github.com/ychsin/dem/blob/main/src/dem_renderer/dem/registry.py#L34-L95) | `vt_max_layers`, `vt_max_zoom`, `vt_zoom_bias`, `vt_max_concurrent`, `vt_default_source` | YAML-configurable VT pool sizing, zoom bias, concurrency, and default provider |

---

## 5. Key Invariants & Agent Pitfalls

When modifying or porting this architecture, preserve these invariants:
1. **Shader / CPU Zoom Formula Parity**: `sampleVirtualOrtho` (`gpu_viewer.js`) and `update()` (`tile_manager.js`) **must** compute `desiredZ` from the exact same `autoScale`-invariant `getVtPixelScale()` and `zoomBias`. Any mismatch causes the shader to request zoom levels that `tile_manager.js` never fetches.
2. **Uniform Control Flow for `dFdx/dFdy`**: Never compute `dFdx`/`dFdy` inside a divergent `if (hit)` branch; compute derivatives unconditionally and clamp across depth discontinuities (`dTdx > dtThresh`) before passing to `textureGrad`.
3. **Half-Texel Tile Border Clamping**: Always clamp `localUV` to `[0.5 / 256.0, 255.5 / 256.0]` inside `TEXTURE_2D_ARRAY` layers so linear/anisotropic filtering never bleeds across tile borders.
4. **Long-Range Raymarch Budget vs. Tunneling**: Keep `maxStep` high (`~1800 m`) for valley traversal and `minStep` capped (`<= 35 m`) near ridges; scaling `minStep` linearly without a cap tunnels through sharp distant peaks (`> 60 km`).
5. **Edge Fade & Label Culling Sync**: Any change to `edgeFade` in `shadeTerrain()` must stay aligned with the `edgeDist` cutoff in `collectVisiblePoints()` so peak labels never float on sky-faded DEM borders.

