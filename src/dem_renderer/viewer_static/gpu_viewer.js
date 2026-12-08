/**
 * WebGL 2.0 Real-time GPU Terrain Ray Marcher
 * Executes 60 FPS heightfield raymarching with NLSC orthophoto texturing,
 * Earth curvature, atmospheric haze, and 6-DOF interactive camera flight.
 */

class GPUViewer {
  constructor(canvas, hudElement, overlayCanvas = null) {
    this.canvas = canvas;
    this.hud = hudElement;
    if (!overlayCanvas && typeof document !== "undefined") {
      overlayCanvas = document.getElementById("gpuOverlayCanvas");
      if (!overlayCanvas && canvas && canvas.parentElement) {
        overlayCanvas = document.createElement("canvas");
        overlayCanvas.id = "gpuOverlayCanvas";
        overlayCanvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;z-index:3;pointer-events:none;";
        canvas.parentElement.appendChild(overlayCanvas);
      }
    }
    this.overlayCanvas = overlayCanvas;
    this.overlayCtx = overlayCanvas ? overlayCanvas.getContext("2d") : null;
    this.gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    if (!this.gl) {
      throw new Error("WebGL 2.0 is not supported on this browser/GPU.");
    }

    this.program = null;
    this.quadVao = null;
    this.heightTex = null;
    this.nearHeightTex = null;
    this.orthoTex = null;
    this.nearOrthoTex = null;
    this.fgOrthoTex = null;
    this.vt = null;
    this.tileSource = "esri";
    this._userSelectedTileSource = false;
    this.anisoExt = null;
    this.maxTexSize = this.gl.getParameter(this.gl.MAX_TEXTURE_SIZE) || 4096;
    this.qualityMode = "auto";
    this.autoScale = 1.0;
    this.isLoadingTerrain = false;
    this.loadingBanner = "";
    this.autoStreamEnabled = true;
    this.isStreamingPatch = false;
    this.streamStatusText = "";
    this.isAutoRecentering = false;
    this._recenterEpoch = 0;
    this._lastAutoRecenterCheckTime = 0;
    this._lastAutoRecenterDoneTime = 0;
    this._lastAutoRecenterFailTime = 0;
    this._autoRecenterStatusText = "";
    this._lastCamMoveTime = 0;
    this._lastStreamCheckTime = 0;
    this._lastStreamFailureTime = 0;
    this.farHeightData = null;
    this.nearHeightData = null;

    this.meta = null;
    this.isRunning = false;
    this.isIdle = false;
    this.needsRender = true;
    this._rafId = null;
    this._idleTimeoutMs = 500;
    this._lastActiveTime = performance.now();
    this._lastClientW = 0;
    this._lastClientH = 0;
    this._lastMetaNotify = 0;
    this.fps = 60;
    this.lastFrameTime = performance.now();
    this.frameCount = 0;
    this._activeTimeMs = 0;
    this.lastFpsUpdate = performance.now();

    this.camPos = [0.0, 0.0, 3860.0];
    this.azimuth = 185.0 * (Math.PI / 180.0);
    this.elevation = 0.0;
    this.hfov = 65.0 * (Math.PI / 180.0);
    this.eqVfov = 45.0 * (Math.PI / 180.0);
    this.projection = 0;
    this.safeFrame = { enabled: true, width: 1920, height: 1080 };

    this.keys = {};
    this.isDragging = false;
    this.lastMouseX = 0;
    this.lastMouseY = 0;
    this.moveSpeed = 480.0;

    this.peaks = [];
    this.showPoints = true;
    this.enabledGrades = new Set([1, 2, 3, 4, 5]);
    this.includeLost = false;
    this.hoverMouse = null;
    this._hoveredPeakKey = "";
    this._lastOverlayKey = "";
    this._visibleScreenPoints = [];

    this.initShaders();
    this.initQuad();
    this.initControls();
  }

  initShaders() {
    const gl = this.gl;
    const vsSource = `#version 300 es
    in vec2 a_position;
    out vec2 v_uv;
    void main() {
      v_uv = a_position * 0.5 + 0.5;
      gl_Position = vec4(a_position, 0.0, 1.0);
    }`;

    const fsSource = `#version 300 es
    precision highp float;
    precision highp sampler2D;
    precision highp sampler2DArray;
    precision highp usampler2DArray;

    in vec2 v_uv;
    out vec4 fragColor;

    uniform vec3 u_camera_pos;
    uniform float u_azimuth;
    uniform float u_elevation;
    uniform float u_hfov;
    uniform float u_vfov;
    uniform float u_aspect;
    uniform int u_projection;

    uniform vec4 u_bounds;
    uniform vec4 u_near_bounds;
    uniform vec4 u_fg_bounds;
    uniform int u_has_near_height;
    uniform int u_has_near_ortho;
    uniform int u_has_fg_ortho;
    uniform vec2 u_z_bounds;
    uniform float u_r_eff;
    uniform float u_step_factor;
    uniform float u_min_step_factor;
    uniform float u_slope_bound;
    uniform float u_pixel_scale;
    uniform int u_max_steps;

    uniform float u_haze_distance;
    uniform float u_haze_density;
    uniform float u_haze_max_opacity;
    uniform vec3 u_haze_color;

    uniform vec3 u_sky_horizon;
    uniform vec3 u_sky_zenith;
    uniform vec3 u_sky_below;

    uniform sampler2D u_heightMap;
    uniform sampler2D u_nearHeightMap;
    uniform sampler2D u_orthoMap;
    uniform sampler2D u_nearOrthoMap;
    uniform sampler2D u_fgOrthoMap;

    uniform int u_vt_enabled;
    uniform int u_vt_max_zoom;
    uniform float u_vt_zoom_bias;
    uniform float u_vt_pixel_scale;
    uniform vec2 u_vt_origin_rad;
    uniform vec2 u_vt_inv_radii;
    uniform ivec2 u_vt_pt_origin[7];
    uniform sampler2DArray u_vtAtlas;
    uniform usampler2DArray u_vtPageTable;

    bool intersectBox2D(vec2 ro, vec2 rd, vec2 bMin, vec2 bMax, out float tEnter, out float tExit) {
      vec2 safeD = vec2(abs(rd.x) < 1e-5 ? (rd.x < 0.0 ? -1e-5 : 1e-5) : rd.x,
                        abs(rd.y) < 1e-5 ? (rd.y < 0.0 ? -1e-5 : 1e-5) : rd.y);
      vec2 invD = 1.0 / safeD;
      vec2 t0 = (bMin - ro) * invD;
      vec2 t1 = (bMax - ro) * invD;
      vec2 tSmall = min(t0, t1);
      vec2 tBig = max(t0, t1);
      tEnter = max(max(tSmall.x, tSmall.y), 0.0);
      tExit = min(tBig.x, tBig.y);
      return tExit > tEnter;
    }

    float boxBlendWeight(vec2 uv) {
      float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
      return smoothstep(0.0, 0.06, edge);
    }

    float sampleHeightTex(sampler2D tex, vec2 uv) {
      vec2 size = vec2(textureSize(tex, 0));
      vec2 pos = clamp(uv, 0.0, 1.0) * (size - 1.0);
      ivec2 p0 = ivec2(floor(pos));
      ivec2 p1 = min(p0 + ivec2(1, 1), ivec2(size) - 1);
      vec2 f = fract(pos);

      float h00 = texelFetch(tex, ivec2(p0.x, p0.y), 0).r;
      float h10 = texelFetch(tex, ivec2(p1.x, p0.y), 0).r;
      float h01 = texelFetch(tex, ivec2(p0.x, p1.y), 0).r;
      float h11 = texelFetch(tex, ivec2(p1.x, p1.y), 0).r;

      return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
    }

    float sampleHeightAt(vec2 pxy) {
      vec2 farUV = (pxy - u_bounds.xy) / (u_bounds.zw - u_bounds.xy);
      if (u_has_near_height == 1) {
        vec2 nearUV = (pxy - u_near_bounds.xy) / (u_near_bounds.zw - u_near_bounds.xy);
        float w = boxBlendWeight(nearUV);
        if (w >= 0.999) {
          return sampleHeightTex(u_nearHeightMap, nearUV);
        }
        if (w > 0.0) {
          float hNear = sampleHeightTex(u_nearHeightMap, nearUV);
          float hFar = sampleHeightTex(u_heightMap, farUV);
          return mix(hFar, hNear, w);
        }
      }
      return sampleHeightTex(u_heightMap, farUV);
    }

    vec3 sampleOrthoTexGrad(sampler2D tex, vec2 uv, vec2 dUVdx, vec2 dUVdy) {
      vec2 clamped = clamp(uv, 0.0, 1.0);
      vec2 texSize = vec2(textureSize(tex, 0));
      vec2 scale = (texSize - 1.0) / texSize;
      vec2 orthoUV = clamped * scale + 0.5 / texSize;
      return textureGrad(tex, orthoUV, dUVdx * scale, dUVdy * scale).rgb;
    }

    bool sampleVirtualOrtho(vec2 pxy, float tHit, vec2 dPdx, vec2 dPdy, out vec3 vtCol) {
      if (u_vt_enabled == 0) return false;
      const float PI = 3.14159265358979323846;
      const float INV_2PI = 0.15915494309189533577;
      float lat = clamp(u_vt_origin_rad.x + pxy.y * u_vt_inv_radii.x, -1.4844, 1.4844);
      float cosLat = max(0.05, cos(lat));
      float lon = u_vt_origin_rad.y + (pxy.x * u_vt_inv_radii.y) / cosLat;

      float mercX = (lon + PI) * INV_2PI;
      float mercY = 0.5 - log(tan(0.7853981633974483 + 0.5 * lat)) * INV_2PI;

      float dMx_dE = (u_vt_inv_radii.y / cosLat) * INV_2PI;
      float dMy_dN = -(u_vt_inv_radii.x / cosLat) * INV_2PI;
      vec2 dMdx = vec2(dPdx.x * dMx_dE, dPdx.y * dMy_dN);
      vec2 dMdy = vec2(dPdy.x * dMx_dE, dPdy.y * dMy_dN);

      // Select zoom level from autoScale-invariant isotropic distance footprint (exact match with tile_manager.js),
      // configured via dem_sources.yaml (vt_zoom_bias / vt_max_zoom); invariant under pure camera rotation!
      float isoMeters = max(0.4, tHit * u_vt_pixel_scale);
      float isoFootprint = isoMeters * 0.9 * dMx_dE * 256.0;
      int maxZ = clamp(u_vt_max_zoom, 11, 17);
      int desiredZ = clamp(int(round(-log2(max(isoFootprint, 1e-9)) + u_vt_zoom_bias)), 11, maxZ);

      for (int z = 17; z >= 11; z--) {
        if (z > desiredZ) continue;
        int zi = z - 11;
        float scale = exp2(float(z));
        vec2 tf = vec2(mercX, mercY) * scale;
        ivec2 ti = ivec2(floor(tf));
        ivec2 rel = ti - u_vt_pt_origin[zi];
        if (rel.x >= 0 && rel.y >= 0 && rel.x < 512 && rel.y < 512) {
          uint slot = texelFetch(u_vtPageTable, ivec3(rel.x, rel.y, zi), 0).r;
          if (slot != 65535u) {
            vec2 localUV = clamp(tf - vec2(ti), 0.5 / 256.0, 255.5 / 256.0);
            vtCol = textureGrad(u_vtAtlas, vec3(localUV, float(slot)), dMdx * scale, dMdy * scale).rgb;
            return true;
          }
        }
      }
      return false;
    }

    vec3 sampleOrthoAt(vec2 pxy, float tHit, vec2 dPdx, vec2 dPdy) {
      vec3 vtCol;
      if (sampleVirtualOrtho(pxy, tHit, dPdx, dPdy, vtCol)) {
        return vtCol;
      }
      vec2 farSpan = u_bounds.zw - u_bounds.xy;
      vec2 farUV = (pxy - u_bounds.xy) / farSpan;
      vec3 col = sampleOrthoTexGrad(u_orthoMap, farUV, dPdx / farSpan, dPdy / farSpan);
      if (u_has_near_ortho == 1) {
        vec2 nearSpan = u_near_bounds.zw - u_near_bounds.xy;
        vec2 nearUV = (pxy - u_near_bounds.xy) / nearSpan;
        float nw = boxBlendWeight(nearUV);
        if (nw > 0.0) {
          vec3 nearCol = sampleOrthoTexGrad(u_nearOrthoMap, nearUV, dPdx / nearSpan, dPdy / nearSpan);
          col = mix(col, nearCol, nw);
        }
      }
      if (u_has_fg_ortho == 1) {
        vec2 fgSpan = u_fg_bounds.zw - u_fg_bounds.xy;
        vec2 fgUV = (pxy - u_fg_bounds.xy) / fgSpan;
        float fw = boxBlendWeight(fgUV);
        if (fw > 0.0) {
          vec3 fgCol = sampleOrthoTexGrad(u_fgOrthoMap, fgUV, dPdx / fgSpan, dPdy / fgSpan);
          col = mix(col, fgCol, fw);
        }
      }
      return col;
    }

    vec3 shadeTerrain(vec3 pHit, float tHit, vec3 skyCol, vec2 dPdx, vec2 dPdy) {
      vec3 orthoColor = sampleOrthoAt(pHit.xy, tHit, dPdx, dPdy);
      if (u_haze_distance > 0.0 && u_haze_density > 0.0) {
        float haze = 1.0 - exp(-(tHit * u_haze_density) / u_haze_distance);
        haze = clamp(haze, 0.0, u_haze_max_opacity);
        orthoColor = mix(orthoColor, u_haze_color, haze);
      }
      // World-space fade near DEM box walls (camera-position & view-angle invariant)
      vec2 distToWall = min(pHit.xy - u_bounds.xy, u_bounds.zw - pHit.xy);
      float edgeDist = min(distToWall.x, distToWall.y);
      float edgeFade = smoothstep(80.0, 1600.0, edgeDist);
      return mix(skyCol, orthoColor, edgeFade);
    }

    void main() {
      vec3 f = vec3(sin(u_azimuth) * cos(u_elevation), cos(u_azimuth) * cos(u_elevation), sin(u_elevation));
      vec3 r = vec3(cos(u_azimuth), -sin(u_azimuth), 0.0);
      vec3 u = vec3(-sin(u_azimuth) * sin(u_elevation), -cos(u_azimuth) * sin(u_elevation), cos(u_elevation));

      vec3 rd;
      if (u_projection == 1) {
        float yaw = (v_uv.x - 0.5) * u_hfov;
        float pitch = clamp(u_elevation + (v_uv.y - 0.5) * u_vfov, -1.569, 1.569);
        float a = u_azimuth + yaw;
        rd = normalize(vec3(sin(a) * cos(pitch), cos(a) * cos(pitch), sin(pitch)));
      } else {
        vec2 ndc = (v_uv - 0.5) * 2.0;
        float tanHalfH = tan(u_hfov * 0.5);
        float tanHalfV = tanHalfH / u_aspect;
        rd = normalize(f + ndc.x * tanHalfH * r + ndc.y * tanHalfV * u);
      }

      vec3 ro = u_camera_pos;

      vec3 skyCol;
      float du = rd.z;
      if (du >= 0.0) {
        skyCol = mix(u_sky_horizon, u_sky_zenith, pow(clamp(du, 0.0, 1.0), 0.55));
      } else {
        skyCol = mix(u_sky_horizon, u_sky_below, clamp(-du * 4.0, 0.0, 1.0));
      }

      float zCeiling = u_z_bounds.y + 120.0;
      float tEnter = 0.0;
      float tExit = 0.0;
      bool canHit = !(ro.z > zCeiling && rd.z >= 0.0)
        && intersectBox2D(ro.xy, rd.xy, u_bounds.xy, u_bounds.zw, tEnter, tExit)
        && tExit > tEnter;

      float t = max(1.0, tEnter);
      if (canHit && ro.z > zCeiling && rd.z < -1e-5) {
        float tTop = (zCeiling - ro.z) / rd.z;
        t = max(t, tTop);
        if (t > tExit) canHit = false;
      }

      float horizSpeed = length(rd.xy);
      float closeRate = max(0.35, u_slope_bound * horizSpeed - rd.z);

      bool hit = false;
      float tPrev = t;
      float hPrev = 1.0;
      float tHit = tExit;

      // Sub-pixel silhouette anti-aliasing tracker (1-pixel cone coverage along grazing ridges)
      float bestGrazeCov = 0.0;
      float bestGrazeT = -1.0;
      vec3 bestGrazePos = vec3(0.0);

      if (canHit) {
        for (int i = 0; i < 1200; i++) {
          if (i >= u_max_steps) break;
          vec3 p = ro + t * rd;
          if (rd.z >= 0.0 && p.z > zCeiling) break;

          float r2 = p.x * p.x + p.y * p.y;
          float elevCurv = sampleHeightAt(p.xy) - r2 / (2.0 * u_r_eff);
          float hDiff = p.z - elevCurv;

          if (hDiff <= 0.0) {
            hit = true;
            float ta = tPrev;
            float tb = t;
            float ha = hPrev;
            float hb = hDiff;
            for (int k = 0; k < 8; k++) {
              float tm = (ta + tb) * 0.5;
              vec3 pm = ro + tm * rd;
              float r2m = pm.x * pm.x + pm.y * pm.y;
              float emCurv = sampleHeightAt(pm.xy) - r2m / (2.0 * u_r_eff);
              float hm = pm.z - emCurv;
              if (hm <= 0.0) {
                tb = tm;
                hb = hm;
              } else {
                ta = tm;
                ha = hm;
              }
            }
            float frac = clamp(ha / max(1e-4, ha - hb), 0.0, 1.0);
            tHit = mix(ta, tb, frac);
            break;
          }

          // Record grazing ridge silhouette within 1 screen pixel of the ray center
          if (t > 20.0) {
            float pxH = t * u_pixel_scale;
            if (hDiff < pxH) {
              float cov = clamp(1.0 - hDiff / max(pxH, 1e-4), 0.0, 1.0);
              bool sameRidge = (bestGrazeT > 0.0 && (t - bestGrazeT) < max(300.0, bestGrazeT * 0.05));
              if (bestGrazeT < 0.0 || (sameRidge && cov > bestGrazeCov) || (!sameRidge && cov > bestGrazeCov + 0.2)) {
                bestGrazeCov = cov;
                bestGrazeT = t;
                bestGrazePos = p;
              }
            }
          }

          if (t >= tExit) break;

          tPrev = t;
          hPrev = hDiff;

          // Clearance-adaptive Lipschitz stepping: leap across valleys, cap minStep <= 35m so sharp far peaks never tunnel
          float minStep = min(35.0, max(2.5, t * u_min_step_factor));
          float maxStep = clamp(t * u_step_factor, 80.0, 1800.0);
          float safeStep = hDiff / closeRate;
          float stepSize = clamp(safeStep, minStep, maxStep);
          t = min(t + stepSize, tExit);
        }
      }

      // Compute uniform-control-flow derivatives so 2x2 silhouette quads never corrupt mipmap LOD
      vec3 pHit = ro + tHit * rd;
      float depthForGrad = hit ? tHit : -1.0e6;
      vec2 dPdx = dFdx(pHit.xy);
      vec2 dPdy = dFdy(pHit.xy);
      float dTdx = abs(dFdx(depthForGrad));
      float dTdy = abs(dFdy(depthForGrad));

      vec3 bgCol = skyCol;
      if (hit) {
        float pxMeters = max(1.0, tHit * u_pixel_scale);
        float dtThresh = max(150.0, tHit * 0.12);
        float maxGrad2 = max(pxMeters * 6.0, 20.0);
        maxGrad2 *= maxGrad2;
        if (dTdx > dtThresh || dTdy > dtThresh || dot(dPdx, dPdx) > maxGrad2 || dot(dPdy, dPdy) > maxGrad2) {
          dPdx = vec2(pxMeters, 0.0);
          dPdy = vec2(0.0, pxMeters);
        }
        bgCol = shadeTerrain(pHit, tHit, skyCol, dPdx, dPdy);
      }

      // Composite 1-pixel grazing ridge AA only on real silhouettes (separated in depth or against sky)
      if (bestGrazeCov > 0.001 && (!hit || (tHit - bestGrazeT) > max(150.0, bestGrazeT * 0.06))) {
        float gPx = max(1.0, bestGrazeT * u_pixel_scale);
        vec3 grazeCol = shadeTerrain(bestGrazePos, bestGrazeT, skyCol, vec2(gPx, 0.0), vec2(0.0, gPx));
        bgCol = mix(bgCol, grazeCol, bestGrazeCov);
      }

      fragColor = vec4(bgCol, 1.0);
    }`;

    this.program = this.createProgram(vsSource, fsSource);
  }


  createShader(type, source) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const err = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Shader compile error: ${err}`);
    }
    return shader;
  }

  createProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = this.createShader(gl.VERTEX_SHADER, vsSrc);
    const fs = this.createShader(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`Program link error: ${gl.getProgramInfoLog(prog)}`);
    }
    return prog;
  }

  initQuad() {
    const gl = this.gl;
    this.quadVao = gl.createVertexArray();
    gl.bindVertexArray(this.quadVao);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    const verts = new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

    const posLoc = gl.getAttribLocation(this.program, "a_position");
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);
  }

  hasActiveMovementKeys() {
    const k = this.keys;
    return !!(
      k["w"] || k["s"] || k["a"] || k["d"] || k["e"] || k["q"] || k["c"] || k[" "] ||
      k["arrowup"] || k["arrowdown"] || k["arrowleft"] || k["arrowright"]
    );
  }

  requestRender(markActivity = true) {
    this.needsRender = true;
    const now = performance.now();
    if (markActivity) {
      this._lastActiveTime = now;
    }
    if (this.isRunning && this._rafId === null) {
      this.isIdle = false;
      this.lastFrameTime = now;
      this.lastFpsUpdate = now;
      this.frameCount = 0;
      this._activeTimeMs = 0;
      this._rafId = requestAnimationFrame(() => this.renderLoop());
    }
  }

  initControls() {
    const isTypingTarget = (el) => {
      if (!el || !el.tagName) return false;
      const tag = el.tagName.toLowerCase();
      return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
    };

    window.addEventListener("keydown", (e) => {
      if (isTypingTarget(e.target)) return;
      const key = e.key.toLowerCase();
      this.keys[key] = true;
      if (this.hasActiveMovementKeys()) {
        this.requestRender(true);
      }
    });
    window.addEventListener("keyup", (e) => {
      this.keys[e.key.toLowerCase()] = false;
    });
    window.addEventListener("blur", () => {
      this.keys = {};
      this.isDragging = false;
    });

    this.canvas.addEventListener("mousedown", (e) => {
      if (e.button === 0) {
        this.isDragging = true;
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;
        this.requestRender(true);
      }
    });

    window.addEventListener("mousemove", (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastMouseX;
      const dy = e.clientY - this.lastMouseY;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;

      const sensitivity = 0.0035 * (this.hfov / (65.0 * (Math.PI / 180.0)));
      this.azimuth += dx * sensitivity;
      this.elevation -= dy * sensitivity;
      const elLimit = 85.0 * (Math.PI / 180.0);
      this.elevation = Math.max(-elLimit, Math.min(elLimit, this.elevation));
      this.requestRender(true);
    });

    window.addEventListener("mouseup", () => {
      this.isDragging = false;
    });

    this.canvas.addEventListener("mousemove", (e) => {
      if (this.isDragging) return;
      const rect = this.canvas.getBoundingClientRect();
      this.hoverMouse = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      this.updateHoverHighlight();
    });

    this.canvas.addEventListener("mouseleave", () => {
      this.hoverMouse = null;
      this.updateHoverHighlight();
    });

    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const zoomFactor = e.deltaY > 0 ? 1.08 : 0.92;
      const maxHfovRad = (this.projection === 1 ? 360.0 : 115.0) * (Math.PI / 180.0);
      this.hfov = Math.max(10.0 * (Math.PI / 180.0), Math.min(maxHfovRad, this.hfov * zoomFactor));
      this.requestRender(true);
    }, { passive: false });

    window.addEventListener("resize", () => {
      if (this.isRunning) this.requestRender(true);
    });
    if (typeof ResizeObserver !== "undefined" && this.canvas) {
      this._resizeObs = new ResizeObserver(() => {
        if (this.isRunning) this.requestRender(true);
      });
      this._resizeObs.observe(this.canvas);
    }
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", () => {
        if (!document.hidden && this.isRunning) {
          this.requestRender(false);
        }
      });
    }
  }

  _initVirtualTexture(vtCfg = null) {
    if (typeof window === "undefined" || typeof window.OrthoVirtualTexture !== "function") return;
    const cfg = vtCfg && typeof vtCfg === "object" ? vtCfg : {};
    if (!this._userSelectedTileSource && cfg.default_source && ["esri", "auto", "nlsc", "gsi"].includes(cfg.default_source)) {
      this.tileSource = cfg.default_source;
    }
    const reqLayers = cfg.max_layers != null ? Math.round(Number(cfg.max_layers)) : 1024;
    if (this.vt) {
      if (this.vt.requestedLayers === reqLayers) {
        this.vt.configure(cfg);
        return;
      }
      this.vt.dispose();
      this.vt = null;
    }
    this.vt = new window.OrthoVirtualTexture(this.gl, this.anisoExt, {
      source: this.tileSource,
      maxLayers: reqLayers,
      maxZoom: cfg.max_zoom != null ? Number(cfg.max_zoom) : 17,
      zoomBias: cfg.zoom_bias != null ? Number(cfg.zoom_bias) : 1.0,
      maxConcurrent: cfg.max_concurrent != null ? Number(cfg.max_concurrent) : 10,
    });
    let lastHudT = 0;
    this.vt._onTileUploaded = () => {
      if (!this.isRunning) return;
      this.requestRender(false);
      const now = performance.now();
      if (now - lastHudT > 220) {
        lastHudT = now;
        this.updateHUD();
      }
    };
  }

  ensureGlExtensions(vtCfg = null) {
    if (!this._glExtReady) {
      const gl = this.gl;
      gl.getExtension("OES_texture_float_linear");
      gl.getExtension("EXT_color_buffer_float");
      this.anisoExt =
        gl.getExtension("EXT_texture_filter_anisotropic") ||
        gl.getExtension("MOZ_EXT_texture_filter_anisotropic") ||
        gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic");
      this._glExtReady = true;
    }
    if (!this.vt || vtCfg) {
      this._initVirtualTexture(vtCfg);
    }
  }

  async loadScene() {
    this.updateHUD("載入 GPU 地形資料中...");
    const metaResp = await fetch("/api/gpu/metadata");
    if (!metaResp.ok) {
      const errText = await metaResp.text();
      let msg = `HTTP ${metaResp.status}`;
      try { msg = JSON.parse(errText).error || msg; } catch {}
      throw new Error(msg);
    }
    const meta = await metaResp.json();
    this.ensureGlExtensions(meta.virtual_texture || null);

    this.updateHUD("載入多層高解析 DEM 與航照圖磚 (2m/6m/22.5m)...");
    const assets = await this.fetchTerrainAssets(meta);

    const cam = meta.camera || {};
    this.azimuth = (cam.azimuth_deg || 185.0) * (Math.PI / 180.0);
    this.elevation = (cam.elevation_deg || 0.0) * (Math.PI / 180.0);
    this.projection = cam.projection === "equirectangular" ? 1 : 0;
    const maxHfov = this.projection === 1 ? 360.0 : 115.0;
    this.hfov = Math.max(10.0, Math.min(maxHfov, cam.hfov_deg || 65.0)) * (Math.PI / 180.0);
    if (cam.vfov_deg != null && !isNaN(cam.vfov_deg)) {
      this.eqVfov = Math.max(10.0, Math.min(180.0, Number(cam.vfov_deg))) * (Math.PI / 180.0);
    }

    this.commitTerrainAssets(meta, assets, [0.0, 0.0, cam.altitude_msl_m || 3860.0]);

    this.isRunning = true;
    this.requestRender(true);
  }

  resume() {
    if (!this.meta) return false;
    this.isRunning = true;
    this.isIdle = false;
    this._lastOverlayKey = "";
    this.updateHUD();
    this.requestRender(true);
    this.notifyMetaBox(true);
    return true;
  }

  setSafeFrame(opts = {}) {
    if (opts.enabled != null) this.safeFrame.enabled = Boolean(opts.enabled);
    if (opts.width != null && opts.width > 0) this.safeFrame.width = Math.round(Number(opts.width));
    if (opts.height != null && opts.height > 0) this.safeFrame.height = Math.round(Number(opts.height));
    if (opts.eqVfovDeg != null && !isNaN(opts.eqVfovDeg)) {
      this.eqVfov = Math.max(10.0, Math.min(180.0, Number(opts.eqVfovDeg))) * (Math.PI / 180.0);
    }
    this._lastOverlayKey = "";
    if (this.isRunning && this.meta) {
      this.requestRender(false);
      this.renderOverlay(true);
      this.notifyMetaBox(true);
    }
  }

  computeOutputFrame(cssW, cssH) {
    const cw = Math.max(1, cssW);
    const ch = Math.max(1, cssH);
    const canvasAspect = cw / ch;
    const outW = Math.max(1, this.safeFrame.width || 1920);
    const outH = Math.max(1, this.safeFrame.height || 1080);
    const outAspect = outW / outH;

    if (this.projection === 1) {
      const eqHfov = Math.max(10.0 * (Math.PI / 180.0), Math.min(2.0 * Math.PI, this.hfov));
      const targetVfov = Math.max(10.0 * (Math.PI / 180.0), Math.min(Math.PI, this.eqVfov || (eqHfov / outAspect)));
      const canvasEqVfov = Math.min(Math.PI, Math.max(targetVfov, eqHfov / canvasAspect));
      const rectW = cw;
      const rectH = ch * (targetVfov / canvasEqVfov);
      return {
        x: 0,
        y: (ch - rectH) * 0.5,
        w: rectW,
        h: rectH,
        frameHfovDeg: eqHfov * (180.0 / Math.PI),
        frameVfovDeg: targetVfov * (180.0 / Math.PI),
        canvasEqVfovRad: canvasEqVfov,
      };
    }

    let rectW, rectH;
    if (outAspect >= canvasAspect) {
      rectW = cw;
      rectH = cw / outAspect;
    } else {
      rectH = ch;
      rectW = ch * outAspect;
    }
    const tanHCanvas = Math.tan(this.hfov * 0.5);
    const tanHFrame = tanHCanvas * (rectW / cw);
    const tanVFrame = (tanHCanvas / canvasAspect) * (rectH / ch);
    return {
      x: (cw - rectW) * 0.5,
      y: (ch - rectH) * 0.5,
      w: rectW,
      h: rectH,
      frameHfovDeg: 2.0 * Math.atan(tanHFrame) * (180.0 / Math.PI),
      frameVfovDeg: 2.0 * Math.atan(tanVFrame) * (180.0 / Math.PI),
      canvasEqVfovRad: Math.PI,
    };
  }

  async fetchTerrainAssets(meta) {
    const ts = Date.now();
    const loadImage = (url) => new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = reject;
      im.src = url;
    });

    const useVt = Boolean(this.vt && this.vt.ready);
    const tasks = [
      fetch(`/api/gpu/height.bin?_t=${ts}`).then((r) => {
        if (!r.ok) throw new Error(`載入高程資料失敗: HTTP ${r.status}`);
        return r.arrayBuffer();
      }),
      loadImage(`/api/gpu/texture.jpg?_t=${ts}`),
      meta.near_bounds && meta.near_bounds.nx
        ? fetch(`/api/gpu/near_height.bin?_t=${ts}`).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null)
        : Promise.resolve(null),
      !useVt && meta.near_bounds && meta.near_bounds.tex_nx
        ? loadImage(`/api/gpu/near_texture.jpg?_t=${ts}`).catch(() => null)
        : Promise.resolve(null),
      !useVt && meta.fg_bounds && meta.fg_bounds.tex_nx
        ? loadImage(`/api/gpu/fg_texture.jpg?_t=${ts}`).catch(() => null)
        : Promise.resolve(null),
    ];

    const [hBuf, farImg, nearHBuf, nearImg, fgImg] = await Promise.all(tasks);
    return {
      farHeightData: new Float32Array(hBuf),
      nearHeightData: nearHBuf ? new Float32Array(nearHBuf) : null,
      farImg,
      nearImg,
      fgImg,
    };
  }

  commitTerrainAssets(meta, assets, newCamPos = null) {
    const gl = this.gl;
    [this.heightTex, this.nearHeightTex, this.orthoTex, this.nearOrthoTex, this.fgOrthoTex].forEach((t) => {
      if (t) gl.deleteTexture(t);
    });

    this.farHeightData = assets.farHeightData;
    this.nearHeightData = assets.nearHeightData;
    this.heightTex = this.uploadHeightTexture(this.farHeightData, meta.bounds.nx, meta.bounds.ny);
    this.nearHeightTex = this.nearHeightData
      ? this.uploadHeightTexture(this.nearHeightData, meta.near_bounds.nx, meta.near_bounds.ny)
      : null;

    this.orthoTex = this.uploadOrthoTexture(assets.farImg);
    this.nearOrthoTex = assets.nearImg ? this.uploadOrthoTexture(assets.nearImg) : null;
    this.fgOrthoTex = assets.fgImg ? this.uploadOrthoTexture(assets.fgImg) : null;

    this.meta = meta;
    if (this._defaultHazeDensity == null && meta.shading && meta.shading.haze_density != null) {
      this._defaultHazeDensity = Number(meta.shading.haze_density);
    }
    this.peaks = meta.points || [];
    if (newCamPos) {
      this.camPos[0] = newCamPos[0];
      this.camPos[1] = newCamPos[1];
      this.camPos[2] = newCamPos[2];
    }
    if (meta.virtual_texture) {
      this.ensureGlExtensions(meta.virtual_texture);
    }
    if (this.vt && this.vt.ready && meta.enu_origin) {
      this.vt.setOrigin(meta.enu_origin.lat, meta.enu_origin.lon);
      if (this.autoStreamEnabled) {
        this.vt.update(this, performance.now(), true);
      }
    }
    this._lastOverlayKey = "";
    this.frameCount = 0;
    this._activeTimeMs = 0;
    this.lastFrameTime = performance.now();
    this.lastFpsUpdate = this.lastFrameTime;
    this.renderOverlay(true);
    this.requestRender(true);
    this.notifyMetaBox(true);
  }

  uploadHeightTexture(floatData, nx, ny) {
    const gl = this.gl;
    let srcData = floatData;
    let outNx = nx;
    let outNy = ny;
    const limit = this.maxTexSize || 4096;
    if (nx > limit || ny > limit) {
      const scale = Math.min(limit / nx, limit / ny);
      outNx = Math.max(2, Math.floor(nx * scale));
      outNy = Math.max(2, Math.floor(ny * scale));
      srcData = new Float32Array(outNx * outNy);
      for (let y = 0; y < outNy; y++) {
        const sy = Math.min(ny - 1, Math.round((y * (ny - 1)) / (outNy - 1)));
        const dstRow = y * outNx;
        const srcRow = sy * nx;
        for (let x = 0; x < outNx; x++) {
          const sx = Math.min(nx - 1, Math.round((x * (nx - 1)) / (outNx - 1)));
          srcData[dstRow + x] = floatData[srcRow + sx];
        }
      }
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, outNx, outNy, 0, gl.RED, gl.FLOAT, srcData);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  uploadOrthoTexture(img) {
    const gl = this.gl;
    let source = img;
    const limit = this.maxTexSize || 4096;
    if (img.width > limit || img.height > limit) {
      const scale = Math.min(limit / img.width, limit / img.height);
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.floor(img.width * scale));
      c.height = Math.max(1, Math.floor(img.height * scale));
      const c2d = c.getContext("2d");
      if (c2d) {
        c2d.drawImage(img, 0, 0, c.width, c.height);
        source = c;
      }
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, source);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (this.anisoExt) {
      const maxAniso = Math.min(16, gl.getParameter(this.anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT));
      gl.texParameterf(gl.TEXTURE_2D, this.anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
    }
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    return tex;
  }

  updateMovement(dt) {
    const speedMultiplier = this.keys["shift"] ? 4.0 : 1.0;
    const moveDist = this.moveSpeed * speedMultiplier * dt;

    const fX = Math.sin(this.azimuth) * Math.cos(this.elevation);
    const fY = Math.cos(this.azimuth) * Math.cos(this.elevation);
    const rX = Math.cos(this.azimuth);
    const rY = -Math.sin(this.azimuth);

    let movedHoriz = false;
    if (this.keys["w"] || this.keys["arrowup"]) {
      this.camPos[0] += fX * moveDist;
      this.camPos[1] += fY * moveDist;
      movedHoriz = true;
    }
    if (this.keys["s"] || this.keys["arrowdown"]) {
      this.camPos[0] -= fX * moveDist;
      this.camPos[1] -= fY * moveDist;
      movedHoriz = true;
    }
    if (this.keys["a"] || this.keys["arrowleft"]) {
      this.camPos[0] -= rX * moveDist;
      this.camPos[1] -= rY * moveDist;
      movedHoriz = true;
    }
    if (this.keys["d"] || this.keys["arrowright"]) {
      this.camPos[0] += rX * moveDist;
      this.camPos[1] += rY * moveDist;
      movedHoriz = true;
    }
    let moved = movedHoriz;
    if (movedHoriz) {
      this._lastCamMoveTime = performance.now();
    }
    if (this.keys["e"] || this.keys[" "]) {
      this.camPos[2] += moveDist;
      moved = true;
    }
    if (this.keys["q"] || this.keys["c"]) {
      this.camPos[2] -= moveDist;
      moved = true;
    }
    return moved;
  }

  renderLoop() {
    this._rafId = null;
    if (!this.isRunning) return;

    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastFrameTime) / 1000.0);
    this.lastFrameTime = now;

    const moved = this.updateMovement(dt);
    if (moved) {
      this.needsRender = true;
      this._lastActiveTime = now;
    }

    if (this.canvas.clientWidth !== this._lastClientW || this.canvas.clientHeight !== this._lastClientH) {
      this._lastClientW = this.canvas.clientWidth;
      this._lastClientH = this.canvas.clientHeight;
      this.needsRender = true;
    }

    if (this.autoStreamEnabled && this.vt && this.vt.ready && !this.isLoadingTerrain && this.meta) {
      this.vt.update(this, now, false);
    }
    this.maybeStreamNearPatches(now);
    this.maybeAutoRecenter(now);

    const wasDirty = this.needsRender;
    if (wasDirty) {
      this.renderFrame();
      this.renderOverlay(false);
      this.needsRender = false;
      this.notifyMetaBox(false);
    }

    const activeInteraction = this.isDragging || this.hasActiveMovementKeys() || moved;
    if (wasDirty && activeInteraction) {
      this.frameCount++;
      this._activeTimeMs += dt * 1000.0;
    }

    if (now - this.lastFpsUpdate >= 500) {
      if (this._activeTimeMs >= 350 && this.frameCount > 0) {
        this.fps = Math.min(120, Math.round((this.frameCount * 1000.0) / this._activeTimeMs));
        if (this.qualityMode === "auto") {
          if (this.fps < 24 && this.autoScale > 0.55) {
            this.autoScale = Math.max(0.55, Number((this.autoScale - 0.15).toFixed(2)));
            this.needsRender = true;
          } else if (this.fps >= 48 && this.autoScale < 1.0) {
            this.autoScale = Math.min(1.0, Number((this.autoScale + 0.1).toFixed(2)));
            this.needsRender = true;
          }
        }
        this.frameCount = 0;
        this._activeTimeMs = 0;
      }
      this.lastFpsUpdate = now;
      this.updateHUD();
    }

    const keepAwake =
      this.isDragging ||
      this.hasActiveMovementKeys() ||
      this.needsRender ||
      (now - this._lastActiveTime) < this._idleTimeoutMs;

    if (keepAwake) {
      this._rafId = requestAnimationFrame(() => this.renderLoop());
    } else {
      // One last check after camera has settled for >= 500ms so debounced patch stream / auto-recenter fires cleanly
      this._lastStreamCheckTime = 0;
      this._lastAutoRecenterCheckTime = 0;
      this.maybeStreamNearPatches(now);
      this.maybeAutoRecenter(now);
      this.isIdle = true;
      this.updateHUD();
      this.notifyMetaBox(true);
    }
  }

  notifyMetaBox(force = false) {
    if (typeof window === "undefined" || typeof window.updateGpuMetaBox !== "function") return;
    if (!this.meta) return;
    const now = performance.now();
    if (!force && now - this._lastMetaNotify < 100) return;
    this._lastMetaNotify = now;

    const p = this.getCurrentViewParams();
    if (!p) return;
    const ground = this.farHeightData ? this.sampleHeightAt(this.camPos[0], this.camPos[1]) : NaN;
    const agl = Number.isFinite(ground) ? (this.camPos[2] - ground) : NaN;
    const qMap = { auto: "自動", high: "高", perf: "效能" };
    window.updateGpuMetaBox({
      ...p,
      isIdle: this.isIdle,
      fps: this.fps,
      renderW: this.canvas ? this.canvas.width : 0,
      renderH: this.canvas ? this.canvas.height : 0,
      qualityLabel: qMap[this.qualityMode] || this.qualityMode,
      agl,
      radiusKm: this.getRadiusKm(),
      offsetKm: Math.hypot(this.camPos[0], this.camPos[1]) / 1000.0,
      visiblePeaks: this._visibleScreenPoints ? this._visibleScreenPoints.length : 0,
      totalPeaks: this.peaks ? this.peaks.length : 0,
    });
  }

  computePatchTargets() {
    const b = this.meta?.bounds;
    if (!b) return null;
    const clampCenter = (e, n, half) => {
      const minX = b.x0 + half, maxX = b.x1 - half;
      const minY = b.y0 + half, maxY = b.y1 - half;
      return [
        minX > maxX ? 0.5 * (b.x0 + b.x1) : Math.max(minX, Math.min(maxX, e)),
        minY > maxY ? 0.5 * (b.y0 + b.y1) : Math.max(minY, Math.min(maxY, n)),
      ];
    };
    const fwdX = Math.sin(this.azimuth);
    const fwdY = Math.cos(this.azimuth);
    const fb = this.meta.fg_bounds;
    const nb = this.meta.near_bounds;
    const fgHalf = fb ? 0.5 * Math.min(fb.x1 - fb.x0, fb.y1 - fb.y0) : 4000;
    const nearHalf = nb ? 0.5 * Math.min(nb.x1 - nb.x0, nb.y1 - nb.y0) : 12000;
    const fgLook = Math.min(2400, fgHalf * 0.55);
    const nearLook = Math.min(6000, nearHalf * 0.45);
    return {
      fgHalf,
      nearHalf,
      fgTarget: clampCenter(this.camPos[0] + fwdX * fgLook, this.camPos[1] + fwdY * fgLook, fgHalf),
      nearTarget: clampCenter(this.camPos[0] + fwdX * nearLook, this.camPos[1] + fwdY * nearLook, nearHalf),
    };
  }

  maybeStreamNearPatches(now) {
    if (!this.autoStreamEnabled || this.isLoadingTerrain || this.isAutoRecentering || this.isStreamingPatch || this.isDragging) return;
    if (!this.meta || !this.meta.bounds) return;
    if (now - this._lastStreamFailureTime < 4000) return;
    if (now - this._lastStreamCheckTime < 250) return;
    this._lastStreamCheckTime = now;

    const targets = this.computePatchTargets();
    if (!targets) return;

    const useVt = Boolean(this.vt && this.vt.ready);
    let needFg = false;
    let urgentFg = false;
    const fb = this.meta.fg_bounds;
    if (!useVt && fb) {
      const fgCx = 0.5 * (fb.x0 + fb.x1);
      const fgCy = 0.5 * (fb.y0 + fb.y1);
      const distFg = Math.hypot(targets.fgTarget[0] - fgCx, targets.fgTarget[1] - fgCy);
      if (distFg > Math.max(1400, targets.fgHalf * 0.48)) needFg = true;
      if (distFg > Math.max(2400, targets.fgHalf * 0.80)) urgentFg = true;
    }

    let needNear = false;
    let urgentNear = false;
    const nb = this.meta.near_bounds;
    if (nb) {
      const nearCx = 0.5 * (nb.x0 + nb.x1);
      const nearCy = 0.5 * (nb.y0 + nb.y1);
      const distNear = Math.hypot(targets.nearTarget[0] - nearCx, targets.nearTarget[1] - nearCy);
      if (distNear > Math.max(4800, targets.nearHalf * 0.48)) needNear = true;
      if (distNear > Math.max(8800, targets.nearHalf * 0.80)) urgentNear = true;
    }

    if (!needFg && !needNear) return;
    const stillMoving = (now - this._lastCamMoveTime) < 350;
    if (stillMoving && !urgentFg && !urgentNear) return;

    this.streamNearPatches(
      this.camPos[0],
      this.camPos[1],
      needFg,
      needNear,
      targets.fgTarget,
      targets.nearTarget
    );
  }

  async streamNearPatches(centerE, centerN, updateFg, updateNear, fgTarget = null, nearTarget = null) {
    if (this.isStreamingPatch || this.isLoadingTerrain || !this.meta) return;
    const originBefore = this.meta.enu_origin
      ? { lat: this.meta.enu_origin.lat, lon: this.meta.enu_origin.lon }
      : null;
    const sameOrigin = () => {
      if (!this.meta || !this.meta.enu_origin || !originBefore) return false;
      return (
        Math.abs(this.meta.enu_origin.lat - originBefore.lat) < 1e-4 &&
        Math.abs(this.meta.enu_origin.lon - originBefore.lon) < 1e-4
      );
    };

    const useVt = Boolean(this.vt && this.vt.ready);
    this.isStreamingPatch = true;
    this.streamStatusText = useVt
      ? "⛰️ 背景更新近景 20m DEM..."
      : (updateNear ? "🛰️ 背景更新近景 DEM/航照..." : "🛰️ 背景更新前景航照...");
    this.updateHUD();

    try {
      const reqBody = {
        center_e: centerE,
        center_n: centerN,
        update_fg: useVt ? false : updateFg,
        update_near: updateNear,
        skip_near_ortho: useVt,
        origin_lat: originBefore ? originBefore.lat : null,
        origin_lon: originBefore ? originBefore.lon : null,
      };
      if (fgTarget) {
        reqBody.fg_center_e = fgTarget[0];
        reqBody.fg_center_n = fgTarget[1];
      }
      if (nearTarget) {
        reqBody.near_center_e = nearTarget[0];
        reqBody.near_center_n = nearTarget[1];
      }
      const resp = await fetch("/api/gpu/stream_patch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (!data.ok || data.stale || !data.patch_id || !sameOrigin() || this.isLoadingTerrain) {
        return;
      }

      const loadImage = (url) => new Promise((resolve, reject) => {
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = reject;
        im.src = url;
      });
      const base = `/api/gpu/patch/${encodeURIComponent(data.patch_id)}`;
      const [fgImg, nearImg, nearHBuf] = await Promise.all([
        data.fg_bounds ? loadImage(`${base}/fg_texture.jpg`).catch(() => null) : Promise.resolve(null),
        data.near_bounds && data.near_bounds.tex_nx
          ? loadImage(`${base}/near_texture.jpg`).catch(() => null)
          : Promise.resolve(null),
        data.near_bounds && data.near_bounds.nx
          ? fetch(`${base}/near_height.bin`).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null)
          : Promise.resolve(null),
      ]);

      if (!sameOrigin() || this.isLoadingTerrain) return;

      // Guard against applying an outdated patch if the camera reversed while downloading
      const curTargets = this.computePatchTargets();
      const isCloser = (newB, oldB, curT) => {
        if (!curT || !oldB) return true;
        const ncx = 0.5 * (newB.x0 + newB.x1), ncy = 0.5 * (newB.y0 + newB.y1);
        const ocx = 0.5 * (oldB.x0 + oldB.x1), ocy = 0.5 * (oldB.y0 + oldB.y1);
        const dNew = Math.hypot(curT[0] - ncx, curT[1] - ncy);
        const dOld = Math.hypot(curT[0] - ocx, curT[1] - ocy);
        return dNew <= dOld + 200.0;
      };

      const gl = this.gl;
      let patchApplied = false;
      if (fgImg && data.fg_bounds && isCloser(data.fg_bounds, this.meta.fg_bounds, curTargets?.fgTarget)) {
        if (this.fgOrthoTex) gl.deleteTexture(this.fgOrthoTex);
        this.fgOrthoTex = this.uploadOrthoTexture(fgImg);
        this.meta.fg_bounds = data.fg_bounds;
        patchApplied = true;
      }
      if (data.near_bounds && nearHBuf && isCloser(data.near_bounds, this.meta.near_bounds, curTargets?.nearTarget)) {
        if (this.nearHeightTex) gl.deleteTexture(this.nearHeightTex);
        this.nearHeightData = new Float32Array(nearHBuf);
        this.nearHeightTex = this.uploadHeightTexture(this.nearHeightData, data.near_bounds.nx, data.near_bounds.ny);
        if (nearImg) {
          if (this.nearOrthoTex) gl.deleteTexture(this.nearOrthoTex);
          this.nearOrthoTex = this.uploadOrthoTexture(nearImg);
        }
        this.meta.near_bounds = data.near_bounds;
        this._lastOverlayKey = "";
        this.renderOverlay(true);
        patchApplied = true;
      }
      if (patchApplied) {
        // Reset FPS window after synchronous 4K texture upload so upload pause never downgrades autoScale
        const tNow = performance.now();
        this.frameCount = 0;
        this._activeTimeMs = 0;
        this.lastFrameTime = tNow;
        this.lastFpsUpdate = tNow;
        this._lastStreamCheckTime = 0;
        // Wake GPU for a single frame to present freshly streamed high-res tiles, then return to idle
        this.requestRender(false);
      }
    } catch (err) {
      this._lastStreamFailureTime = performance.now();
      console.warn("背景更新近景圖磚失敗:", err);
    } finally {
      this.isStreamingPatch = false;
      this.streamStatusText = "";
      this.updateHUD();
    }
  }

  getVtPixelScale() {
    const cssW = Math.max(1, this.canvas.clientWidth || 1280);
    const cssH = Math.max(1, this.canvas.clientHeight || 720);
    const fixedDpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const refH = Math.max(1, cssH * fixedDpr);
    const aspect = cssW / cssH;
    if (this.projection === 1) {
      const outFrame = this.computeOutputFrame(cssW, cssH);
      return outFrame.canvasEqVfovRad / refH;
    }
    return (2.0 * Math.tan(this.hfov * 0.5) / aspect) / refH;
  }

  renderFrame() {
    const gl = this.gl;
    const rawDpr = window.devicePixelRatio || 1;
    let renderScale = Math.min(rawDpr, 2.0);
    let stepFactor = 0.032;
    let minStepFactor = 0.0012;
    let slopeBound = 2.6;
    let maxSteps = 1100;
    if (this.qualityMode === "perf") {
      renderScale = Math.min(rawDpr, 1.0) * 0.7;
      stepFactor = 0.050;
      minStepFactor = 0.0022;
      slopeBound = 2.1;
      maxSteps = 700;
    } else if (this.qualityMode === "auto") {
      renderScale = Math.min(rawDpr, 1.75) * this.autoScale;
      stepFactor = 0.040;
      minStepFactor = 0.0014;
      slopeBound = 2.4;
      maxSteps = 950;
      if (this.autoScale <= 0.7) {
        stepFactor = 0.045;
        minStepFactor = 0.0018;
        slopeBound = 2.2;
        maxSteps = 800;
      }
    }
    const w = Math.max(1, Math.round(this.canvas.clientWidth * renderScale));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * renderScale));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    const aspect = w / Math.max(1, h);
    const cssW = Math.max(1, this.canvas.clientWidth || w);
    const cssH = Math.max(1, this.canvas.clientHeight || h);
    const outFrame = this.computeOutputFrame(cssW, cssH);
    const eqVfovRad = outFrame.canvasEqVfovRad;
    const pixelScale = this.projection === 1
      ? eqVfovRad / Math.max(1, h)
      : (2.0 * Math.tan(this.hfov * 0.5) / aspect) / Math.max(1, h);

    gl.viewport(0, 0, w, h);
    gl.useProgram(this.program);

    gl.uniform3f(gl.getUniformLocation(this.program, "u_camera_pos"), this.camPos[0], this.camPos[1], this.camPos[2]);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_azimuth"), this.azimuth);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_elevation"), this.elevation);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_hfov"), this.hfov);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_vfov"), eqVfovRad);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_aspect"), aspect);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_projection"), this.projection);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_step_factor"), stepFactor);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_min_step_factor"), minStepFactor);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_slope_bound"), slopeBound);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_pixel_scale"), pixelScale);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_vt_pixel_scale"), this.getVtPixelScale());
    gl.uniform1i(gl.getUniformLocation(this.program, "u_max_steps"), maxSteps);

    const b = this.meta.bounds;
    gl.uniform4f(gl.getUniformLocation(this.program, "u_bounds"), b.x0, b.y0, b.x1, b.y1);
    const nb = this.meta.near_bounds || b;
    gl.uniform4f(gl.getUniformLocation(this.program, "u_near_bounds"), nb.x0, nb.y0, nb.x1, nb.y1);
    const fb = this.meta.fg_bounds || nb;
    gl.uniform4f(gl.getUniformLocation(this.program, "u_fg_bounds"), fb.x0, fb.y0, fb.x1, fb.y1);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_has_near_height"), this.nearHeightTex ? 1 : 0);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_has_near_ortho"), this.nearOrthoTex ? 1 : 0);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_has_fg_ortho"), this.fgOrthoTex ? 1 : 0);
    gl.uniform2f(gl.getUniformLocation(this.program, "u_z_bounds"), b.z_min, b.z_max);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_r_eff"), this.meta.r_eff);

    const s = this.meta.shading;
    gl.uniform1f(gl.getUniformLocation(this.program, "u_haze_distance"), s.haze_distance_m);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_haze_density"), s.haze_density);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_haze_max_opacity"), s.haze_max_opacity);
    gl.uniform3fv(gl.getUniformLocation(this.program, "u_haze_color"), s.haze_color);
    gl.uniform3fv(gl.getUniformLocation(this.program, "u_sky_horizon"), s.sky_horizon);
    gl.uniform3fv(gl.getUniformLocation(this.program, "u_sky_zenith"), s.sky_zenith);
    gl.uniform3fv(gl.getUniformLocation(this.program, "u_sky_below"), s.sky_below);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_heightMap"), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.orthoTex);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_orthoMap"), 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.nearHeightTex || this.heightTex);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_nearHeightMap"), 2);

    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this.nearOrthoTex || this.orthoTex);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_nearOrthoMap"), 3);

    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, this.fgOrthoTex || this.orthoTex);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_fgOrthoMap"), 4);

    if (this.vt && this.vt.ready) {
      this.vt.bindUniforms(this.program, 5, 6);
    } else {
      gl.uniform1i(gl.getUniformLocation(this.program, "u_vt_enabled"), 0);
      gl.uniform1i(gl.getUniformLocation(this.program, "u_vtAtlas"), 5);
      gl.uniform1i(gl.getUniformLocation(this.program, "u_vtPageTable"), 6);
    }

    gl.bindVertexArray(this.quadVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  updateHUD(customMsg) {
    if (!this.hud) return;
    if (customMsg) {
      this.hud.innerHTML = `<span style="color:#38bdf8;">${customMsg}</span>`;
      return;
    }
    const activeEl = typeof document !== "undefined" ? document.activeElement : null;
    if (activeEl && (activeEl.id === "gpuQualitySel" || activeEl.id === "gpuTileSrcSel")) return;

    const radiusKm = this.getRadiusKm();
    const q = this.qualityMode;
    const ts = this.tileSource || "esri";
    const farHalfM = this.meta?.bounds ? 0.5 * (this.meta.bounds.x1 - this.meta.bounds.x0) : 75000;
    const distFromOrigin = Math.hypot(this.camPos[0], this.camPos[1]);
    const nearFarEdge = distFromOrigin > farHalfM * 0.55;
    const recenterBg = this.isLoadingTerrain ? "#475569" : (nearFarEdge ? "#d97706" : "#0d9488");
    const recenterBorder = this.isLoadingTerrain ? "#64748b" : (nearFarEdge ? "#fbbf24" : "#2dd4bf");
    const vtStats = this.vt && this.vt.ready ? this.vt.getStats() : null;
    const vtPending = vtStats ? (vtStats.inflight + vtStats.queued) : 0;
    const vtBadge = vtStats
      ? `<span style="color:${vtPending > 0 ? "#7dd3fc" : "#94a3b8"};font-size:11px;padding:1px 5px;background:rgba(15,23,42,0.75);border:1px solid ${vtPending > 0 ? "#0284c7" : "#334155"};border-radius:4px;" title="GPU 多圖磚虛擬貼圖 LRU 顯存池（已駐留圖磚 / 槽位上限）">🗺️ ${vtStats.loaded}/${vtStats.capacity}${vtPending > 0 ? ` (+${vtPending})` : ""}</span>`
      : "";
    const bgStatus = this._autoRecenterStatusText || this.streamStatusText;
    const busyBadge = this.loadingBanner
      ? `<span style="color:#fbbf24;font-weight:700;padding:1px 6px;background:rgba(120,53,15,0.55);border:1px solid #f59e0b;border-radius:4px;">${this.loadingBanner}</span>`
      : (bgStatus
        ? `<span style="color:#7dd3fc;font-weight:600;padding:1px 6px;background:rgba(12,74,110,0.55);border:1px solid #38bdf8;border-radius:4px;font-size:11px;">${bgStatus}</span>`
        : "");

    const statusLabel = this.isIdle
      ? `<span style="color:#94a3b8;font-weight:700;" title="畫面靜止中已暫停 GPU 重繪以節省電力與資源，拖曳或飛行時立即恢復">💤 待命</span>`
      : `<span style="color:#22c55e;font-weight:700;">🚀 ${this.fps} FPS</span>`;

    this.hud.innerHTML = `
      ${statusLabel}
      <select id="gpuQualitySel" style="padding:1px 4px;font-size:11px;background:#0f172a;color:#e2e8f0;border:1px solid #475569;border-radius:4px;cursor:pointer;" title="切換 GPU 渲染畫質與動態解析度保護">
        <option value="auto"${q === "auto" ? " selected" : ""}>畫質: 自動</option>
        <option value="high"${q === "high" ? " selected" : ""}>畫質: 高</option>
        <option value="perf"${q === "perf" ? " selected" : ""}>畫質: 效能</option>
      </select>
      <select id="gpuTileSrcSel" style="padding:1px 4px;font-size:11px;background:#0f172a;color:#e2e8f0;border:1px solid #475569;border-radius:4px;cursor:pointer;" title="即時切換 GPU 3D 航照圖磚來源">
        <option value="esri"${ts === "esri" ? " selected" : ""}>圖資: Esri 衛星</option>
        <option value="auto"${ts === "auto" ? " selected" : ""}>圖資: 自動 (台NLSC/全球Esri)</option>
        <option value="nlsc"${ts === "nlsc" ? " selected" : ""}>圖資: 台灣 NLSC</option>
        <option value="gsi"${ts === "gsi" ? " selected" : ""}>圖資: 日本 GSI</option>
      </select>
      <button id="btnGpuAutoStream" style="padding:2px 6px;font-size:11px;background:${this.autoStreamEnabled ? "#1e3a5f" : "#1e293b"};color:${this.autoStreamEnabled ? "#7dd3fc" : "#94a3b8"};border:1px solid ${this.autoStreamEnabled ? "#38bdf8" : "#475569"};border-radius:4px;cursor:pointer;font-weight:600;" title="飛行途中自動在背景串流高解析航照圖磚、20m 近景 DEM，並於接近邊界時自動無縫擴展遠景 DEM">🛰️ 自動圖磚: ${this.autoStreamEnabled ? "開" : "關"}</button>
      <button id="btnGpuRecenter" ${this.isLoadingTerrain ? "disabled" : ""} style="padding:2px 8px;font-size:11px;background:${recenterBg};color:#fff;border:1px solid ${recenterBorder};border-radius:4px;cursor:${this.isLoadingTerrain ? "wait" : "pointer"};font-weight:700;" title="${nearFarEdge ? `已飛行距原點 ${(distFromOrigin / 1000).toFixed(1)} km，建議置中更新完整 ±${radiusKm}km 遠景地形` : `以目前相機飛行位置為新中心，重新下載周圍 ±${radiusKm}km DEM 與高解析貼圖`}">📍 置中更新</button>
      ${vtBadge}
      ${busyBadge}
    `;

    const qSel = document.getElementById("gpuQualitySel");
    if (qSel) {
      qSel.onmousedown = (e) => e.stopPropagation();
      qSel.onchange = (e) => {
        e.stopPropagation();
        this.qualityMode = qSel.value;
        if (this.qualityMode === "auto") this.autoScale = 1.0;
        qSel.blur();
        this.requestRender(true);
      };
    }

    const srcSel = document.getElementById("gpuTileSrcSel");
    if (srcSel) {
      srcSel.onmousedown = (e) => e.stopPropagation();
      srcSel.onchange = (e) => {
        e.stopPropagation();
        this.tileSource = srcSel.value || "esri";
        this._userSelectedTileSource = true;
        srcSel.blur();
        if (this.vt && this.vt.ready) {
          this.vt.setSource(this.tileSource);
          if (this.autoStreamEnabled) {
            this.vt.update(this, performance.now(), true);
          }
        }
        this.requestRender(true);
        this.updateHUD();
      };
    }

    const btnAutoStream = document.getElementById("btnGpuAutoStream");
    if (btnAutoStream) {
      btnAutoStream.onclick = (e) => {
        e.stopPropagation();
        this.autoStreamEnabled = !this.autoStreamEnabled;
        this._lastStreamCheckTime = 0;
        this._lastAutoRecenterCheckTime = 0;
        if (this.autoStreamEnabled && this.vt && this.vt.ready) {
          this.vt.update(this, performance.now(), true);
        }
        if (this.autoStreamEnabled) {
          this.maybeAutoRecenter(performance.now());
        }
        this.updateHUD();
      };
    }

    const btnRecenter = document.getElementById("btnGpuRecenter");
    if (btnRecenter) {
      btnRecenter.onclick = (e) => {
        e.stopPropagation();
        this.recenterAtCurrentPosition();
      };
    }
  }

  enuToGeodetic(e, n, zMsl, originOverride = null) {
    const origin = originOverride || this.meta?.enu_origin || { lat: 23.5, lon: 121.0, alt_msl: 1000.0 };
    const lat0Deg = origin.lat;
    const lon0Deg = origin.lon;
    const alt0 = origin.alt_msl ?? 0.0;

    const a = 6378137.0;
    const b = 6356752.314245;
    const e2 = 0.00669437999014;
    const ep2 = 0.00673949674228;

    const phi0 = lat0Deg * (Math.PI / 180.0);
    const lam0 = lon0Deg * (Math.PI / 180.0);
    const s0 = Math.sin(phi0), c0 = Math.cos(phi0);
    const so0 = Math.sin(lam0), co0 = Math.cos(lam0);

    const n0 = a / Math.sqrt(1.0 - e2 * s0 * s0);
    const x0 = (n0 + alt0) * c0 * co0;
    const y0 = (n0 + alt0) * c0 * so0;
    const z0 = (n0 * (1.0 - e2) + alt0) * s0;

    const u = zMsl - alt0;
    const dx = -so0 * e - s0 * co0 * n + c0 * co0 * u;
    const dy =  co0 * e - s0 * so0 * n + c0 * so0 * u;
    const dz =  c0 * n + s0 * u;

    const x = x0 + dx, y = y0 + dy, z = z0 + dz;
    const p = Math.hypot(x, y);
    const th = Math.atan2(z * a, p * b);
    let lat = Math.atan2(
      z + ep2 * b * Math.pow(Math.sin(th), 3),
      p - e2 * a * Math.pow(Math.cos(th), 3)
    );
    const lon = Math.atan2(y, x);

    for (let i = 0; i < 2; i++) {
      const sl = Math.sin(lat), cl = Math.cos(lat);
      const ni = a / Math.sqrt(1.0 - e2 * sl * sl);
      const hi = Math.abs(cl) > 1e-10 ? p / cl - ni : Math.abs(z) / Math.abs(sl) - ni * (1.0 - e2);
      lat = Math.atan2(z, p * (1.0 - e2 * ni / (ni + hi)));
    }
    return { lat: lat * (180.0 / Math.PI), lon: lon * (180.0 / Math.PI) };
  }

  geodeticToEnu(latDeg, lonDeg, zMsl, origin) {
    const a = 6378137.0;
    const e2 = 0.00669437999014;
    const phi0 = origin.lat * (Math.PI / 180.0);
    const lam0 = origin.lon * (Math.PI / 180.0);
    const alt0 = origin.alt_msl ?? 0.0;
    const s0 = Math.sin(phi0), c0 = Math.cos(phi0);
    const so0 = Math.sin(lam0), co0 = Math.cos(lam0);
    const n0 = a / Math.sqrt(1.0 - e2 * s0 * s0);
    const x0 = (n0 + alt0) * c0 * co0;
    const y0 = (n0 + alt0) * c0 * so0;
    const z0 = (n0 * (1.0 - e2) + alt0) * s0;

    const phi = latDeg * (Math.PI / 180.0);
    const lam = lonDeg * (Math.PI / 180.0);
    const s = Math.sin(phi), c = Math.cos(phi);
    const so = Math.sin(lam), co = Math.cos(lam);
    const nn = a / Math.sqrt(1.0 - e2 * s * s);
    const x = (nn + zMsl) * c * co;
    const y = (nn + zMsl) * c * so;
    const z = (nn * (1.0 - e2) + zMsl) * s;

    const dx = x - x0, dy = y - y0, dz = z - z0;
    const e = -so0 * dx + co0 * dy;
    const n = -s0 * co0 * dx - s0 * so0 * dy + c0 * dz;
    return [e, n];
  }

  getCurrentViewParams() {
    if (!this.meta) return null;
    const geo = this.enuToGeodetic(this.camPos[0], this.camPos[1], this.camPos[2]);
    const curLat = geo.lat;
    const curLon = geo.lon;
    const curAlt = Math.round(this.camPos[2]);

    const azDeg = (((this.azimuth * 180.0 / Math.PI) % 360) + 360) % 360;
    const elDeg = this.elevation * 180.0 / Math.PI;
    const cssW = Math.max(1, this.canvas.clientWidth || 1920);
    const cssH = Math.max(1, this.canvas.clientHeight || 1080);

    let hfovDeg, vfovDeg;
    if (this.safeFrame.enabled || this.projection === 1) {
      const f = this.computeOutputFrame(cssW, cssH);
      hfovDeg = f.frameHfovDeg;
      vfovDeg = f.frameVfovDeg;
    } else {
      const aspect = cssW / cssH;
      const tanHalfH = Math.tan(this.hfov * 0.5);
      hfovDeg = this.hfov * (180.0 / Math.PI);
      vfovDeg = 2.0 * Math.atan(tanHalfH / aspect) * (180.0 / Math.PI);
    }

    return {
      lat: Number(curLat.toFixed(5)),
      lon: Number(curLon.toFixed(5)),
      alt: curAlt,
      altMode: "msl",
      az: Number(azDeg.toFixed(1)),
      el: Number(elDeg.toFixed(1)),
      hfov: Number(hfovDeg.toFixed(1)),
      vfov: Number(Math.max(5, Math.min(180, vfovDeg)).toFixed(1)),
      proj: this.projection === 1 ? "equirectangular" : "pinhole",
      scene_id: this.meta.scene_id || "scene",
      maxDist: Math.round(this.meta.radius_m ?? (this.meta.bounds ? (this.meta.bounds.x1 - this.meta.bounds.x0) * 0.5 : 75000)),
      haze: this.meta.shading && this.meta.shading.haze_density != null ? Number(this.meta.shading.haze_density) : null,
    };
  }

  getRadiusKm() {
    const r = this.meta?.radius_m ?? (this.meta?.bounds ? (this.meta.bounds.x1 - this.meta.bounds.x0) * 0.5 : 75000);
    return Math.round(r / 1000);
  }

  maybeAutoRecenter(now) {
    if (!this.autoStreamEnabled || this.isLoadingTerrain || this.isAutoRecentering || this.isDragging) return;
    if (!this.meta || !this.meta.bounds || !this.meta.enu_origin) return;
    if (now - this._lastAutoRecenterFailTime < 12000) return;
    if (now - this._lastAutoRecenterDoneTime < 4500) return;
    if (now - this._lastAutoRecenterCheckTime < 350) return;
    this._lastAutoRecenterCheckTime = now;

    const b = this.meta.bounds;
    const farHalfM = 0.5 * Math.min(b.x1 - b.x0, b.y1 - b.y0);
    if (!Number.isFinite(farHalfM) || farHalfM < 10000) return;

    const farCx = 0.5 * (b.x0 + b.x1);
    const farCy = 0.5 * (b.y0 + b.y1);
    const camX = this.camPos[0];
    const camY = this.camPos[1];
    const distFromCenter = Math.hypot(camX - farCx, camY - farCy);
    const distToWall = Math.min(camX - b.x0, b.x1 - camX, camY - b.y0, b.y1 - camY);

    const needRecenter = distFromCenter > farHalfM * 0.42 || distToWall < farHalfM * 0.58;
    const urgentRecenter = distFromCenter > farHalfM * 0.60 || distToWall < farHalfM * 0.40;
    if (!needRecenter) return;

    const stillMoving = (now - this._lastCamMoveTime) < 450;
    if (stillMoving && !urgentRecenter) return;

    // Gentle forward lead along travel direction so the refreshed box extends well ahead of the flight path
    let targetE = camX;
    let targetN = camY;
    if (distFromCenter > 5000.0) {
      const lead = Math.min(farHalfM * 0.16, 12000.0);
      const dirX = (camX - farCx) / distFromCenter;
      const dirY = (camY - farCy) / distFromCenter;
      targetE = camX + dirX * lead;
      targetN = camY + dirY * lead;
    }

    const targetGeo = this.enuToGeodetic(targetE, targetN, this.camPos[2]);
    const radiusM = Math.round(this.meta.radius_m ?? farHalfM);
    const haze = this.meta.shading && this.meta.shading.haze_density != null
      ? Number(this.meta.shading.haze_density)
      : null;

    this.backgroundAutoRecenter(targetGeo.lat, targetGeo.lon, Math.round(this.camPos[2]), radiusM, haze);
  }

  async backgroundAutoRecenter(lat, lon, alt, radiusM, hazeDensity = null) {
    if (this.isLoadingTerrain || this.isAutoRecentering || !this.meta) return;
    const epoch = ++this._recenterEpoch;
    this.isAutoRecentering = true;
    const radiusKm = Math.round(Math.max(15000, Math.min(200000, radiusM || 75000)) / 1000);
    this._autoRecenterStatusText = `⛰️ 背景擴展 ±${radiusKm}km 地形...`;
    this.updateHUD();

    try {
      const useVt = Boolean(this.vt && this.vt.ready);
      const payload = {
        lat,
        lon,
        alt,
        alt_mode: "msl",
        radius_m: radiusM,
        skip_detail_ortho: useVt,
        background: true,
      };
      if (hazeDensity != null && !isNaN(hazeDensity)) {
        payload.haze_density = Math.max(0.0, Number(hazeDensity));
      }

      const resp = await fetch("/api/gpu/recenter", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const newMeta = await resp.json();
      if (newMeta.stale || epoch !== this._recenterEpoch || this.isLoadingTerrain || !this.meta) {
        return;
      }
      if (payload.haze_density != null && newMeta.shading) {
        newMeta.shading.haze_density = payload.haze_density;
      }

      // Download new global/near DEM + fallback ortho in background while 60 FPS flight continues uninterrupted
      const assets = await this.fetchTerrainAssets(newMeta);
      if (epoch !== this._recenterEpoch || this.isLoadingTerrain || !this.meta || !newMeta.enu_origin) {
        return;
      }

      // Exact live camera handoff into the new ENU origin (sub-meter accuracy even if user kept flying!)
      const liveGeo = this.enuToGeodetic(this.camPos[0], this.camPos[1], this.camPos[2]);
      const [newE, newN] = this.geodeticToEnu(liveGeo.lat, liveGeo.lon, this.camPos[2], newMeta.enu_origin);
      const nextCamPos = [newE, newN, this.camPos[2]];

      this.commitTerrainAssets(newMeta, assets, nextCamPos);
      this._lastAutoRecenterDoneTime = performance.now();
    } catch (err) {
      this._lastAutoRecenterFailTime = performance.now();
      console.warn("Background auto-recenter failed (will retry later):", err);
    } finally {
      this.isAutoRecentering = false;
      this._autoRecenterStatusText = "";
      this.updateHUD();
    }
  }

  async recenterAtCurrentPosition() {
    const p = this.getCurrentViewParams();
    if (!p) return;
    await this.recenterTerrain(p.lat, p.lon, p.alt, true, {
      haze_density: p.haze,
      radius_m: p.maxDist,
    });
  }

  async recenterTerrain(lat, lon, alt, preserveFlightDelta = false, extraOpts = {}) {
    if (this.isLoadingTerrain) return;
    const epoch = ++this._recenterEpoch;
    this.isLoadingTerrain = true;
    this.isAutoRecentering = false;
    this._autoRecenterStatusText = "";
    this.ensureGlExtensions();
    const startE = this.camPos[0];
    const startN = this.camPos[1];
    const reqRadiusM = extraOpts.radius_m != null && !isNaN(extraOpts.radius_m) ? Number(extraOpts.radius_m) : null;
    const radiusKm = reqRadiusM != null ? Math.round(Math.max(15000, Math.min(200000, reqRadiusM)) / 1000) : this.getRadiusKm();
    this.loadingBanner = `🔄 正在建置 ±${radiusKm}km 地形 (${lat.toFixed(4)}, ${lon.toFixed(4)})...`;
    this.updateHUD();
    try {
      const useVt = Boolean(this.vt && this.vt.ready);
      const payload = {
        lat,
        lon,
        alt,
        alt_mode: extraOpts.altMode || "msl",
        skip_detail_ortho: useVt,
      };
      if (reqRadiusM != null) payload.radius_m = reqRadiusM;
      if (extraOpts.haze_density != null && !isNaN(extraOpts.haze_density)) {
        payload.haze_density = Math.max(0.0, Number(extraOpts.haze_density));
      }

      const resp = await fetch("/api/gpu/recenter", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const newMeta = await resp.json();
      if (epoch !== this._recenterEpoch) return;
      if (payload.haze_density != null && newMeta.shading) {
        newMeta.shading.haze_density = payload.haze_density;
      }
      this.loadingBanner = `🔄 正在下載 ±${radiusKm}km 高解析 DEM 與航照圖磚...`;
      this.updateHUD();

      // Download all new height & orthophoto assets BEFORE touching active scene state
      // so old terrain, camera position, and peak labels stay 100% aligned until atomic swap.
      const assets = await this.fetchTerrainAssets(newMeta);
      if (epoch !== this._recenterEpoch) return;
      const resolvedAlt = Number.isFinite(newMeta.cam_z_enu) ? newMeta.cam_z_enu : alt;
      let nextCamPos;
      if (preserveFlightDelta && this.meta && this.meta.enu_origin && newMeta.enu_origin) {
        const liveGeo = this.enuToGeodetic(this.camPos[0], this.camPos[1], this.camPos[2]);
        const [newE, newN] = this.geodeticToEnu(liveGeo.lat, liveGeo.lon, this.camPos[2], newMeta.enu_origin);
        nextCamPos = [newE, newN, this.camPos[2]];
      } else if (preserveFlightDelta) {
        nextCamPos = [this.camPos[0] - startE, this.camPos[1] - startN, this.camPos[2]];
      } else {
        nextCamPos = [0.0, 0.0, resolvedAlt];
      }
      this.isRunning = true;
      this.commitTerrainAssets(newMeta, assets, nextCamPos);
      this._lastAutoRecenterDoneTime = performance.now();
    } catch (err) {
      alert(`置中更新地形失敗: ${err.message}`);
    } finally {
      this.isLoadingTerrain = false;
      this.loadingBanner = "";
      this.updateHUD();
      this.notifyMetaBox(true);
    }
  }

  async setCameraView(p) {
    if (p.proj != null) {
      this.projection = (p.proj === 1 || p.proj === "equirectangular") ? 1 : 0;
    }
    if (p.outWidth != null && p.outHeight != null && p.outWidth > 0 && p.outHeight > 0) {
      this.safeFrame.width = Math.round(Number(p.outWidth));
      this.safeFrame.height = Math.round(Number(p.outHeight));
    }
    if (p.az != null && !isNaN(p.az)) this.azimuth = (Number(p.az) * Math.PI) / 180.0;
    if (p.el != null && !isNaN(p.el)) this.elevation = (Number(p.el) * Math.PI) / 180.0;
    if (p.vfov != null && !isNaN(p.vfov)) {
      this.eqVfov = Math.max(10.0, Math.min(180.0, Number(p.vfov))) * (Math.PI / 180.0);
    }
    if (p.hfov != null && !isNaN(p.hfov)) {
      const reqHfov = Number(p.hfov);
      if (this.projection === 1) {
        this.hfov = Math.max(10.0, Math.min(360.0, reqHfov)) * (Math.PI / 180.0);
      } else {
        let targetRad = Math.max(10.0, Math.min(115.0, reqHfov)) * (Math.PI / 180.0);
        // On ultrawide viewports with Safe Frame enabled, expand canvas hfov so Safe Frame matches reqHfov
        if (this.safeFrame.enabled && this.canvas) {
          const cw = this.canvas.clientWidth || 0;
          const ch = this.canvas.clientHeight || 0;
          if (cw > 0 && ch > 0) {
            const canvasAspect = cw / ch;
            const outAspect = (this.safeFrame.width || 1920) / Math.max(1, this.safeFrame.height || 1080);
            if (outAspect < canvasAspect) {
              const ratio = outAspect / canvasAspect;
              const expanded = 2.0 * Math.atan(Math.tan(targetRad * 0.5) / ratio);
              targetRad = Math.min(125.0 * (Math.PI / 180.0), expanded);
            }
          }
        }
        this.hfov = targetRad;
      }
    }

    const hasHaze = p.haze != null && p.haze !== "" && !isNaN(Number(p.haze));
    const hazeVal = hasHaze ? Math.max(0.0, Number(p.haze)) : null;
    if (this.meta && this.meta.shading) {
      if (hazeVal != null) {
        this.meta.shading.haze_density = hazeVal;
      } else {
        this.meta.shading.haze_density = this._defaultHazeDensity ?? 0.5;
      }
    }

    const hasMaxDist = p.maxDist != null && p.maxDist !== "" && !isNaN(Number(p.maxDist));
    const targetRadiusM = hasMaxDist ? Math.max(15000.0, Math.min(200000.0, Number(p.maxDist))) : null;
    const altMode = p.altMode === "agl" ? "agl" : "msl";

    const cur = this.getCurrentViewParams();
    if (!cur || !this.meta) {
      await this.recenterTerrain(p.lat, p.lon, p.alt, false, {
        altMode,
        radius_m: targetRadiusM,
        haze_density: hazeVal,
      });
      return;
    }

    const curRadiusM = this.meta.radius_m ?? (this.meta.bounds ? (this.meta.bounds.x1 - this.meta.bounds.x0) * 0.5 : 75000);
    const needRadiusRebuild = targetRadiusM != null && Math.abs(targetRadiusM - curRadiusM) > 2500.0;
    const dLat = (p.lat - cur.lat) * 111132.95;
    const dLon = (p.lon - cur.lon) * 111412.84 * Math.cos((cur.lat * Math.PI) / 180.0);
    const dist = Math.hypot(dLat, dLon);

    if (dist > 3000.0 || needRadiusRebuild) {
      await this.recenterTerrain(p.lat, p.lon, p.alt, false, {
        altMode,
        radius_m: targetRadiusM,
        haze_density: hazeVal,
      });
    } else {
      const nextE = this.camPos[0] + dLon;
      const nextN = this.camPos[1] + dLat;
      this.camPos[0] = nextE;
      this.camPos[1] = nextN;
      if (altMode === "agl" && this.farHeightData) {
        const ground = this.sampleHeightAt(nextE, nextN);
        this.camPos[2] = (Number.isFinite(ground) ? ground : 0.0) + p.alt;
      } else {
        this.camPos[2] = p.alt;
      }
      this.isRunning = true;
      this.requestRender(true);
    }
    this.updateHUD();
    this.notifyMetaBox(true);
  }

  setPointFilters({ showPoints, enabledGrades, includeLost }) {
    if (showPoints != null) this.showPoints = Boolean(showPoints);
    if (enabledGrades) this.enabledGrades = new Set(enabledGrades);
    if (includeLost != null) this.includeLost = Boolean(includeLost);
    this._lastOverlayKey = "";
    if (this.isRunning) {
      this.renderOverlay(true);
      this.notifyMetaBox(true);
    }
  }

  updateHoverHighlight() {
    if (!this.isRunning || !this.showPoints || this._visibleScreenPoints.length === 0) return;
    let bestKey = "";
    if (this.hoverMouse) {
      let bestD2 = 22 * 22;
      for (let i = 0; i < this._visibleScreenPoints.length; i++) {
        const item = this._visibleScreenPoints[i];
        const dx = item.sx - this.hoverMouse.x;
        const dy = item.sy - this.hoverMouse.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          bestKey = item.key;
        }
      }
    }
    if (bestKey !== this._hoveredPeakKey) {
      this._hoveredPeakKey = bestKey;
      this.renderOverlay(true);
    }
  }

  boxBlendWeight(uvx, uvy) {
    const edge = Math.min(Math.min(uvx, 1.0 - uvx), Math.min(uvy, 1.0 - uvy));
    if (edge <= 0.0) return 0.0;
    if (edge >= 0.06) return 1.0;
    const t = edge / 0.06;
    return t * t * (3.0 - 2.0 * t);
  }

  sampleHeightGrid(data, nx, ny, uvx, uvy) {
    const cx = Math.max(0.0, Math.min(1.0, uvx)) * (nx - 1);
    const cy = Math.max(0.0, Math.min(1.0, uvy)) * (ny - 1);
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const x1 = Math.min(x0 + 1, nx - 1);
    const y1 = Math.min(y0 + 1, ny - 1);
    const fx = cx - x0;
    const fy = cy - y0;
    const row0 = y0 * nx;
    const row1 = y1 * nx;
    const h00 = data[row0 + x0];
    const h10 = data[row0 + x1];
    const h01 = data[row1 + x0];
    const h11 = data[row1 + x1];
    return (h00 + (h10 - h00) * fx) * (1.0 - fy) + (h01 + (h11 - h01) * fx) * fy;
  }

  sampleHeightAt(px, py) {
    const b = this.meta.bounds;
    const farUVx = (px - b.x0) / (b.x1 - b.x0);
    const farUVy = (py - b.y0) / (b.y1 - b.y0);
    if (this.nearHeightData && this.meta.near_bounds) {
      const nb = this.meta.near_bounds;
      const nearUVx = (px - nb.x0) / (nb.x1 - nb.x0);
      const nearUVy = (py - nb.y0) / (nb.y1 - nb.y0);
      const w = this.boxBlendWeight(nearUVx, nearUVy);
      if (w >= 0.999) {
        return this.sampleHeightGrid(this.nearHeightData, nb.nx, nb.ny, nearUVx, nearUVy);
      }
      if (w > 0.0) {
        const hNear = this.sampleHeightGrid(this.nearHeightData, nb.nx, nb.ny, nearUVx, nearUVy);
        const hFar = this.sampleHeightGrid(this.farHeightData, b.nx, b.ny, farUVx, farUVy);
        return hFar + (hNear - hFar) * w;
      }
    }
    return this.sampleHeightGrid(this.farHeightData, b.nx, b.ny, farUVx, farUVy);
  }

  isPointVisibleLOS(tx, ty, tzCurv, dist) {
    const roX = this.camPos[0];
    const roY = this.camPos[1];
    const roZ = this.camPos[2];
    const invD = 1.0 / dist;
    const dx = (tx - roX) * invD;
    const dy = (ty - roY) * invD;
    const dz = (tzCurv - roZ) * invD;
    const rEff2 = 2.0 * this.meta.r_eff;
    const b = this.meta.bounds;

    const tStart = Math.min(35.0, dist * 0.05);
    const tEnd = dist - Math.max(80.0, dist * 0.006);
    if (tEnd <= tStart) return true;

    let t = tStart;
    while (t < tEnd) {
      const px = roX + dx * t;
      const py = roY + dy * t;
      const pz = roZ + dz * t;
      if (px >= b.x0 && px <= b.x1 && py >= b.y0 && py <= b.y1) {
        const terrZ = this.sampleHeightAt(px, py) - (px * px + py * py) / rEff2;
        const clear = pz - terrZ;
        if (clear < -3.0) {
          return false;
        }
        const minS = Math.min(30.0, Math.max(18.0, t * 0.0008));
        t += Math.max(minS, Math.min(320.0, clear / 2.2));
      } else {
        t += 120.0;
      }
    }
    return true;
  }

  collectVisiblePoints(cssW, cssH) {
    const az = this.azimuth;
    const el = this.elevation;
    const sinAz = Math.sin(az), cosAz = Math.cos(az);
    const sinEl = Math.sin(el), cosEl = Math.cos(el);
    const fX = sinAz * cosEl, fY = cosAz * cosEl, fZ = sinEl;
    const rX = cosAz, rY = -sinAz, rZ = 0.0;
    const uX = -sinAz * sinEl, uY = -cosAz * sinEl, uZ = cosEl;

    const aspect = cssW / Math.max(1, cssH);
    const outFrame = this.computeOutputFrame(cssW, cssH);
    const eqHfov = Math.max(10.0 * (Math.PI / 180.0), Math.min(2.0 * Math.PI, this.hfov));
    const eqVfov = outFrame.canvasEqVfovRad;
    const tanHalfH = Math.tan(this.hfov * 0.5);
    const tanHalfV = tanHalfH / aspect;
    const roX = this.camPos[0], roY = this.camPos[1], roZ = this.camPos[2];
    const rEff2 = 2.0 * this.meta.r_eff;
    const b = this.meta.bounds;

    const candidates = [];
    for (let i = 0; i < this.peaks.length; i++) {
      const pt = this.peaks[i];
      if (pt.e == null || pt.n == null) continue;
      const g = pt.grade >= 1 && pt.grade <= 6 ? pt.grade : 6;
      if (!this.enabledGrades.has(g)) continue;
      if (!this.includeLost && pt.status_code === "X") continue;
      if (pt.e < b.x0 || pt.e > b.x1 || pt.n < b.y0 || pt.n > b.y1) continue;
      const edgeDist = Math.min(pt.e - b.x0, b.x1 - pt.e, pt.n - b.y0, b.y1 - pt.n);
      if (edgeDist < 550.0) continue;

      const hSurf = this.sampleHeightAt(pt.e, pt.n);
      const rawElev = pt.elev != null && isFinite(pt.elev) ? pt.elev : hSurf;
      const zMsl = Math.max(hSurf, Math.min(rawElev, hSurf + 25.0));
      const zCurv = zMsl - (pt.e * pt.e + pt.n * pt.n) / rEff2;

      const vx = pt.e - roX;
      const vy = pt.n - roY;
      const vz = zCurv - roZ;
      const dist = Math.hypot(vx, vy, vz);
      if (dist < 30.0) continue;

      let sx, sy;
      if (this.projection === 1) {
        const dx = vx / dist, dy = vy / dist, dz = vz / dist;
        const ptAz = Math.atan2(dx, dy);
        const ptEl = Math.asin(Math.max(-1.0, Math.min(1.0, dz)));
        const dAz = ((((ptAz - az + Math.PI) % (2.0 * Math.PI)) + 2.0 * Math.PI) % (2.0 * Math.PI)) - Math.PI;
        if (Math.abs(dAz) > eqHfov * 0.52) continue;
        sx = (dAz / eqHfov + 0.5) * cssW;
        sy = (0.5 - (ptEl - el) / eqVfov) * cssH;
      } else {
        const zCam = vx * fX + vy * fY + vz * fZ;
        if (zCam <= 1.0) continue;
        const xCam = vx * rX + vy * rY + vz * rZ;
        const yCam = vx * uX + vy * uY + vz * uZ;
        const ndcX = (xCam / zCam) / tanHalfH;
        const ndcY = (yCam / zCam) / tanHalfV;
        if (Math.abs(ndcX) > 1.06 || Math.abs(ndcY) > 1.06) continue;
        sx = (ndcX * 0.5 + 0.5) * cssW;
        sy = (0.5 - ndcY * 0.5) * cssH;
      }

      if (sx < -20 || sx > cssW + 20 || sy < -20 || sy > cssH + 20) continue;
      if (!this.isPointVisibleLOS(pt.e, pt.n, zCurv, dist)) continue;

      candidates.push({
        key: `${pt.name}_${pt.e}_${pt.n}_${g}`,
        pt,
        grade: g,
        sx,
        sy,
        dist,
        elevDisp: pt.elev != null && isFinite(pt.elev) ? pt.elev : hSurf,
      });
    }

    candidates.sort((a, bItem) => {
      if (a.grade !== bItem.grade) return a.grade - bItem.grade;
      const scoreA = (a.elevDisp || 0) - a.dist * 0.015;
      const scoreB = (bItem.elevDisp || 0) - bItem.dist * 0.015;
      return scoreB - scoreA;
    });
    return candidates;
  }

  drawHoveredPeakLabel(ctx, item, col, cssW) {
    ctx.beginPath();
    ctx.moveTo(item.sx, item.sy - 6.8);
    ctx.lineTo(item.sx - 6.1, item.sy + 5.1);
    ctx.lineTo(item.sx + 6.1, item.sy + 5.1);
    ctx.closePath();
    ctx.fillStyle = col;
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.4;
    ctx.stroke();

    const parts = [
      `▲ ${item.pt.name}`,
      item.pt.grade_label || "",
      item.elevDisp != null ? `${Math.round(item.elevDisp)}m` : "",
      `${(item.dist / 1000).toFixed(1)}km`,
    ].filter(Boolean);
    const text = parts.join(" · ");
    ctx.font = '700 12px -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif';
    const tw = ctx.measureText(text).width;
    const padX = 8;
    const boxW = tw + padX * 2;
    const boxH = 24;
    const bx = Math.max(6, Math.min(cssW - boxW - 6, item.sx - boxW * 0.5));
    let by = item.sy - 16 - boxH;
    if (by < 50) by = item.sy + 14;

    ctx.beginPath();
    ctx.moveTo(item.sx, item.sy - 7);
    ctx.lineTo(item.sx, by > item.sy ? by : by + boxH);
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = "rgba(15, 23, 42, 0.94)";
    ctx.fillRect(bx, by, boxW, boxH);
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, by, boxW, boxH);
    ctx.fillStyle = "#fef08a";
    ctx.fillText(text, bx + padX, by + boxH * 0.5 + 0.5);
  }

  drawSafeFrame(ctx, cssW, cssH) {
    if (!this.safeFrame.enabled) return;
    const f = this.computeOutputFrame(cssW, cssH);
    const x = Math.round(f.x) + 0.5;
    const y = Math.round(f.y) + 0.5;
    const w = Math.max(1, Math.round(f.w) - 1);
    const h = Math.max(1, Math.round(f.h) - 1);

    // Subtle matte outside the CPU output crop region
    ctx.save();
    ctx.fillStyle = "rgba(2, 6, 23, 0.42)";
    if (f.y > 1) {
      ctx.fillRect(0, 0, cssW, f.y);
      ctx.fillRect(0, f.y + f.h, cssW, Math.max(0, cssH - (f.y + f.h)));
    }
    if (f.x > 1) {
      ctx.fillRect(0, f.y, f.x, f.h);
      ctx.fillRect(f.x + f.w, f.y, Math.max(0, cssW - (f.x + f.w)), f.h);
    }

    // Crisp hairline border + bright corner ticks
    ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);

    const tick = Math.min(18, w * 0.08, h * 0.08);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.95)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    // TL
    ctx.moveTo(x, y + tick); ctx.lineTo(x, y); ctx.lineTo(x + tick, y);
    // TR
    ctx.moveTo(x + w - tick, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + tick);
    // BL
    ctx.moveTo(x, y + h - tick); ctx.lineTo(x, y + h); ctx.lineTo(x + tick, y + h);
    // BR
    ctx.moveTo(x + w - tick, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - tick);
    ctx.stroke();

    // Subtle resolution & exact FOV label at bottom-right inside the Safe Frame
    const tag = `CPU 構圖框 ${this.safeFrame.width}×${this.safeFrame.height} · ${f.frameHfovDeg.toFixed(1)}°×${f.frameVfovDeg.toFixed(1)}°`;
    ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif';
    ctx.textBaseline = "middle";
    const tw = ctx.measureText(tag).width;
    const bx = Math.max(x + 6, x + w - tw - 16);
    const by = Math.max(y + 6, y + h - 24);
    ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
    ctx.fillRect(bx, by, tw + 12, 18);
    ctx.fillStyle = "#bae6fd";
    ctx.fillText(tag, bx + 6, by + 9.5);
    ctx.restore();
  }

  renderOverlay(force = false) {
    if (!this.overlayCanvas || !this.overlayCtx || !this.meta) return;
    const ctx = this.overlayCtx;
    const cssW = Math.max(1, this.canvas.clientWidth);
    const cssH = Math.max(1, this.canvas.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const pw = Math.round(cssW * dpr);
    const ph = Math.round(cssH * dpr);
    if (this.overlayCanvas.width !== pw || this.overlayCanvas.height !== ph) {
      this.overlayCanvas.width = pw;
      this.overlayCanvas.height = ph;
      force = true;
    }

    let gradeMask = 0;
    this.enabledGrades.forEach((g) => { gradeMask |= (1 << g); });
    const key = [
      Math.round(this.camPos[0]), Math.round(this.camPos[1]), Math.round(this.camPos[2]),
      (this.azimuth * 1000) | 0, (this.elevation * 1000) | 0, (this.hfov * 1000) | 0,
      (this.eqVfov * 1000) | 0, this.projection, cssW, cssH,
      this.showPoints ? 1 : 0, gradeMask, this.includeLost ? 1 : 0,
      this._hoveredPeakKey, this.peaks.length,
      this.safeFrame.enabled ? 1 : 0, this.safeFrame.width, this.safeFrame.height,
    ].join("|");

    if (!force && key === this._lastOverlayKey) return;
    this._lastOverlayKey = key;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    this._visibleScreenPoints = [];

    this.drawSafeFrame(ctx, cssW, cssH);

    if (!this.showPoints || !this.peaks || this.peaks.length === 0 || !this.farHeightData) return;

    const GRADE_COLORS = {
      1: "#facc15", 2: "#fb923c", 3: "#38bdf8",
      4: "#4ade80", 5: "#a3e635", 6: "#c084fc",
    };

    const candidates = this.collectVisiblePoints(cssW, cssH);
    this._visibleScreenPoints = candidates;

    const placedBoxes = [];
    const placedDots = [];
    const hudRect = { x0: 0, y0: 0, x1: Math.min(cssW * 0.65, 420), y1: 46 };
    const collides = (x0, y0, x1, y1) => {
      if (x0 < hudRect.x1 && x1 > hudRect.x0 && y0 < hudRect.y1 && y1 > hudRect.y0) return true;
      for (let j = 0; j < placedBoxes.length; j++) {
        const pb = placedBoxes[j];
        if (x0 < pb.x1 && x1 > pb.x0 && y0 < pb.y1 && y1 > pb.y0) return true;
      }
      return false;
    };

    const drawTri = (x, y, sz, fill) => {
      ctx.beginPath();
      ctx.moveTo(x, y - sz);
      ctx.lineTo(x - sz * 0.9, y + sz * 0.75);
      ctx.lineTo(x + sz * 0.9, y + sz * 0.75);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = "#020617";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    };

    let hoveredItem = null;
    let labelCount = 0;
    const maxLabels = 48;
    ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif';
    ctx.textBaseline = "middle";

    for (let i = 0; i < candidates.length; i++) {
      const item = candidates[i];
      if (item.key === this._hoveredPeakKey) {
        hoveredItem = item;
        continue;
      }
      const col = GRADE_COLORS[item.grade] || "#c084fc";
      const triSize = item.grade === 1 ? 5.2 : item.grade === 2 ? 4.5 : item.grade === 3 ? 4.0 : 3.4;

      let dotTooClose = false;
      for (let j = 0; j < placedDots.length; j++) {
        if (Math.hypot(placedDots[j].x - item.sx, placedDots[j].y - item.sy) < 9) {
          dotTooClose = true;
          break;
        }
      }

      const labelText = item.elevDisp != null ? `${item.pt.name} ${Math.round(item.elevDisp)}m` : item.pt.name;
      let labelPlaced = false;

      if (labelCount < maxLabels) {
        const boxW = ctx.measureText(labelText).width + 15;
        const boxH = 18;
        const bx = Math.max(4, Math.min(cssW - boxW - 4, item.sx - boxW * 0.5));
        const tryOffsets = [14, 34];
        for (let oi = 0; oi < tryOffsets.length; oi++) {
          const by = item.sy - tryOffsets[oi] - boxH;
          if (by < 4 || by + boxH > cssH - 4) continue;
          if (!collides(bx - 3, by - 2, bx + boxW + 3, by + boxH + 2)) {
            ctx.beginPath();
            ctx.moveTo(item.sx, item.sy - triSize);
            ctx.lineTo(item.sx, by + boxH);
            ctx.strokeStyle = "rgba(226, 232, 240, 0.55)";
            ctx.lineWidth = 1.0;
            ctx.stroke();

            ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
            ctx.fillRect(bx, by, boxW, boxH);
            ctx.fillStyle = col;
            ctx.fillRect(bx, by, 3, boxH);
            ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
            ctx.lineWidth = 0.8;
            ctx.strokeRect(bx, by, boxW, boxH);

            ctx.fillStyle = "#f8fafc";
            ctx.fillText(labelText, bx + 8, by + boxH * 0.5 + 0.5);

            placedBoxes.push({ x0: bx - 3, y0: by - 2, x1: bx + boxW + 3, y1: by + boxH + 2 });
            labelCount++;
            labelPlaced = true;
            break;
          }
        }
      }

      if (labelPlaced || !dotTooClose) {
        drawTri(item.sx, item.sy, triSize, col);
        placedDots.push({ x: item.sx, y: item.sy });
      }
    }

    if (hoveredItem) {
      this.drawHoveredPeakLabel(ctx, hoveredItem, GRADE_COLORS[hoveredItem.grade] || "#facc15", cssW);
    }
  }

  stop() {
    this.isRunning = false;
    this.isIdle = false;
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    if (this.overlayCanvas && this.overlayCtx) {
      this.overlayCtx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
      this._lastOverlayKey = "";
    }
  }
}

window.GPUViewer = GPUViewer;


