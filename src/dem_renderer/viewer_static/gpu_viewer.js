/**
 * WebGL 2.0 Real-time GPU Terrain Ray Marcher
 * Executes 60 FPS heightfield raymarching with NLSC orthophoto texturing,
 * Earth curvature, atmospheric haze, and 6-DOF interactive camera flight.
 */

class GPUViewer {
  constructor(canvas, hudElement) {
    this.canvas = canvas;
    this.hud = hudElement;
    this.gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, powerPreference: "high-performance" });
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
    this.anisoExt = null;

    this.meta = null;
    this.isRunning = false;
    this.fps = 60;
    this.lastFrameTime = performance.now();
    this.frameCount = 0;
    this.lastFpsUpdate = performance.now();

    this.camPos = [0.0, 0.0, 3860.0];
    this.azimuth = 185.0 * (Math.PI / 180.0);
    this.elevation = 0.0;
    this.hfov = 65.0 * (Math.PI / 180.0);
    this.projection = 0;

    this.keys = {};
    this.isDragging = false;
    this.lastMouseX = 0;
    this.lastMouseY = 0;
    this.moveSpeed = 480.0;

    this.peaks = [];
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

    in vec2 v_uv;
    out vec4 fragColor;

    uniform vec3 u_camera_pos;
    uniform float u_azimuth;
    uniform float u_elevation;
    uniform float u_hfov;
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

    vec3 sampleOrthoTex(sampler2D tex, vec2 uv) {
      vec2 clamped = clamp(uv, 0.0, 1.0);
      vec2 texSize = vec2(textureSize(tex, 0));
      vec2 orthoUV = (clamped * (texSize - 1.0) + 0.5) / texSize;
      return texture(tex, orthoUV).rgb;
    }

    vec3 sampleOrthoAt(vec2 pxy) {
      vec2 farUV = (pxy - u_bounds.xy) / (u_bounds.zw - u_bounds.xy);
      vec3 col = sampleOrthoTex(u_orthoMap, farUV);
      if (u_has_near_ortho == 1) {
        vec2 nearUV = (pxy - u_near_bounds.xy) / (u_near_bounds.zw - u_near_bounds.xy);
        vec3 nearCol = sampleOrthoTex(u_nearOrthoMap, nearUV);
        col = mix(col, nearCol, boxBlendWeight(nearUV));
      }
      if (u_has_fg_ortho == 1) {
        vec2 fgUV = (pxy - u_fg_bounds.xy) / (u_fg_bounds.zw - u_fg_bounds.xy);
        vec3 fgCol = sampleOrthoTex(u_fgOrthoMap, fgUV);
        col = mix(col, fgCol, boxBlendWeight(fgUV));
      }
      return col;
    }

    void main() {
      vec3 f = vec3(sin(u_azimuth) * cos(u_elevation), cos(u_azimuth) * cos(u_elevation), sin(u_elevation));
      vec3 r = vec3(cos(u_azimuth), -sin(u_azimuth), 0.0);
      vec3 u = vec3(-sin(u_azimuth) * sin(u_elevation), -cos(u_azimuth) * sin(u_elevation), cos(u_elevation));

      vec3 rd;
      if (u_projection == 1) {
        float yaw = (v_uv.x - 0.5) * 6.28318530718;
        float pitch = (v_uv.y - 0.5) * 3.14159265359;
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

      float tEnter, tExit;
      bool inBox = intersectBox2D(ro.xy, rd.xy, u_bounds.xy, u_bounds.zw, tEnter, tExit);
      if (!inBox || tExit <= tEnter) {
        fragColor = vec4(skyCol, 1.0);
        return;
      }

      float t = max(1.0, tEnter);
      bool hit = false;
      float tPrev = t;
      float tHit = tExit;

      for (int i = 0; i < 320; i++) {
        if (t > tExit) break;
        vec3 p = ro + t * rd;
        float r2 = p.x * p.x + p.y * p.y;
        float elevCurv = sampleHeightAt(p.xy) - r2 / (2.0 * u_r_eff);

        if (p.z <= elevCurv) {
          hit = true;
          float ta = tPrev;
          float tb = t;
          for (int k = 0; k < 7; k++) {
            float tm = (ta + tb) * 0.5;
            vec3 pm = ro + tm * rd;
            float r2m = pm.x * pm.x + pm.y * pm.y;
            float emCurv = sampleHeightAt(pm.xy) - r2m / (2.0 * u_r_eff);
            if (pm.z <= emCurv) tb = tm;
            else ta = tm;
          }
          tHit = (ta + tb) * 0.5;
          break;
        }
        tPrev = t;
        float stepSize = max(6.0, t * 0.018);
        t += stepSize;
      }

      if (!hit) {
        fragColor = vec4(skyCol, 1.0);
        return;
      }

      vec3 pHit = ro + tHit * rd;
      vec3 orthoColor = sampleOrthoAt(pHit.xy);

      if (u_haze_distance > 0.0 && u_haze_density > 0.0) {
        float haze = 1.0 - exp(-(tHit * u_haze_density) / u_haze_distance);
        haze = clamp(haze, 0.0, u_haze_max_opacity);
        orthoColor = mix(orthoColor, u_haze_color, haze);
      }

      // Smooth fade out to sky/haze horizon near box exit to prevent hard cutoff edge
      float distToExit = tExit - tHit;
      float edgeFade = smoothstep(100.0, 3500.0, distToExit);
      orthoColor = mix(skyCol, orthoColor, edgeFade);

      fragColor = vec4(orthoColor, 1.0);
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

  initControls() {
    window.addEventListener("keydown", (e) => {
      this.keys[e.key.toLowerCase()] = true;
    });
    window.addEventListener("keyup", (e) => {
      this.keys[e.key.toLowerCase()] = false;
    });

    this.canvas.addEventListener("mousedown", (e) => {
      if (e.button === 0) {
        this.isDragging = true;
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;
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
    });

    window.addEventListener("mouseup", () => {
      this.isDragging = false;
    });

    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const zoomFactor = e.deltaY > 0 ? 1.08 : 0.92;
      this.hfov = Math.max(10.0 * (Math.PI / 180.0), Math.min(115.0 * (Math.PI / 180.0), this.hfov * zoomFactor));
    }, { passive: false });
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
    this.meta = meta;

    const cam = meta.camera || {};
    this.azimuth = (cam.azimuth_deg || 185.0) * (Math.PI / 180.0);
    this.elevation = (cam.elevation_deg || 0.0) * (Math.PI / 180.0);
    this.hfov = (cam.hfov_deg || 65.0) * (Math.PI / 180.0);
    this.camPos = [0.0, 0.0, cam.altitude_msl_m || 3860.0];
    this.projection = cam.projection === "equirectangular" ? 1 : 0;
    this.peaks = meta.points || [];

    const gl = this.gl;
    gl.getExtension("OES_texture_float_linear");
    gl.getExtension("EXT_color_buffer_float");
    this.anisoExt =
      gl.getExtension("EXT_texture_filter_anisotropic") ||
      gl.getExtension("MOZ_EXT_texture_filter_anisotropic") ||
      gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic");

    await this.reloadTexturesAndHeight();

    this.isRunning = true;
    this.renderLoop();
  }

  async reloadTexturesAndHeight() {
    const meta = this.meta;
    const ts = Date.now();
    const loadImage = (url) => new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = reject;
      im.src = url;
    });

    this.updateHUD("載入多層高解析 DEM 與航照圖磚 (2m/6m/22.5m)...");
    const tasks = [
      fetch(`/api/gpu/height.bin?_t=${ts}`).then((r) => {
        if (!r.ok) throw new Error(`載入高程資料失敗: HTTP ${r.status}`);
        return r.arrayBuffer();
      }),
      loadImage(`/api/gpu/texture.jpg?_t=${ts}`),
      meta.near_bounds && meta.near_bounds.nx
        ? fetch(`/api/gpu/near_height.bin?_t=${ts}`).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null)
        : Promise.resolve(null),
      meta.near_bounds && meta.near_bounds.tex_nx
        ? loadImage(`/api/gpu/near_texture.jpg?_t=${ts}`).catch(() => null)
        : Promise.resolve(null),
      meta.fg_bounds && meta.fg_bounds.tex_nx
        ? loadImage(`/api/gpu/fg_texture.jpg?_t=${ts}`).catch(() => null)
        : Promise.resolve(null),
    ];

    const [hBuf, farImg, nearHBuf, nearImg, fgImg] = await Promise.all(tasks);

    this.heightTex = this.uploadHeightTexture(new Float32Array(hBuf), meta.bounds.nx, meta.bounds.ny);
    this.nearHeightTex = nearHBuf
      ? this.uploadHeightTexture(new Float32Array(nearHBuf), meta.near_bounds.nx, meta.near_bounds.ny)
      : null;

    this.orthoTex = this.uploadOrthoTexture(farImg);
    this.nearOrthoTex = nearImg ? this.uploadOrthoTexture(nearImg) : null;
    this.fgOrthoTex = fgImg ? this.uploadOrthoTexture(fgImg) : null;
  }

  uploadHeightTexture(floatData, nx, ny) {
    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, nx, ny, 0, gl.RED, gl.FLOAT, floatData);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  uploadOrthoTexture(img) {
    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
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

    if (this.keys["w"] || this.keys["arrowup"]) {
      this.camPos[0] += fX * moveDist;
      this.camPos[1] += fY * moveDist;
    }
    if (this.keys["s"] || this.keys["arrowdown"]) {
      this.camPos[0] -= fX * moveDist;
      this.camPos[1] -= fY * moveDist;
    }
    if (this.keys["a"] || this.keys["arrowleft"]) {
      this.camPos[0] -= rX * moveDist;
      this.camPos[1] -= rY * moveDist;
    }
    if (this.keys["d"] || this.keys["arrowright"]) {
      this.camPos[0] += rX * moveDist;
      this.camPos[1] += rY * moveDist;
    }
    if (this.keys["e"] || this.keys[" "]) {
      this.camPos[2] += moveDist;
    }
    if (this.keys["q"] || this.keys["c"]) {
      this.camPos[2] -= moveDist;
    }
  }

  renderLoop() {
    if (!this.isRunning) return;

    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastFrameTime) / 1000.0);
    this.lastFrameTime = now;

    this.frameCount++;
    if (now - this.lastFpsUpdate >= 500) {
      this.fps = Math.round((this.frameCount * 1000.0) / (now - this.lastFpsUpdate));
      this.frameCount = 0;
      this.lastFpsUpdate = now;
      this.updateHUD();
    }

    this.updateMovement(dt);
    this.renderFrame();
    requestAnimationFrame(() => this.renderLoop());
  }

  renderFrame() {
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    gl.viewport(0, 0, w, h);
    gl.useProgram(this.program);

    gl.uniform3f(gl.getUniformLocation(this.program, "u_camera_pos"), this.camPos[0], this.camPos[1], this.camPos[2]);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_azimuth"), this.azimuth);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_elevation"), this.elevation);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_hfov"), this.hfov);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_aspect"), w / Math.max(1, h));
    gl.uniform1i(gl.getUniformLocation(this.program, "u_projection"), this.projection);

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

    gl.bindVertexArray(this.quadVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  updateHUD(customMsg) {
    if (!this.hud) return;
    if (customMsg) {
      this.hud.innerHTML = `<span style="color:#38bdf8;">${customMsg}</span>`;
      return;
    }
    const p = this.getCurrentViewParams();
    const azDeg = p ? p.az : ((((this.azimuth * 180.0 / Math.PI) % 360) + 360) % 360);
    const elDeg = p ? p.el : (this.elevation * 180.0 / Math.PI);
    const hfovDeg = p ? p.hfov : Math.round(this.hfov * 180.0 / Math.PI);
    const alt = p ? p.alt : Math.round(this.camPos[2]);
    const latStr = p ? p.lat.toFixed(5) : "0";
    const lonStr = p ? p.lon.toFixed(5) : "0";

    this.hud.innerHTML = `
      <span style="color:#22c55e;font-weight:700;">🚀 GPU 即時 (${this.fps} FPS)</span>
      <span style="color:#94a3b8;">|</span>
      <span>方位: <b>${azDeg.toFixed(1)}°</b></span>
      <span>仰角: <b>${elDeg.toFixed(1)}°</b></span>
      <span>視角: <b>${hfovDeg}°</b></span>
      <span>高度: <b>${alt}m</b></span>
      <a href="https://www.google.com/maps?q=${latStr},${lonStr}" target="_blank" rel="noopener noreferrer" style="color:#38bdf8;text-decoration:none;font-weight:700;padding:2px 6px;background:rgba(15,23,42,0.6);border:1px solid #38bdf8;border-radius:4px;font-size:11px;" title="在新分頁的 Google Maps 中開啟當前經緯度坐標 (${latStr}, ${lonStr})">🗺️ Google 地圖</a>
      <button id="btnGpuRecenter" style="margin-left:4px;padding:2px 8px;font-size:11px;background:#0d9488;color:#fff;border:1px solid #2dd4bf;border-radius:4px;cursor:pointer;font-weight:700;" title="以目前相機飛行位置為新中心，重新下載周圍 ±45km DEM 與高解析貼圖">📍 置中更新地形</button>
      <button id="btnGpuSnapshotRender" style="margin-left:4px;padding:2px 8px;font-size:11px;background:#0284c7;color:#fff;border:1px solid #38bdf8;border-radius:4px;cursor:pointer;font-weight:700;" title="以此 GPU 畫面角度立即開啟新增繪製並渲染">📸 以此視角直接渲染</button>
      <span style="color:#64748b;font-size:11px;">[拖曳旋轉 / 滾輪縮放 / WASD 飛行]</span>
    `;

    const btnRecenter = document.getElementById("btnGpuRecenter");
    if (btnRecenter) {
      btnRecenter.onclick = (e) => {
        e.stopPropagation();
        this.recenterAtCurrentPosition();
      };
    }

    const btnSnap = document.getElementById("btnGpuSnapshotRender");
    if (btnSnap) {
      btnSnap.onclick = (e) => {
        e.stopPropagation();
        if (typeof window.renderGpuCurrentView === "function") {
          window.renderGpuCurrentView();
        }
      };
    }
  }

  getCurrentViewParams() {
    if (!this.meta) return null;
    const origin = this.meta.enu_origin || { lat: 23.5, lon: 121.0, alt_msl: 1000.0 };
    const lat0Deg = origin.lat;
    const lon0Deg = origin.lon;
    const alt0 = origin.alt_msl;

    // Convert local ENU camPos (dx=East, dy=North, dz=Up) to WGS84 Geodetic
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

    const e = this.camPos[0];
    const n = this.camPos[1];
    const u = this.camPos[2] - alt0;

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

    const curLat = lat * (180.0 / Math.PI);
    const curLon = lon * (180.0 / Math.PI);
    const curAlt = Math.round(this.camPos[2]);

    const azDeg = (((this.azimuth * 180.0 / Math.PI) % 360) + 360) % 360;
    const elDeg = this.elevation * 180.0 / Math.PI;
    const hfovDeg = this.hfov * 180.0 / Math.PI;

    const aspect = this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight);
    const tanHalfH = Math.tan(this.hfov * 0.5);
    const tanHalfV = tanHalfH / aspect;
    const vfovDeg = 2.0 * Math.atan(tanHalfV) * (180.0 / Math.PI);

    return {
      lat: Number(curLat.toFixed(5)),
      lon: Number(curLon.toFixed(5)),
      alt: curAlt,
      altMode: "msl",
      az: Number(azDeg.toFixed(1)),
      el: Number(elDeg.toFixed(1)),
      hfov: Math.round(hfovDeg),
      vfov: Math.max(5, Math.min(120, Math.round(vfovDeg))),
      proj: this.projection === 1 ? "equirectangular" : "pinhole",
      scene_id: this.meta.scene_id || "scene",
    };
  }

  async recenterAtCurrentPosition() {
    const p = this.getCurrentViewParams();
    if (!p) return;
    await this.recenterTerrain(p.lat, p.lon, p.alt);
  }

  async recenterTerrain(lat, lon, alt) {
    this.updateHUD(`🔄 正在以 (${lat.toFixed(4)}, ${lon.toFixed(4)}) 為新中心下載 ±45km 地形...`);
    try {
      const resp = await fetch("/api/gpu/recenter", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lat, lon, alt }),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const newMeta = await resp.json();
      this.meta = newMeta;
      this.camPos[0] = 0.0;
      this.camPos[1] = 0.0;
      this.camPos[2] = alt;
      await this.reloadTexturesAndHeight();
      this.updateHUD();
    } catch (err) {
      alert(`置中更新地形失敗: ${err.message}`);
      this.updateHUD();
    }
  }

  async setCameraView(p) {
    if (p.az != null) this.azimuth = (p.az * Math.PI) / 180.0;
    if (p.el != null) this.elevation = (p.el * Math.PI) / 180.0;
    if (p.hfov != null) this.hfov = (p.hfov * Math.PI) / 180.0;
    if (p.proj != null) this.projection = p.proj;

    const cur = this.getCurrentViewParams();
    if (!cur) return;
    const dLat = (p.lat - cur.lat) * 111132.95;
    const dLon = (p.lon - cur.lon) * 111412.84 * Math.cos((cur.lat * Math.PI) / 180.0);
    const dist = Math.hypot(dLat, dLon);

    if (dist > 3000.0) {
      await this.recenterTerrain(p.lat, p.lon, p.alt);
    } else {
      this.camPos[0] += dLon;
      this.camPos[1] += dLat;
      this.camPos[2] = p.alt;
    }
    this.updateHUD();
  }

  stop() {
    this.isRunning = false;
  }
}

window.GPUViewer = GPUViewer;


