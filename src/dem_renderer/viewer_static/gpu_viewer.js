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
    this.orthoTex = null;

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
    this.moveSpeed = 120.0;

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
    uniform sampler2D u_orthoMap;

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

    float sampleHeight(vec2 uv) {
      vec2 size = vec2(textureSize(u_heightMap, 0));
      vec2 pos = clamp(uv, 0.0, 1.0) * (size - 1.0);
      ivec2 p0 = ivec2(floor(pos));
      ivec2 p1 = min(p0 + ivec2(1, 1), ivec2(size) - 1);
      vec2 f = fract(pos);

      float h00 = texelFetch(u_heightMap, ivec2(p0.x, p0.y), 0).r;
      float h10 = texelFetch(u_heightMap, ivec2(p1.x, p0.y), 0).r;
      float h01 = texelFetch(u_heightMap, ivec2(p0.x, p1.y), 0).r;
      float h11 = texelFetch(u_heightMap, ivec2(p1.x, p1.y), 0).r;

      return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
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

      for (int i = 0; i < 280; i++) {
        if (t > tExit) break;
        vec3 p = ro + t * rd;
        vec2 uv = (p.xy - u_bounds.xy) / (u_bounds.zw - u_bounds.xy);
        float r2 = p.x * p.x + p.y * p.y;
        float zCurv = p.z - r2 / (2.0 * u_r_eff);
        float elev = sampleHeight(uv);

        if (zCurv <= elev) {
          hit = true;
          float ta = tPrev;
          float tb = t;
          for (int k = 0; k < 5; k++) {
            float tm = (ta + tb) * 0.5;
            vec3 pm = ro + tm * rd;
            vec2 uvm = (pm.xy - u_bounds.xy) / (u_bounds.zw - u_bounds.xy);
            float r2m = pm.x * pm.x + pm.y * pm.y;
            float zcm = pm.z - r2m / (2.0 * u_r_eff);
            float em = sampleHeight(uvm);
            if (zcm <= em) tb = tm;
            else ta = tm;
          }
          tHit = (ta + tb) * 0.5;
          break;
        }
        tPrev = t;
        float stepSize = max(10.0, t * 0.022);
        t += stepSize;
      }

      if (!hit) {
        fragColor = vec4(skyCol, 1.0);
        return;
      }

      vec3 pHit = ro + tHit * rd;
      vec2 uvHit = clamp((pHit.xy - u_bounds.xy) / (u_bounds.zw - u_bounds.xy), 0.0, 1.0);
      vec2 texSize = vec2(textureSize(u_orthoMap, 0));
      vec2 orthoUV = (uvHit * (texSize - 1.0) + 0.5) / texSize;
      vec3 orthoColor = texture(u_orthoMap, orthoUV).rgb;

      if (u_haze_distance > 0.0 && u_haze_density > 0.0) {
        float haze = 1.0 - exp(-(tHit * u_haze_density) / u_haze_distance);
        haze = clamp(haze, 0.0, u_haze_max_opacity);
        orthoColor = mix(orthoColor, u_haze_color, haze);
      }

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

    this.updateHUD("載入 DEM 高程場 (R32F)...");
    const hResp = await fetch("/api/gpu/height.bin");
    if (!hResp.ok) {
      throw new Error(`載入高程資料失敗: HTTP ${hResp.status}`);
    }
    const hBuf = await hResp.arrayBuffer();
    const hData = new Float32Array(hBuf);
    const gl = this.gl;

    gl.getExtension("OES_texture_float_linear");
    gl.getExtension("EXT_color_buffer_float");

    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    this.heightTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.R32F,
      meta.bounds.nx, meta.bounds.ny, 0,
      gl.RED, gl.FLOAT, hData
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.updateHUD("載入高解析航照圖磚...");
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = "/api/gpu/texture.jpg";
    });

    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    this.orthoTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.orthoTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

    this.isRunning = true;
    this.renderLoop();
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
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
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

    gl.bindVertexArray(this.quadVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  updateHUD(customMsg) {
    if (!this.hud) return;
    if (customMsg) {
      this.hud.innerHTML = `<span style="color:#38bdf8;">${customMsg}</span>`;
      return;
    }
    const azDeg = (((this.azimuth * 180.0 / Math.PI) % 360) + 360) % 360;
    const elDeg = this.elevation * 180.0 / Math.PI;
    const hfovDeg = this.hfov * 180.0 / Math.PI;
    const alt = Math.round(this.camPos[2]);
    this.hud.innerHTML = `
      <span style="color:#22c55e;font-weight:700;">🚀 GPU 即時渲染 (${this.fps} FPS)</span>
      <span style="color:#94a3b8;">|</span>
      <span>方位角: <b>${azDeg.toFixed(1)}°</b></span>
      <span>仰角: <b>${elDeg.toFixed(1)}°</b></span>
      <span>視角: <b>${hfovDeg.toFixed(1)}°</b></span>
      <span>高度: <b>${alt}m</b></span>
      <span style="color:#64748b;font-size:11px;">[拖曳旋轉 / 滾輪縮放 / WASD 飛行]</span>
    `;
  }

  stop() {
    this.isRunning = false;
  }
}

window.GPUViewer = GPUViewer;


