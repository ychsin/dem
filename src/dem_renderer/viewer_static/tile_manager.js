/**
 * WebGL 2.0 Native XYZ Multi-Tile Virtual Texture Manager
 * Streams 256x256 Web Mercator orthophoto tiles into a GPU TEXTURE_2D_ARRAY LRU pool
 * with an R16UI multi-zoom indirection page table and occlusion-aware visible tile selection.
 */

class OrthoVirtualTexture {
  constructor(gl, anisoExt = null, opts = {}) {
    this.gl = gl;
    this.anisoExt = anisoExt;

    this.MIN_Z = 11;
    this.MAX_Z = 17;
    this.NUM_Z = this.MAX_Z - this.MIN_Z + 1; // 7 levels: z=11..17
    this.activeMaxZoom = Math.max(this.MIN_Z, Math.min(this.MAX_Z, Math.round(opts.maxZoom ?? 17)));
    this.zoomBias = Number.isFinite(opts.zoomBias) ? Math.max(-2.0, Math.min(2.0, Number(opts.zoomBias))) : 1.0;
    this.TILE_SIZE = 256;
    this.MIP_LEVELS = 9; // 256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
    this.PT_SIZE = 512;  // 512x512 tiles per zoom level (covers >±70km even at z=17)
    this.EMPTY_SLOT = 65535;
    this.MAX_CONCURRENT = Math.max(2, Math.min(24, Math.round(opts.maxConcurrent ?? 10)));

    const hwMaxLayers = gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS) || 256;
    const requestedLayers = Math.round(opts.maxLayers ?? 1024);
    this.requestedLayers = requestedLayers;
    this.maxLayers = Math.max(64, Math.min(requestedLayers, hwMaxLayers, 2048));

    this.atlasTex = null;
    this.pageTableTex = null;
    this._srcFbo = null;
    this._dstFbo = null;
    this._blitMipSupported = true;
    this.ready = false;

    this.originLatDeg = 23.5;
    this.originLonDeg = 121.0;
    this.originLatRad = this.originLatDeg * (Math.PI / 180.0);
    this.originLonRad = this.originLonDeg * (Math.PI / 180.0);
    this.invM = 1.0 / 111132.95;
    this.invN = 1.0 / 111319.49;
    this.cosOriginLat = Math.cos(this.originLatRad);

    this.ptOrigin = new Int32Array(this.NUM_Z * 2);
    this._ptBuffers = Array.from({ length: this.NUM_Z }, () => {
      const a = new Uint16Array(this.PT_SIZE * this.PT_SIZE);
      a.fill(this.EMPTY_SLOT);
      return a;
    });
    this._singleSlotBuf = new Uint16Array(1);

    this.loaded = new Map();
    this.freeSlots = [];
    for (let i = this.maxLayers - 1; i >= 0; i--) this.freeSlots.push(i);

    this.inflight = new Map();
    this.queue = [];
    this.failedUntil = new Map();
    this.frameSeq = 1;
    this._lastUpdateTime = 0;
    this._onTileUploaded = null;
    this.source = opts.source || "esri";
    this._sourceEpoch = 1;

    this._initGL();
  }

  _initGL() {
    const gl = this.gl;
    try {
      this.atlasTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.atlasTex);
      gl.texStorage3D(
        gl.TEXTURE_2D_ARRAY,
        this.MIP_LEVELS,
        gl.RGBA8,
        this.TILE_SIZE,
        this.TILE_SIZE,
        this.maxLayers
      );
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (this.anisoExt) {
        const maxAniso = Math.min(16, gl.getParameter(this.anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT));
        gl.texParameterf(gl.TEXTURE_2D_ARRAY, this.anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
      }

      this.pageTableTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.pageTableTex);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.R16UI, this.PT_SIZE, this.PT_SIZE, this.NUM_Z);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
      for (let zi = 0; zi < this.NUM_Z; zi++) {
        gl.texSubImage3D(
          gl.TEXTURE_2D_ARRAY, 0,
          0, 0, zi, this.PT_SIZE, this.PT_SIZE, 1,
          gl.RED_INTEGER, gl.UNSIGNED_SHORT, this._ptBuffers[zi]
        );
      }
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);

      this._srcFbo = gl.createFramebuffer();
      this._dstFbo = gl.createFramebuffer();
      this.ready = true;
    } catch (err) {
      console.warn("OrthoVirtualTexture init failed; falling back to static orthophoto:", err);
      this.ready = false;
    }
  }

  static lonLatToTile(lonDeg, latDeg, z) {
    const n = 1 << z;
    const latC = Math.max(-85.05112878, Math.min(85.05112878, latDeg));
    const latR = latC * (Math.PI / 180.0);
    const tx = Math.max(0, Math.min(n - 1, Math.floor(((lonDeg + 180.0) / 360.0) * n)));
    const ty = Math.max(
      0,
      Math.min(n - 1, Math.floor((1.0 - Math.log(Math.tan(latR) + 1.0 / Math.cos(latR)) / Math.PI) * 0.5 * n))
    );
    return [tx, ty];
  }

  enuToLonLat(e, n) {
    const latR = this.originLatRad + n * this.invM;
    const cosLat = Math.max(0.05, Math.cos(latR));
    const lonR = this.originLonRad + (e * this.invN) / cosLat;
    return [lonR * (180.0 / Math.PI), latR * (180.0 / Math.PI)];
  }

  setOrigin(latDeg, lonDeg) {
    this.originLatDeg = Number(latDeg);
    this.originLonDeg = Number(lonDeg);
    this.originLatRad = this.originLatDeg * (Math.PI / 180.0);
    this.originLonRad = this.originLonDeg * (Math.PI / 180.0);
    this.cosOriginLat = Math.max(0.05, Math.cos(this.originLatRad));

    const a = 6378137.0;
    const e2 = 0.00669437999014;
    const s = Math.sin(this.originLatRad);
    const denom = Math.sqrt(1.0 - e2 * s * s);
    const N = a / denom;
    const M = (a * (1.0 - e2)) / (denom * denom * denom);
    this.invM = 1.0 / M;
    this.invN = 1.0 / N;

    if (!this.ready) return;

    const half = this.PT_SIZE >> 1;
    for (let zi = 0; zi < this.NUM_Z; zi++) {
      const z = this.MIN_Z + zi;
      const [cx, cy] = OrthoVirtualTexture.lonLatToTile(this.originLonDeg, this.originLatDeg, z);
      this.ptOrigin[zi * 2] = cx - half;
      this.ptOrigin[zi * 2 + 1] = cy - half;
      this._ptBuffers[zi].fill(this.EMPTY_SLOT);
    }

    // Re-index all GPU-resident tiles into the new page-table window (0 re-downloads!)
    for (const entry of this.loaded.values()) {
      const zi = entry.z - this.MIN_Z;
      if (zi < 0 || zi >= this.NUM_Z) continue;
      const rx = entry.x - this.ptOrigin[zi * 2];
      const ry = entry.y - this.ptOrigin[zi * 2 + 1];
      if (rx >= 0 && ry >= 0 && rx < this.PT_SIZE && ry < this.PT_SIZE) {
        this._ptBuffers[zi][ry * this.PT_SIZE + rx] = entry.slot;
      }
    }

    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.pageTableTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
    for (let zi = 0; zi < this.NUM_Z; zi++) {
      gl.texSubImage3D(
        gl.TEXTURE_2D_ARRAY, 0,
        0, 0, zi, this.PT_SIZE, this.PT_SIZE, 1,
        gl.RED_INTEGER, gl.UNSIGNED_SHORT, this._ptBuffers[zi]
      );
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);

    this.queue = [];
    this._lastUpdateTime = 0;
  }

  setSource(newSource) {
    const valid = new Set(["esri", "auto", "nlsc", "gsi"]);
    const next = valid.has(newSource) ? newSource : "esri";
    if (next === this.source) return false;
    this.source = next;
    this._sourceEpoch++;
    this.loaded.clear();
    this.freeSlots = [];
    for (let i = this.maxLayers - 1; i >= 0; i--) this.freeSlots.push(i);
    this.inflight.clear();
    this.queue = [];
    this.failedUntil.clear();
    this._lastUpdateTime = 0;

    if (this.ready) {
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.pageTableTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
      for (let zi = 0; zi < this.NUM_Z; zi++) {
        this._ptBuffers[zi].fill(this.EMPTY_SLOT);
        gl.texSubImage3D(
          gl.TEXTURE_2D_ARRAY, 0,
          0, 0, zi, this.PT_SIZE, this.PT_SIZE, 1,
          gl.RED_INTEGER, gl.UNSIGNED_SHORT, this._ptBuffers[zi]
        );
      }
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    }
    return true;
  }

  _setPageTableCell(z, x, y, slotVal) {
    const zi = z - this.MIN_Z;
    if (zi < 0 || zi >= this.NUM_Z) return;
    const rx = x - this.ptOrigin[zi * 2];
    const ry = y - this.ptOrigin[zi * 2 + 1];
    if (rx < 0 || ry < 0 || rx >= this.PT_SIZE || ry >= this.PT_SIZE) return;
    this._ptBuffers[zi][ry * this.PT_SIZE + rx] = slotVal;
    const gl = this.gl;
    this._singleSlotBuf[0] = slotVal;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.pageTableTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
    gl.texSubImage3D(
      gl.TEXTURE_2D_ARRAY, 0,
      rx, ry, zi, 1, 1, 1,
      gl.RED_INTEGER, gl.UNSIGNED_SHORT, this._singleSlotBuf
    );
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  }

  _tileCenterDistSq(z, x, y, camX, camY) {
    const n = 1 << z;
    const lonDeg = ((x + 0.5) / n) * 360.0 - 180.0;
    const mercN = Math.PI - (2.0 * Math.PI * (y + 0.5)) / n;
    const latRad = Math.atan(Math.sinh(mercN));
    const lonRad = lonDeg * (Math.PI / 180.0);
    const e = (lonRad - this.originLonRad) * Math.max(0.05, Math.cos(latRad)) / this.invN;
    const north = (latRad - this.originLatRad) / this.invM;
    const dx = e - camX;
    const dy = north - camY;
    return dx * dx + dy * dy;
  }

  _allocateSlot(excludeRecent = true) {
    if (this.freeSlots.length > 0) return this.freeSlots.pop();
    const now = performance.now();
    const camX = this._lastCamX || 0;
    const camY = this._lastCamY || 0;
    // Protect tiles seen within the last ~2.5s (or last 8 update cycles) so sparse-ray jitter
    // never evicts a currently visible tile during rotation.
    const recentFrameFloor = this.frameSeq - 8;
    const recentTimeFloor = now - 2500;
    let victim = null;
    let victimScore = -Infinity;
    for (const entry of this.loaded.values()) {
      if (excludeRecent && (entry.lastUsedFrame >= recentFrameFloor || entry.lastUsedTime >= recentTimeFloor)) {
        continue;
      }
      // Prefer evicting tiles that are BOTH older AND farther from the current camera
      // (so rotating 360° in place keeps surrounding nearby tiles resident; never penalize high z!).
      const ageSec = Math.max(0.0, (now - (entry.lastUsedTime || 0)) * 0.001);
      const distKm = Math.sqrt(this._tileCenterDistSq(entry.z, entry.x, entry.y, camX, camY)) * 0.001;
      const score = ageSec * 4.0 + distKm * 1.5;
      if (score > victimScore) {
        victimScore = score;
        victim = entry;
      }
    }
    if (!victim && excludeRecent) return this._allocateSlot(false);
    if (!victim) return -1;
    this.loaded.delete(victim.key);
    this._setPageTableCell(victim.z, victim.x, victim.y, this.EMPTY_SLOT);
    return victim.slot;
  }

  _generateLayerMipmaps(slot) {
    if (!this._blitMipSupported) return;
    const gl = this.gl;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this._srcFbo);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this._dstFbo);
    let size = this.TILE_SIZE;
    for (let lvl = 0; lvl < this.MIP_LEVELS - 1; lvl++) {
      const next = Math.max(1, size >> 1);
      gl.framebufferTextureLayer(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this.atlasTex, lvl, slot);
      gl.framebufferTextureLayer(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this.atlasTex, lvl + 1, slot);
      if (lvl === 0 && !this._blitChecked) {
        this._blitChecked = true;
        const okRead = gl.checkFramebufferStatus(gl.READ_FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
        const okDraw = gl.checkFramebufferStatus(gl.DRAW_FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
        if (!okRead || !okDraw) {
          this._blitMipSupported = false;
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.atlasTex);
          gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          break;
        }
      }
      gl.blitFramebuffer(0, 0, size, size, 0, 0, next, next, gl.COLOR_BUFFER_BIT, gl.LINEAR);
      size = next;
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
  }

  _uploadTileBitmap(z, x, y, bitmap) {
    if (!this.ready) return;
    const key = `${z}/${x}/${y}`;
    const now = performance.now();
    const existing = this.loaded.get(key);
    if (existing) {
      existing.lastUsedFrame = this.frameSeq;
      existing.lastUsedTime = now;
      return;
    }
    const slot = this._allocateSlot(true);
    if (slot < 0) return;

    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.atlasTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texSubImage3D(
      gl.TEXTURE_2D_ARRAY, 0,
      0, 0, slot, this.TILE_SIZE, this.TILE_SIZE, 1,
      gl.RGBA, gl.UNSIGNED_BYTE, bitmap
    );
    this._generateLayerMipmaps(slot);

    const entry = { key, z, x, y, slot, lastUsedFrame: this.frameSeq, lastUsedTime: now };
    this.loaded.set(key, entry);
    this._setPageTableCell(z, x, y, slot);
  }

  _registerNeeded(neededMap, z, x, y, priority, now) {
    if (z < this.MIN_Z || z > this.MAX_Z) return false;
    const n = 1 << z;
    if (x < 0 || y < 0 || x >= n || y >= n) return false;
    const zi = z - this.MIN_Z;
    const rx = x - this.ptOrigin[zi * 2];
    const ry = y - this.ptOrigin[zi * 2 + 1];
    if (rx < 0 || ry < 0 || rx >= this.PT_SIZE || ry >= this.PT_SIZE) return false;

    const key = `${z}/${x}/${y}`;
    const loaded = this.loaded.get(key);
    if (loaded) {
      loaded.lastUsedFrame = this.frameSeq;
      loaded.lastUsedTime = now;
      return true;
    }
    const failedAt = this.failedUntil.get(key);
    if (failedAt && now < failedAt) return false;
    const prev = neededMap.get(key);
    if (!prev || priority < prev.priority) {
      neededMap.set(key, { key, z, x, y, priority });
    }
    return false;
  }

  update(viewer, now, force = false) {
    if (!this.ready || !viewer || !viewer.meta || !viewer.meta.bounds || !viewer.farHeightData) return;
    if (!force && now - this._lastUpdateTime < 140) return;
    this._lastUpdateTime = now;
    this.frameSeq++;

    const b = viewer.meta.bounds;
    const rEff = viewer.meta.r_eff || 7315000.0;
    const roX = viewer.camPos[0], roY = viewer.camPos[1], roZ = viewer.camPos[2];
    this._lastCamX = roX;
    this._lastCamY = roY;
    const az = viewer.azimuth, el = viewer.elevation;
    const fX = Math.sin(az) * Math.cos(el), fY = Math.cos(az) * Math.cos(el), fZ = Math.sin(el);
    const rX = Math.cos(az), rY = -Math.sin(az);
    const uX = -Math.sin(az) * Math.sin(el), uY = -Math.cos(az) * Math.sin(el), uZ = Math.cos(el);

    const cssW = Math.max(1, viewer.canvas.clientWidth || 1280);
    const cssH = Math.max(1, viewer.canvas.clientHeight || 720);
    const aspect = cssW / cssH;
    const outFrame = viewer.computeOutputFrame(cssW, cssH);
    const eqVfov = outFrame.canvasEqVfovRad;
    const tanHalfH = Math.tan(viewer.hfov * 0.5);
    const tanHalfV = tanHalfH / aspect;
    // Use the exact same autoScale-invariant VT pixel scale as the fragment shader!
    const pixelScale = typeof viewer.getVtPixelScale === "function"
      ? viewer.getVtPixelScale()
      : (viewer.projection === 1 ? eqVfov : 2.0 * tanHalfV) / Math.max(1, cssH * Math.min(window.devicePixelRatio || 1, 1.5));

    const needed = new Map();
    const MERC_WORLD = 40075016.68557849;
    const maxRayT = Math.min(150000.0, Math.hypot(b.x1 - b.x0, b.y1 - b.y0));
    const cols = 22, rows = 14;

    for (let ry = 0; ry < rows; ry++) {
      const v = (ry + 0.5) / rows;
      const ndcY = (0.5 - v) * 2.0;
      for (let rx = 0; rx < cols; rx++) {
        const u = (rx + 0.5) / cols;
        const ndcX = (u - 0.5) * 2.0;
        let dx, dy, dz;
        if (viewer.projection === 1) {
          const a = az + (u - 0.5) * viewer.hfov;
          const p = Math.max(-1.56, Math.min(1.56, el + (0.5 - v) * eqVfov));
          dx = Math.sin(a) * Math.cos(p); dy = Math.cos(a) * Math.cos(p); dz = Math.sin(p);
        } else {
          dx = fX + ndcX * tanHalfH * rX + ndcY * tanHalfV * uX;
          dy = fY + ndcX * tanHalfH * rY + ndcY * tanHalfV * uY;
          dz = fZ + ndcY * tanHalfV * uZ;
          const invL = 1.0 / Math.hypot(dx, dy, dz);
          dx *= invL; dy *= invL; dz *= invL;
        }

        let t = 80.0, hit = false, hitX = roX, hitY = roY, hitT = t;
        for (let s = 0; s < 48 && t < maxRayT; s++) {
          const px = roX + dx * t, py = roY + dy * t;
          if (px < b.x0 || px > b.x1 || py < b.y0 || py > b.y1) {
            if (t > 5000.0) break;
            t += 400.0;
            continue;
          }
          const hRaw = viewer.sampleHeightAt(px, py);
          const hCurved = hRaw - (px * px + py * py) / (2.0 * rEff);
          const diff = (roZ + dz * t) - hCurved;
          if (diff <= 0.0) { hit = true; hitX = px; hitY = py; hitT = t; break; }
          t += Math.max(80.0, Math.min(2600.0, diff * 0.45 + t * 0.06));
        }
        if (!hit) continue;

        const [lon, lat] = this.enuToLonLat(hitX, hitY);
        const cosLat = Math.max(0.05, Math.cos(lat * (Math.PI / 180.0)));
        const mPerPx = Math.max(0.4, hitT * pixelScale);
        const desiredZ = Math.max(
          this.MIN_Z,
          Math.min(this.activeMaxZoom, Math.round(Math.log2((MERC_WORLD * cosLat) / (256.0 * mPerPx * 0.9)) + this.zoomBias))
        );
        const centerBias = 1.0 + 0.35 * (ndcX * ndcX + ndcY * ndcY);

        // If desiredZ recently 404'd for this location, step down immediately to the next available zoom
        let targetZ = desiredZ;
        let tx = 0, ty = 0;
        while (targetZ >= this.MIN_Z) {
          [tx, ty] = OrthoVirtualTexture.lonLatToTile(lon, lat, targetZ);
          const failUntil = this.failedUntil.get(`${targetZ}/${tx}/${ty}`);
          if (!failUntil || now >= failUntil || targetZ === this.MIN_Z) break;
          targetZ--;
        }

        const prioMain = hitT * centerBias;
        const alreadyLoaded = this._registerNeeded(needed, targetZ, tx, ty, prioMain + 40000.0, now);
        // Warm 4-adjacent neighbors at targetZ for close/mid ridges so steep flanks never miss a border tile
        if (hitT < 16000.0) {
          const adjPrio = prioMain + 65000.0;
          this._registerNeeded(needed, targetZ, tx - 1, ty, adjPrio, now);
          this._registerNeeded(needed, targetZ, tx + 1, ty, adjPrio, now);
          this._registerNeeded(needed, targetZ, tx, ty - 1, adjPrio, now);
          this._registerNeeded(needed, targetZ, tx, ty + 1, adjPrio, now);
        }
        // Only fetch a single coarse quick-preview ancestor (targetZ - 2) when targetZ is NOT yet loaded!
        // Saves ~55% of GPU atlas slots so 360° surrounding high-res tiles stay resident without LRU thrashing.
        if (!alreadyLoaded && targetZ >= this.MIN_Z + 2) {
          const previewZ = targetZ - 2;
          this._registerNeeded(needed, previewZ, tx >> 2, ty >> 2, prioMain, now);
        }
      }
    }

    // Light camera-surround warmup at z=15 (3x3) so spinning 360° in place always has immediate high-res coverage
    const [camLon, camLat] = this.enuToLonLat(roX, roY);
    const wz = Math.min(this.activeMaxZoom, 15);
    const [cx, cy] = OrthoVirtualTexture.lonLatToTile(camLon, camLat, wz);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const ringPrio = 95000.0 + (dx * dx + dy * dy) * 500.0;
        this._registerNeeded(needed, wz, cx + dx, cy + dy, ringPrio, now);
      }
    }

    const nextQueue = [];
    for (const item of needed.values()) {
      if (!this.inflight.has(item.key)) nextQueue.push(item);
    }
    nextQueue.sort((a, b) => a.priority - b.priority);
    this.queue = nextQueue;
    this._pumpQueue();
  }

  _pumpQueue() {
    const epoch = this._sourceEpoch;
    const src = this.source;
    while (this.inflight.size < this.MAX_CONCURRENT && this.queue.length > 0) {
      const item = this.queue.shift();
      if (this.loaded.has(item.key) || this.inflight.has(item.key)) continue;
      item.epoch = epoch;
      item.source = src;
      this.inflight.set(item.key, item);
      this._fetchTile(item);
    }
  }

  async _fetchTile(item) {
    const { key, z, x, y, epoch, source } = item;
    try {
      const resp = await fetch(`/api/tile/ortho/${z}/${x}/${y}.jpg?src=${encodeURIComponent(source)}`, { cache: "force-cache" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      if (epoch !== this._sourceEpoch) return;
      let bitmap = null;
      if (typeof createImageBitmap === "function") {
        bitmap = await createImageBitmap(blob);
      } else {
        bitmap = await new Promise((resolve, reject) => {
          const url = URL.createObjectURL(blob);
          const im = new Image();
          im.onload = () => { URL.revokeObjectURL(url); resolve(im); };
          im.onerror = (e) => { URL.revokeObjectURL(url); reject(e); };
          im.src = url;
        });
      }
      if (this.ready && bitmap) {
        if (epoch === this._sourceEpoch) {
          this._uploadTileBitmap(z, x, y, bitmap);
          if (this._onTileUploaded) this._onTileUploaded();
        }
        if (typeof bitmap.close === "function") bitmap.close();
      }
    } catch (_err) {
      if (epoch === this._sourceEpoch) {
        this.failedUntil.set(key, performance.now() + 30000);
      }
    } finally {
      if (epoch === this._sourceEpoch) {
        this.inflight.delete(key);
        this._pumpQueue();
      }
    }
  }

  configure(cfg = {}) {
    if (!cfg || typeof cfg !== "object") return;
    if (cfg.max_zoom != null && Number.isFinite(Number(cfg.max_zoom))) {
      this.activeMaxZoom = Math.max(this.MIN_Z, Math.min(this.MAX_Z, Math.round(Number(cfg.max_zoom))));
    }
    if (cfg.zoom_bias != null && Number.isFinite(Number(cfg.zoom_bias))) {
      this.zoomBias = Math.max(-2.0, Math.min(2.0, Number(cfg.zoom_bias)));
    }
    if (cfg.max_concurrent != null && Number.isFinite(Number(cfg.max_concurrent))) {
      this.MAX_CONCURRENT = Math.max(2, Math.min(24, Math.round(Number(cfg.max_concurrent))));
    }
  }

  bindUniforms(program, atlasUnit = 5, pageTableUnit = 6) {
    const gl = this.gl;
    if (!this._uLocs || this._uProg !== program) {
      this._uProg = program;
      this._uLocs = {
        enabled: gl.getUniformLocation(program, "u_vt_enabled"),
        maxZoom: gl.getUniformLocation(program, "u_vt_max_zoom"),
        zoomBias: gl.getUniformLocation(program, "u_vt_zoom_bias"),
        originRad: gl.getUniformLocation(program, "u_vt_origin_rad"),
        invRadii: gl.getUniformLocation(program, "u_vt_inv_radii"),
        ptOrigin: gl.getUniformLocation(program, "u_vt_pt_origin") || gl.getUniformLocation(program, "u_vt_pt_origin[0]"),
        atlas: gl.getUniformLocation(program, "u_vtAtlas"),
        pageTable: gl.getUniformLocation(program, "u_vtPageTable"),
      };
    }
    const u = this._uLocs;
    const active = this.ready && this.loaded.size > 0 ? 1 : 0;
    gl.uniform1i(u.enabled, active);
    if (u.maxZoom) gl.uniform1i(u.maxZoom, this.activeMaxZoom);
    if (u.zoomBias) gl.uniform1f(u.zoomBias, this.zoomBias);
    gl.uniform2f(u.originRad, this.originLatRad, this.originLonRad);
    gl.uniform2f(u.invRadii, this.invM, this.invN);
    if (u.ptOrigin) gl.uniform2iv(u.ptOrigin, this.ptOrigin);

    gl.activeTexture(gl.TEXTURE0 + atlasUnit);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.atlasTex);
    gl.uniform1i(u.atlas, atlasUnit);

    gl.activeTexture(gl.TEXTURE0 + pageTableUnit);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.pageTableTex);
    gl.uniform1i(u.pageTable, pageTableUnit);
  }

  getStats() {
    return {
      ready: this.ready,
      loaded: this.loaded.size,
      capacity: this.maxLayers,
      inflight: this.inflight.size,
      queued: this.queue.length,
    };
  }

  dispose() {
    const gl = this.gl;
    if (this.atlasTex) gl.deleteTexture(this.atlasTex);
    if (this.pageTableTex) gl.deleteTexture(this.pageTableTex);
    if (this._srcFbo) gl.deleteFramebuffer(this._srcFbo);
    if (this._dstFbo) gl.deleteFramebuffer(this._dstFbo);
    this.atlasTex = null;
    this.pageTableTex = null;
    this.loaded.clear();
    this.queue = [];
    this.ready = false;
  }
}

if (typeof window !== "undefined") {
  window.OrthoVirtualTexture = OrthoVirtualTexture;
}
