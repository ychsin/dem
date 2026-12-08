const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const stage = document.getElementById("stage");
const loadingTag = document.getElementById("loadingTag");
const zoomLabel = document.getElementById("zoomLabel");

let img = new Image();
let imgW = 0, imgH = 0;
let scale = 1, offsetX = 0, offsetY = 0;
let isDragging = false, dragMoved = false, lastX = 0, lastY = 0;
let showCrosshair = true;
let showPoints = true;
let snapRadiusCss = 24;
let cursorCx = -1, cursorCy = -1;
let pins = [];
let buf = null;
let queryMode = "binary";
let boundaryXY = new Int32Array(0);
let allVisiblePoints = [];
let visiblePoints = [];
let enabledGrades = new Set([1, 2, 3, 4, 5]);
let includeLost = false;
let currentSel = null;
let remoteBusy = false;
let pendingRemote = null;
let waterBusy = false;
let pendingWater = null;
let waterNamesEnabled = false;
let cursorSeq = 0;

const GRADE_COLORS = {
  1: "#facc15", 2: "#fb923c", 3: "#38bdf8",
  4: "#4ade80", 5: "#a3e635", 6: "#c084fc",
};

function syncGpuPointFilters() {
  if (typeof gpuViewerInstance !== "undefined" && gpuViewerInstance && typeof gpuViewerInstance.setPointFilters === "function") {
    gpuViewerInstance.setPointFilters({ showPoints, enabledGrades, includeLost });
  }
}

function applyPointFilters() {
  visiblePoints = allVisiblePoints.filter((pt) => {
    const g = pt.grade >= 1 && pt.grade <= 6 ? pt.grade : 6;
    if (!enabledGrades.has(g)) return false;
    if (!includeLost && pt.status_code === "X") return false;
    return true;
  });
  document.getElementById("btnPoints").textContent = `三角點標記 (${visiblePoints.length}/${allVisiblePoints.length})`;
  syncGpuPointFilters();
  draw();
}

function parseBinary(ab) {
  const dv = new DataView(ab);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "DEMV") throw new Error("Invalid DEMV buffer");
  const w = dv.getUint32(4, true);
  const h = dv.getUint32(8, true);
  const n = w * h;
  let off = 12;
  const hit = new Uint8Array(ab, off, n); off += n;
  const lat = new Float32Array(ab.slice(off, off + n * 4)); off += n * 4;
  const lon = new Float32Array(ab.slice(off, off + n * 4)); off += n * 4;
  const elev = new Float32Array(ab.slice(off, off + n * 4)); off += n * 4;
  const dist = new Float32Array(ab.slice(off, off + n * 4)); off += n * 4;
  const az = new Float32Array(ab.slice(off, off + n * 4)); off += n * 4;
  const el = new Float32Array(ab.slice(off, off + n * 4));
  return { w, h, hit, lat, lon, elev, dist, az, el };
}

function buildTerrainBoundary(b) {
  // Exact Euclidean nearest terrain pixel for any sky/out-of-bounds cursor lies on terrain boundary.
  const coords = [];
  const { w, h, hit } = b;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (hit[row + x] !== 1) continue;
      if (
        x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
        hit[row + x - 1] === 0 || hit[row + x + 1] === 0 ||
        hit[row - w + x] === 0 || hit[row + w + x] === 0
      ) {
        coords.push(x, y);
      }
    }
  }
  return Int32Array.from(coords);
}

function findNearestTerrain(ix, iy) {
  if (!buf) return null;
  if (ix >= 0 && iy >= 0 && ix < buf.w && iy < buf.h && buf.hit[iy * buf.w + ix] === 1) {
    return { x: ix, y: iy, direct: true };
  }
  if (boundaryXY.length === 0) return null;
  let bestD2 = Infinity, bx = -1, by = -1;
  for (let i = 0; i < boundaryXY.length; i += 2) {
    const dx = boundaryXY[i] - ix;
    const dy = boundaryXY[i + 1] - iy;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2) { bestD2 = d2; bx = boundaryXY[i]; by = boundaryXY[i + 1]; }
  }
  return bx >= 0 ? { x: bx, y: by, direct: false } : null;
}

function findSnappedStone(cx, cy) {
  const snapDpr = snapRadiusCss * devicePixelRatio;
  let bestPt = null, bestDist = snapDpr;
  for (let i = 0; i < visiblePoints.length; i++) {
    const pt = visiblePoints[i];
    const sx = offsetX + (pt.px + 0.5) * scale;
    const sy = offsetY + (pt.py + 0.5) * scale;
    const d = Math.hypot(sx - cx, sy - cy);
    if (d <= bestDist) { bestDist = d; bestPt = pt; }
  }
  if (!bestPt) return null;
  return {
    kind: "stone",
    x: bestPt.px, y: bestPt.py,
    lat: bestPt.lat, lon: bestPt.lon,
    elev: bestPt.elev != null ? bestPt.elev : bestPt.dem_elev,
    dem_elev: bestPt.dem_elev,
    dist: bestPt.distance, az: bestPt.az_deg, el: bestPt.el_deg,
    point: bestPt,
  };
}

function selectForCursor(cx, cy, ix, iy) {
  const stone = findSnappedStone(cx, cy);
  if (stone) return stone;
  if (!buf) return null;
  const nt = findNearestTerrain(ix, iy);
  if (!nt) return null;
  const idx = nt.y * buf.w + nt.x;
  return {
    kind: nt.direct ? "ground" : "nearest_ground",
    x: nt.x, y: nt.y,
    lat: buf.lat[idx], lon: buf.lon[idx], elev: buf.elev[idx],
    dist: buf.dist[idx], az: buf.az[idx], el: buf.el[idx],
    point: null,
  };
}

async function pumpRemoteQuery() {
  if (remoteBusy || !pendingRemote) return;
  const req = pendingRemote;
  pendingRemote = null;
  remoteBusy = true;
  try {
    const rec = await fetch(`/api/nearest?x=${req.ix}&y=${req.iy}`).then((r) => r.json());
    if (req.seq === cursorSeq && rec && rec.hit) {
      currentSel = {
        kind: rec.direct ? "ground" : "nearest_ground",
        x: rec.x, y: rec.y,
        lat: rec.lat, lon: rec.lon, elev: rec.elev,
        dist: rec.distance, az: rec.az_deg, el: rec.el_deg,
        point: null,
        water: rec.water || null,
      };
      updateSelectionPanel(currentSel);
      draw();
    }
  } catch (_) {}
  remoteBusy = false;
  if (pendingRemote) pumpRemoteQuery();
}

async function pumpWaterQuery() {
  if (waterBusy || !pendingWater) return;
  const req = pendingWater;
  pendingWater = null;
  waterBusy = true;
  try {
    const res = await fetch(
      `/api/water?lat=${req.lat.toFixed(6)}&lon=${req.lon.toFixed(6)}&elev=${req.elev.toFixed(2)}`
    ).then((r) => r.json());
    if (req.seq === cursorSeq && currentSel && currentSel.kind !== "stone") {
      currentSel.water = res.water || null;
      updateSelectionPanel(currentSel);
      draw();
    }
  } catch (_) {}
  waterBusy = false;
  if (pendingWater) pumpWaterQuery();
}

function resizeCanvas() {
  const r = stage.getBoundingClientRect();
  canvas.width = Math.max(1, Math.floor(r.width * devicePixelRatio));
  canvas.height = Math.max(1, Math.floor(r.height * devicePixelRatio));
  draw();
}

function updateZoomLabel() {
  zoomLabel.textContent = `${Math.round((scale / devicePixelRatio) * 100)}%`;
}

function zoomAt(cx, cy, factor) {
  if (!imgW || !imgH) return;
  const newScale = Math.max(0.03, Math.min(40, scale * factor));
  offsetX = cx - (cx - offsetX) * (newScale / scale);
  offsetY = cy - (cy - offsetY) * (newScale / scale);
  scale = newScale;
  updateZoomLabel();
  draw();
}

function zoomAll() {
  if (!imgW || !imgH) return;
  const cw = canvas.width, ch = canvas.height;
  scale = Math.min(cw / imgW, ch / imgH);
  offsetX = (cw - imgW * scale) * 0.5;
  offsetY = (ch - imgH * scale) * 0.5;
  updateZoomLabel();
  draw();
}

function fitHeight() {
  if (!imgW || !imgH) return;
  const cw = canvas.width, ch = canvas.height;
  scale = ch / imgH;
  offsetX = (cw - imgW * scale) * 0.5;
  offsetY = 0;
  updateZoomLabel();
  draw();
}

function resetView() { zoomAll(); }

function screenToImage(clientX, clientY) {
  const r = canvas.getBoundingClientRect();
  const cx = (clientX - r.left) * devicePixelRatio;
  const cy = (clientY - r.top) * devicePixelRatio;
  return { ix: Math.floor((cx - offsetX) / scale), iy: Math.floor((cy - offsetY) / scale), cx, cy };
}

function drawTriangle(sx, sy, size, fill, stroke) {
  ctx.beginPath();
  ctx.moveTo(sx, sy - size);
  ctx.lineTo(sx - size * 0.9, sy + size * 0.75);
  ctx.lineTo(sx + size * 0.9, sy + size * 0.75);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.2 * devicePixelRatio;
  ctx.stroke();
}

function draw() {
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#020617";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  if (img.complete && imgW > 0) {
    ctx.imageSmoothingEnabled = scale < 3;
    ctx.drawImage(img, offsetX, offsetY, imgW * scale, imgH * scale);
  }

  if (showPoints && visiblePoints.length > 0) {
    const baseSize = 4.2 * devicePixelRatio;
    for (let i = 0; i < visiblePoints.length; i++) {
      const pt = visiblePoints[i];
      const sx = offsetX + (pt.px + 0.5) * scale;
      const sy = offsetY + (pt.py + 0.5) * scale;
      const g = pt.grade >= 1 && pt.grade <= 6 ? pt.grade : 6;
      const fill = GRADE_COLORS[g] || "#c084fc";
      const sz = g === 1 ? baseSize * 1.4 : g === 2 ? baseSize * 1.2 : g === 3 ? baseSize * 1.0 : baseSize * 0.85;
      drawTriangle(sx, sy, sz, fill, "#0f172a");
    }
  }

  pins.forEach((p, idx) => {
    const sx = offsetX + (p.x + 0.5) * scale;
    const sy = offsetY + (p.y + 0.5) * scale;
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 2 * devicePixelRatio;
    ctx.beginPath();
    ctx.arc(sx, sy, 6 * devicePixelRatio, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "#ffe4e6";
    ctx.font = `600 ${11 * devicePixelRatio}px sans-serif`;
    const tag = p.point ? `#${idx + 1} ${p.point.name}` : `#${idx + 1}`;
    ctx.fillText(tag, sx + 9 * devicePixelRatio, sy - 6 * devicePixelRatio);
  });

  if (showCrosshair && cursorCx >= 0 && cursorCy >= 0) {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.lineWidth = 1 * devicePixelRatio;
    ctx.beginPath();
    ctx.moveTo(cursorCx, 0); ctx.lineTo(cursorCx, canvas.height);
    ctx.moveTo(0, cursorCy); ctx.lineTo(canvas.width, cursorCy);
    ctx.stroke();
  }

  // Small circle representing the currently selected ground position
  if (currentSel) {
    const sx = offsetX + (currentSel.x + 0.5) * scale;
    const sy = offsetY + (currentSel.y + 0.5) * scale;
    const isStone = currentSel.kind === "stone";
    const isWater = !isStone && Boolean(currentSel.water);
    const ringCol = isStone ? "#facc15" : isWater ? "#38bdf8" : "#22d3ee";

    if (cursorCx >= 0 && cursorCy >= 0 && Math.hypot(sx - cursorCx, sy - cursorCy) > 6 * devicePixelRatio) {
      ctx.save();
      ctx.setLineDash([4 * devicePixelRatio, 4 * devicePixelRatio]);
      ctx.strokeStyle = isStone ? "rgba(250, 204, 21, 0.85)" : "rgba(34, 211, 238, 0.75)";
      ctx.lineWidth = 1.4 * devicePixelRatio;
      ctx.beginPath();
      ctx.moveTo(cursorCx, cursorCy);
      ctx.lineTo(sx, sy);
      ctx.stroke();
      ctx.restore();
    }

    const r = (isStone ? 8 : 6.5) * devicePixelRatio;
    ctx.beginPath();
    ctx.arc(sx, sy, r + 1.5 * devicePixelRatio, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(2, 6, 23, 0.9)";
    ctx.lineWidth = 2.5 * devicePixelRatio;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.strokeStyle = ringCol;
    ctx.lineWidth = 2.2 * devicePixelRatio;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(sx, sy, 2 * devicePixelRatio, 0, Math.PI * 2);
    ctx.fillStyle = ringCol;
    ctx.fill();

    let pillLabel = "", pillBorder = "#f59e0b", pillText = "#fde68a";
    if (isStone && currentSel.point) {
      const pt = currentSel.point;
      pillLabel = `▲ ${pt.name}${pt.elev != null ? ` ${Math.round(pt.elev)}m` : ""}`;
    } else if (isWater && currentSel.water) {
      const w = currentSel.water;
      const icon = w.kind === "ocean" ? "🌊" : "💧";
      pillLabel = `${icon} ${w.name}`;
      pillBorder = "#38bdf8";
      pillText = "#bae6fd";
    }
    if (pillLabel) {
      ctx.font = `600 ${12 * devicePixelRatio}px sans-serif`;
      const tw = ctx.measureText(pillLabel).width;
      const padX = 6 * devicePixelRatio, boxH = 20 * devicePixelRatio;
      let bx = sx + 12 * devicePixelRatio, by = sy - boxH - 6 * devicePixelRatio;
      if (bx + tw + padX * 2 > canvas.width) bx = sx - tw - padX * 2 - 12 * devicePixelRatio;
      if (by < 4) by = sy + 12 * devicePixelRatio;
      ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
      ctx.strokeStyle = pillBorder;
      ctx.lineWidth = 1.2 * devicePixelRatio;
      ctx.fillRect(bx, by, tw + padX * 2, boxH);
      ctx.strokeRect(bx, by, tw + padX * 2, boxH);
      ctx.fillStyle = pillText;
      ctx.fillText(pillLabel, bx + padX, by + 14 * devicePixelRatio);
    }
  }
  ctx.restore();
}

function updateSelectionPanel(sel) {
  const card = document.getElementById("selCard");
  const badge = document.getElementById("selBadge");
  const banner = document.getElementById("stoneBanner");
  const wBanner = document.getElementById("waterBanner");
  const selActions = document.getElementById("selActions");
  card.classList.remove("selected-stone", "selected-water", "selected-ground");
  if (!sel) {
    badge.className = "badge idle"; badge.textContent = "無地形資料";
    banner.style.display = "none";
    wBanner.style.display = "none";
    selActions.style.display = "none";
    ["sLat", "sLon", "sElev", "sDist", "sAzEl", "sPx"].forEach((id) => (document.getElementById(id).textContent = "-"));
    return;
  }
  selActions.style.display = "flex";
  document.getElementById("selMapsLink").href = `https://www.google.com/maps?q=${sel.lat.toFixed(6)},${sel.lon.toFixed(6)}`;
  if (sel.kind === "stone" && sel.point) {
    const pt = sel.point;
    card.classList.add("selected-stone");
    badge.className = "badge stone"; badge.textContent = "三角點基石（優先）";
    banner.style.display = "block";
    wBanner.style.display = "none";
    document.getElementById("stName").textContent = pt.name;
    const details = [
      pt.grade_label,
      pt.number ? `#${pt.number}` : "",
      pt.stone_type,
      pt.status ? `現況:${pt.status}(${pt.status_code})` : "",
      pt.map_name ? `圖幅:${pt.map_name}` : "",
    ].filter(Boolean);
    document.getElementById("stMeta").textContent = details.join(" · ");
    document.getElementById("sElev").textContent = pt.elev != null
      ? `${pt.elev.toFixed(1)} m (DEM ${pt.dem_elev.toFixed(1)} m)` : `${pt.dem_elev.toFixed(1)} m`;
  } else if (sel.water) {
    const w = sel.water;
    card.classList.add("selected-water");
    banner.style.display = "none";
    wBanner.style.display = "block";
    badge.className = "badge water";
    badge.textContent = w.kind_label || "水域";
    document.getElementById("wtName").textContent = w.name;
    const sub = [w.kind_label, w.basin ? `水系/別名：${w.basin}` : ""].filter(Boolean).join(" · ");
    document.getElementById("wtMeta").textContent = sub;
    document.getElementById("sElev").textContent = `${sel.elev.toFixed(1)} m`;
  } else {
    card.classList.add("selected-ground");
    banner.style.display = "none";
    wBanner.style.display = "none";
    badge.className = sel.kind === "ground" ? "badge ground" : "badge snapped";
    badge.textContent = sel.kind === "ground" ? "地形點" : "最近地形點";
    document.getElementById("sElev").textContent = `${sel.elev.toFixed(1)} m`;
  }
  document.getElementById("sLat").textContent = `${sel.lat.toFixed(6)}°`;
  document.getElementById("sLon").textContent = `${sel.lon.toFixed(6)}°`;
  document.getElementById("sDist").textContent = `${(sel.dist / 1000).toFixed(3)} km`;
  document.getElementById("sAzEl").textContent = `${sel.az.toFixed(2)}° / ${sel.el >= 0 ? "+" : ""}${sel.el.toFixed(2)}°`;
  document.getElementById("sPx").textContent = `(${sel.x}, ${sel.y})`;
}

function renderPins() {
  const el = document.getElementById("pinList");
  const tabPins = document.getElementById("tabPins");
  if (tabPins) tabPins.textContent = `已釘選 (${pins.length})`;
  el.innerHTML = "";
  if (pins.length === 0) {
    el.innerHTML = '<div style="color:#64748b;font-size:11px;padding:6px 0;">尚無釘選地點。</div>';
    return;
  }
  pins.forEach((p, idx) => {
    const div = document.createElement("div");
    div.className = "pin-item";
    const coordStr = `${p.lat.toFixed(6)}, ${p.lon.toFixed(6)}`;
    const title = p.point
      ? `▲ ${p.point.name} (${p.point.grade_label})`
      : p.water
        ? `${p.water.kind === "ocean" ? "🌊" : "💧"} ${p.water.name} (${p.water.kind_label})`
        : `地形點 (${p.x}, ${p.y})`;
    div.innerHTML = `
      <div><strong>#${idx + 1}</strong> ${title}</div>
      <div style="color:#94a3b8;margin-top:2px;">${p.elev.toFixed(1)} m &bull; ${(p.dist / 1000).toFixed(2)} km &bull; ${coordStr}</div>
      <div class="pin-actions">
        <a href="https://www.google.com/maps?q=${p.lat.toFixed(6)},${p.lon.toFixed(6)}" target="_blank">Google Maps</a>
        <button>複製座標</button>
      </div>`;
    div.querySelector("button").onclick = () => navigator.clipboard?.writeText(coordStr);
    el.appendChild(div);
  });
}

function inspectPointAt(clientX, clientY, extraSnapCss = 0) {
  const { ix, iy, cx, cy } = screenToImage(clientX, clientY);
  cursorCx = cx; cursorCy = cy;
  cursorSeq += 1;
  const savedSnap = snapRadiusCss;
  if (extraSnapCss > snapRadiusCss) snapRadiusCss = extraSnapCss;
  if (queryMode === "binary") {
    if (buf) {
      currentSel = selectForCursor(cx, cy, ix, iy);
      updateSelectionPanel(currentSel);
      if (waterNamesEnabled && currentSel && currentSel.kind !== "stone") {
        pendingWater = { lat: currentSel.lat, lon: currentSel.lon, elev: currentSel.elev, seq: cursorSeq };
        pumpWaterQuery();
      } else {
        pendingWater = null;
      }
    }
  } else {
    const stone = findSnappedStone(cx, cy);
    if (stone) {
      pendingRemote = null;
      currentSel = stone;
      updateSelectionPanel(currentSel);
    } else if (imgW > 0) {
      pendingRemote = { ix, iy, seq: cursorSeq };
      pumpRemoteQuery();
    }
  }
  snapRadiusCss = savedSnap;
  draw();
}

canvas.addEventListener("mousedown", (e) => { isDragging = true; dragMoved = false; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener("mouseup", () => {
  if (isDragging && !dragMoved && currentSel) { pins.push(currentSel); renderPins(); draw(); }
  isDragging = false;
});
canvas.addEventListener("mousemove", (e) => {
  if (isDragging) {
    const dx = (e.clientX - lastX) * devicePixelRatio, dy = (e.clientY - lastY) * devicePixelRatio;
    if (Math.hypot(dx, dy) > 2) dragMoved = true;
    offsetX += dx; offsetY += dy; lastX = e.clientX; lastY = e.clientY;
  }
  inspectPointAt(e.clientX, e.clientY, 0);
});

// Touch gestures for mobile: 1-finger pan / tap-to-select / double-tap zoom / 2-finger pinch zoom+pan
let touchMode = "none";
let touchStartX = 0, touchStartY = 0, touchMoved = false;
let lastPinchDist = 0, lastPinchMidX = 0, lastPinchMidY = 0;
let lastTapTime = 0, lastTapX = 0, lastTapY = 0;

canvas.addEventListener("touchstart", (e) => {
  if (e.touches.length === 1) {
    e.preventDefault();
    const t = e.touches[0];
    touchMode = "pan";
    touchStartX = lastX = t.clientX;
    touchStartY = lastY = t.clientY;
    touchMoved = false;
  } else if (e.touches.length === 2) {
    e.preventDefault();
    touchMode = "pinch";
    touchMoved = true;
    const t0 = e.touches[0], t1 = e.touches[1];
    lastPinchDist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
    lastPinchMidX = (t0.clientX + t1.clientX) * 0.5;
    lastPinchMidY = (t0.clientY + t1.clientY) * 0.5;
  }
}, { passive: false });

canvas.addEventListener("touchmove", (e) => {
  if (touchMode === "pan" && e.touches.length === 1) {
    e.preventDefault();
    const t = e.touches[0];
    const dx = (t.clientX - lastX) * devicePixelRatio;
    const dy = (t.clientY - lastY) * devicePixelRatio;
    if (Math.hypot(t.clientX - touchStartX, t.clientY - touchStartY) > 6) touchMoved = true;
    offsetX += dx; offsetY += dy;
    lastX = t.clientX; lastY = t.clientY;
    draw();
  } else if (touchMode === "pinch" && e.touches.length === 2) {
    e.preventDefault();
    const t0 = e.touches[0], t1 = e.touches[1];
    const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
    const midX = (t0.clientX + t1.clientX) * 0.5;
    const midY = (t0.clientY + t1.clientY) * 0.5;
    offsetX += (midX - lastPinchMidX) * devicePixelRatio;
    offsetY += (midY - lastPinchMidY) * devicePixelRatio;
    if (lastPinchDist > 5 && dist > 5) {
      const { cx, cy } = screenToImage(midX, midY);
      zoomAt(cx, cy, dist / lastPinchDist);
    } else {
      draw();
    }
    lastPinchDist = dist; lastPinchMidX = midX; lastPinchMidY = midY;
  }
}, { passive: false });

canvas.addEventListener("touchend", (e) => {
  if (touchMode === "pan" && !touchMoved && e.changedTouches.length === 1) {
    const t = e.changedTouches[0];
    const now = Date.now();
    if (now - lastTapTime < 300 && Math.hypot(t.clientX - lastTapX, t.clientY - lastTapY) < 28) {
      const { cx, cy } = screenToImage(t.clientX, t.clientY);
      zoomAt(cx, cy, 1.8);
      lastTapTime = 0;
    } else {
      inspectPointAt(t.clientX, t.clientY, 32);
      lastTapTime = now; lastTapX = t.clientX; lastTapY = t.clientY;
    }
  }
  if (e.touches.length === 0) {
    touchMode = "none";
  } else if (e.touches.length === 1) {
    const t = e.touches[0];
    touchMode = "pan";
    lastX = t.clientX; lastY = t.clientY;
    touchMoved = true;
  }
}, { passive: false });
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const { cx, cy } = screenToImage(e.clientX, e.clientY);
  zoomAt(cx, cy, e.deltaY < 0 ? 1.18 : 1 / 1.18);
}, { passive: false });

document.getElementById("btnZoomIn").onclick = () => zoomAt(canvas.width * 0.5, canvas.height * 0.5, 1.35);
document.getElementById("btnZoomOut").onclick = () => zoomAt(canvas.width * 0.5, canvas.height * 0.5, 1 / 1.35);
document.getElementById("btnZoomAll").onclick = zoomAll;
document.getElementById("btnFitHeight").onclick = fitHeight;
window.addEventListener("keydown", (e) => {
  if (isGpuMode) return;
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT")) return;
  if (e.key === "+" || e.key === "=") zoomAt(canvas.width * 0.5, canvas.height * 0.5, 1.35);
  else if (e.key === "-") zoomAt(canvas.width * 0.5, canvas.height * 0.5, 1 / 1.35);
  else if (e.key === "0") zoomAll();
  else if (e.key === "h" || e.key === "H") fitHeight();
});
document.getElementById("btnCrosshair").onclick = (e) => { showCrosshair = !showCrosshair; e.target.classList.toggle("active", showCrosshair); draw(); };
document.getElementById("btnPoints").onclick = (e) => { showPoints = !showPoints; e.target.classList.toggle("active", showPoints); syncGpuPointFilters(); draw(); };
document.getElementById("snapSlider").oninput = (e) => { snapRadiusCss = Number(e.target.value); document.getElementById("snapVal").textContent = `${snapRadiusCss}px`; };
document.getElementById("btnClearPins").onclick = () => { pins = []; renderPins(); draw(); };
document.getElementById("btnPinCurrent").onclick = () => {
  if (currentSel) { pins.push(currentSel); renderPins(); draw(); }
};

// Inspect / Pins tab switch
const tabInspect = document.getElementById("tabInspect");
const tabPins = document.getElementById("tabPins");
const paneInspect = document.getElementById("paneInspect");
const panePins = document.getElementById("panePins");
function switchInspectTab(tab) {
  const showPins = tab === "pins";
  if (tabInspect) tabInspect.classList.toggle("active", !showPins);
  if (tabPins) tabPins.classList.toggle("active", showPins);
  if (paneInspect) paneInspect.style.display = showPins ? "none" : "";
  if (panePins) panePins.style.display = showPins ? "" : "none";
}
if (tabInspect) tabInspect.onclick = () => switchInspectTab("inspect");
if (tabPins) tabPins.onclick = () => switchInspectTab("pins");

const CAMERA_PRESETS = {
  yushan: { name: "yushan_view", proj: "pinhole", lat: 23.4875, lon: 120.9594, alt: 3860, altMode: "msl", az: 185, el: 0, hfov: 65, vfov: 38, outWidth: 1920, outHeight: 1080, maxDist: 80000, haze: "" },
  taipei101: { name: "taipei101_pano", proj: "equirectangular", lat: 25.03396, lon: 121.56447, alt: 400, altMode: "msl", az: 200, el: -2, hfov: 360, vfov: 45, outWidth: 3600, outHeight: 450, maxDist: 80000, haze: "" },
  hehuan: { name: "hehuan_pano", proj: "equirectangular", lat: 24.1425, lon: 121.2715, alt: 3425, altMode: "msl", az: 180, el: -2, hfov: 180, vfov: 45, outWidth: 2400, outHeight: 600, maxDist: 90000, haze: "" },
  sunmoon: { name: "sunmoon_lake", proj: "pinhole", lat: 23.8685, lon: 120.9278, alt: 920, altMode: "msl", az: 220, el: -6, hfov: 70, vfov: 40, outWidth: 1920, outHeight: 1080, maxDist: 70000, haze: "" },
  fuji: { name: "mt_fuji_kawaguchiko", proj: "pinhole", lat: 35.5225, lon: 138.7580, alt: 900, altMode: "msl", az: 190, el: 6, hfov: 60, vfov: 36, outWidth: 1920, outHeight: 1080, maxDist: 75000, haze: "" },
  yarigatake: { name: "yarigatake_alps", proj: "pinhole", lat: 36.2905, lon: 137.6480, alt: 3190, altMode: "msl", az: 0, el: -1, hfov: 65, vfov: 39, outWidth: 1920, outHeight: 1080, maxDist: 75000, haze: "" },
};

function computeAspectRatioLabel(w, h) {
  const r = w / Math.max(1, h);
  if (Math.abs(r - 16 / 9) < 0.03) return "16:9";
  if (Math.abs(r - 16 / 10) < 0.03) return "16:10";
  if (Math.abs(r - 4 / 3) < 0.03) return "4:3";
  if (Math.abs(r - 3 / 2) < 0.03) return "3:2";
  if (Math.abs(r - 1) < 0.03) return "1:1";
  return r >= 2.0 ? `${Math.round(r)}:1` : `${w}×${h}`;
}

function derivePinholeVfov(hfovDeg, outW, outH) {
  const aspect = Math.max(0.1, outW / Math.max(1, outH));
  const halfH = Math.max(2, Math.min(86, hfovDeg * 0.5)) * (Math.PI / 180.0);
  return Number(Math.max(5, Math.min(170, 2.0 * Math.atan(Math.tan(halfH) / aspect) * (180.0 / Math.PI))).toFixed(1));
}

function derivePinholeHfovFromVfov(vfovDeg, aspect = 16 / 9) {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.1 ? aspect : (16 / 9);
  const halfV = Math.max(2, Math.min(84, Number(vfovDeg) * 0.5)) * (Math.PI / 180.0);
  return Number(Math.max(5, Math.min(170, 2.0 * Math.atan(Math.tan(halfV) * safeAspect) * (180.0 / Math.PI))).toFixed(1));
}

function _parseGoogleEarth3DUrl(text, aspectRatio) {
  const geMatch = text.match(
    /@(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)a,(\d+(?:\.\d+)?)d,(\d+(?:\.\d+)?)y,(-?\d+(?:\.\d+)?)h,(-?\d+(?:\.\d+)?)t(?:,(-?\d+(?:\.\d+)?)r)?/i
  );
  if (!geMatch) return null;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const tgtLat = parseFloat(geMatch[1]), tgtLon = parseFloat(geMatch[2]);
  const tgtAltMsl = parseFloat(geMatch[3]), distM = parseFloat(geMatch[4]);
  const vfov = clamp(parseFloat(geMatch[5]), 5, 150);
  const heading = parseFloat(geMatch[6]), tilt = clamp(parseFloat(geMatch[7]), 0, 89.9);
  if (!(tgtLat >= -90 && tgtLat <= 90 && tgtLon >= -180 && tgtLon <= 180 && Number.isFinite(tgtAltMsl) && Number.isFinite(distM))) return null;
  const tiltRad = (tilt * Math.PI) / 180.0, azRad = (heading * Math.PI) / 180.0;
  const horizBack = distM * Math.sin(tiltRad), dz = distM * Math.cos(tiltRad);
  const dN = -horizBack * Math.cos(azRad), dE = -horizBack * Math.sin(azRad);
  const cosLat = Math.max(0.05, Math.cos((tgtLat * Math.PI) / 180.0));
  const camLat = clamp(tgtLat + dN / 111132.95, -89.9999, 89.9999);
  const camLon = tgtLon + dE / (111412.84 * cosLat);
  const camAltMsl = Math.round(tgtAltMsl + dz);
  const az = Number((((heading % 360) + 360) % 360).toFixed(1));
  const el = Number(clamp(tilt - 90.0, -89.9, 89.9).toFixed(1));
  const hfov = derivePinholeHfovFromVfov(vfov, aspectRatio);
  return {
    kind: "Google Earth 3D",
    patch: { lat: camLat, lon: camLon, alt: camAltMsl, altMode: "msl", az, el, hfov, proj: "pinhole" },
    summary: `Google Earth 3D · ${camLat.toFixed(5)}, ${camLon.toFixed(5)} · ${camAltMsl}m MSL · 方位 ${az}° · 仰角 ${el}° · HFOV ${hfov}°`,
  };
}

function buildGoogleMaps3DUrl(st, liveAglM = null) {
  if (!st || !Number.isFinite(st.lat) || !Number.isFinite(st.lon)) return "https://www.google.com/maps";
  const agl = st.altMode === "agl" ? st.alt : (Number.isFinite(liveAglM) ? liveAglM : 120);
  const a = Math.max(10, Math.round(agl));
  const y = Math.max(15, Math.min(100, Number(st.vfov || 35))).toFixed(1);
  const h = ((((Number(st.az) || 0) % 360) + 360) % 360).toFixed(2);
  const t = Math.max(0, Math.min(90, (Number(st.el) || 0) + 90)).toFixed(2);
  return `https://www.google.com/maps/@${st.lat.toFixed(6)},${st.lon.toFixed(6)},${a}a,${y}y,${h}h,${t}t/data=!3m1!1e3`;
}

function parseGoogleMapsCameraUrl(rawInput, aspectRatio = 16 / 9) {
  const raw = String(rawInput || "").trim();
  if (!raw) return null;
  const urlMatch = raw.match(/https?:\/\/\S+/i);
  const text = urlMatch ? urlMatch[0] : raw;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const normAz = (deg) => Number((((Number(deg) % 360) + 360) % 360).toFixed(1));
  const validLatLon = (la, lo) => Number.isFinite(la) && Number.isFinite(lo) && la >= -90 && la <= 90 && lo >= -180 && lo <= 180;

  const ge = _parseGoogleEarth3DUrl(text, aspectRatio);
  if (ge) return ge;

  const atMatch = text.match(/@(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?),([^/?#]+)/);
  if (atMatch) {
    const lat = parseFloat(atMatch[1]), lon = parseFloat(atMatch[2]);
    if (validLatLon(lat, lon)) {
      const tokens = {};
      for (const seg of atMatch[3].split(",")) {
        const m = seg.trim().match(/^(-?\d+(?:\.\d+)?)([a-z])$/i);
        if (m) tokens[m[2].toLowerCase()] = parseFloat(m[1]);
      }
      if (tokens.a != null && Number.isFinite(tokens.a)) {
        const isStreetView =
          Math.abs(tokens.a - 3.0) < 0.01 &&
          (/!1e1(?:[!/?#]|$)/.test(text) || (tokens.t != null && tokens.t > 90.05) || (tokens.y != null && tokens.y >= 60));
        if (isStreetView) {
          const az = normAz(tokens.h != null ? tokens.h : 0);
          const el = Number(clamp((tokens.t != null ? tokens.t : 90) - 90.0, -89.9, 89.9).toFixed(1));
          const hfov = Number(clamp(tokens.y != null ? tokens.y : 75, 15, 130).toFixed(1));
          return {
            kind: "Google Maps 街景",
            patch: { lat, lon, alt: 2, altMode: "agl", az, el, hfov, proj: "pinhole" },
            summary: `Google Maps 街景 · ${lat.toFixed(5)}, ${lon.toFixed(5)} · 2m AGL · 方位 ${az}° · 仰角 ${el}° · HFOV ${hfov}°`,
          };
        }
        const alt = Math.max(2, Math.round(tokens.a));
        const az = normAz(tokens.h != null ? tokens.h : 0);
        const el = Number(clamp((tokens.t != null ? tokens.t : 0) - 90.0, -89.9, 89.9).toFixed(1));
        const vfov = clamp(tokens.y != null ? tokens.y : 35, 5, 150);
        const hfov = derivePinholeHfovFromVfov(vfov, aspectRatio);
        return {
          kind: "Google Maps 3D",
          patch: { lat, lon, alt, altMode: "agl", az, el, hfov, proj: "pinhole" },
          summary: `Google Maps 3D · ${lat.toFixed(5)}, ${lon.toFixed(5)} · ${alt}m AGL · 方位 ${az}° · 仰角 ${el}° · HFOV ${hfov}°`,
        };
      }
      if (tokens.m != null && Number.isFinite(tokens.m)) {
        const alt = Math.round(clamp(tokens.m, 30, 30000));
        return {
          kind: "Google Maps 2D 衛星",
          patch: { lat, lon, alt, altMode: "agl", az: 0, el: -65, proj: "pinhole" },
          summary: `Google Maps 衛星 · ${lat.toFixed(5)}, ${lon.toFixed(5)} · ${alt}m AGL · 俯角 -65°`,
        };
      }
      if (tokens.z != null && Number.isFinite(tokens.z)) {
        const alt = Math.round(clamp((40075016 * Math.cos((lat * Math.PI) / 180.0)) / Math.pow(2, tokens.z + 1), 80, 15000));
        return {
          kind: "Google Maps 2D 地圖",
          patch: { lat, lon, alt, altMode: "agl" },
          summary: `Google Maps 地圖 · ${lat.toFixed(5)}, ${lon.toFixed(5)} · 約 ${alt}m AGL（保留目前方位與仰角）`,
        };
      }
    }
  }

  const fallbackMatch =
    text.match(/!3d(-?\d+(?:\.\d+)?)!4d(-?\d+(?:\.\d+)?)/) ||
    text.match(/[?&](?:q|ll|center)=(-?\d+(?:\.\d+)?)(?:,|%2C|\+|\s)+(-?\d+(?:\.\d+)?)/i) ||
    raw.match(/^\s*(-?\d+(?:\.\d+)?)\s*[,，\s]\s*(-?\d+(?:\.\d+)?)\s*$/);
  if (fallbackMatch) {
    const lat = parseFloat(fallbackMatch[1]), lon = parseFloat(fallbackMatch[2]);
    if (validLatLon(lat, lon)) {
      return {
        kind: "座標匯入",
        patch: { lat, lon, alt: 300, altMode: "agl" },
        summary: `座標匯入 · ${lat.toFixed(5)}, ${lon.toFixed(5)} · 300m AGL`,
      };
    }
  }
  return null;
}

window.parseGoogleMapsCameraUrl = parseGoogleMapsCameraUrl;
window.buildGoogleMaps3DUrl = buildGoogleMaps3DUrl;

const cameraStore = (() => {
  let defaultRangeM = 75000;
  let sceneOrigin = null;
  const state = {
    lat: 23.4875, lon: 120.9594, alt: 3860, altMode: "msl",
    az: 185.0, el: 0.0, hfov: 65.0, vfov: 39.6, proj: "pinhole",
    maxDist: 75000, haze: "", outWidth: 1920, outHeight: 1080,
    showSafeFrame: true, suggestedName: "",
  };
  const get = () => ({ ...state });
  const getSceneOrigin = () => (sceneOrigin ? { ...sceneOrigin } : null);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const num = (v) => (v != null && v !== "" && isFinite(Number(v)) ? Number(v) : null);

  function setDefaultRange(rangeM) {
    const val = Math.round(Number(rangeM));
    if (!Number.isFinite(val) || val < 500) return;
    if (state.maxDist === defaultRangeM) state.maxDist = val;
    defaultRangeM = val;
    syncCameraPanelFromStore(true);
  }

  function setSceneOriginFromInfo(info) {
    const c = info?.metadata?.camera, r = info?.metadata?.render || {};
    if (!info || !info.has_scene || !c) { sceneOrigin = null; updateDivergeBanner(); return; }
    const w = info.width || 1920, h = info.height || 1080;
    const proj = c.projection === "equirectangular" ? "equirectangular" : "pinhole";
    const hfov = Number(c.hfov_deg || 65);
    const vfov = c.vfov_deg != null ? Number(c.vfov_deg) : derivePinholeVfov(hfov, w, h);
    sceneOrigin = {
      sceneId: info.active_scene_id || "scene",
      lat: Number(Number(c.lat).toFixed(5)), lon: Number(Number(c.lon).toFixed(5)),
      alt: Math.round(Number(c.altitude_msl_m)), altMode: "msl",
      az: Number((((Number(c.azimuth_deg) % 360) + 360) % 360).toFixed(1)),
      el: Number(Number(c.elevation_deg).toFixed(1)),
      hfov: Number(hfov.toFixed(1)), vfov: Number(vfov.toFixed(1)), proj,
      maxDist: Math.round(Number(r.max_distance_m || defaultRangeM)),
      haze: num(r.haze_density) != null ? Number(Number(r.haze_density).toFixed(2)) : "",
      outWidth: w, outHeight: h,
    };
    set({ ...sceneOrigin, suggestedName: "" }, { source: "scene" });
  }

  function isDivergedFromScene() {
    if (!sceneOrigin) return false;
    if (Math.abs(state.lat - sceneOrigin.lat) > 0.0005 || Math.abs(state.lon - sceneOrigin.lon) > 0.0005) return true;
    if (state.altMode !== "msl" || Math.abs(state.alt - sceneOrigin.alt) > 8) return true;
    const dAz = Math.abs((((state.az - sceneOrigin.az + 540) % 360) - 180));
    return dAz > 0.8 || Math.abs(state.el - sceneOrigin.el) > 0.8 || Math.abs(state.hfov - sceneOrigin.hfov) > 1.5 || state.proj !== sceneOrigin.proj;
  }

  function isFarFromSceneOrigin(threshMeters = 3000) {
    if (!sceneOrigin) return true;
    const dLat = (state.lat - sceneOrigin.lat) * 111132.95;
    const dLon = (state.lon - sceneOrigin.lon) * 111412.84 * Math.cos((sceneOrigin.lat * Math.PI) / 180.0);
    return Math.hypot(dLat, dLon) > threshMeters;
  }

  function set(patch, opts = {}) {
    if (!patch || typeof patch !== "object") return;
    const prev = { ...state };
    const lat = num(patch.lat), lon = num(patch.lon), alt = num(patch.alt);
    const az = num(patch.az), el = num(patch.el), hfov = num(patch.hfov), vfov = num(patch.vfov);
    const ow = num(patch.outWidth), oh = num(patch.outHeight), md = num(patch.maxDist);
    if (lat != null) state.lat = Number(lat.toFixed(5));
    if (lon != null) state.lon = Number(lon.toFixed(5));
    if (alt != null) state.alt = Math.round(alt);
    if (patch.altMode === "msl" || patch.altMode === "agl") state.altMode = patch.altMode;
    if (az != null) state.az = Number((((az % 360) + 360) % 360).toFixed(1));
    if (el != null) state.el = Number(clamp(el, -89.9, 89.9).toFixed(1));
    if (patch.proj === "pinhole" || patch.proj === "equirectangular") state.proj = patch.proj;
    if (ow != null && ow >= 64) state.outWidth = Math.min(16384, Math.round(ow));
    if (oh != null && oh >= 64) state.outHeight = Math.min(8192, Math.round(oh));
    if (hfov != null) state.hfov = Number(clamp(hfov, 5, state.proj === "equirectangular" ? 360 : 170).toFixed(1));
    if (vfov != null) state.vfov = Number(clamp(vfov, 5, state.proj === "equirectangular" ? 180 : 170).toFixed(1));
    else if (state.proj === "pinhole" && (hfov != null || ow != null || oh != null || patch.proj === "pinhole")) {
      state.vfov = derivePinholeVfov(state.hfov, state.outWidth, state.outHeight);
    }
    if (md != null) state.maxDist = Math.round(clamp(md, 1000, 250000));
    if (patch.haze !== undefined) {
      const hz = num(patch.haze);
      state.haze = hz == null ? "" : Number(clamp(hz, 0, 10).toFixed(2));
    }
    if (patch.showSafeFrame != null) state.showSafeFrame = Boolean(patch.showSafeFrame);
    if (patch.suggestedName !== undefined) state.suggestedName = String(patch.suggestedName || "");

    syncCameraPanelFromStore(opts.source === "gpu");
    updateSafeFrameButton();
    updateDivergeBanner();
    if (gpuViewerInstance && opts.source !== "gpu" && (prev.showSafeFrame !== state.showSafeFrame || prev.outWidth !== state.outWidth || prev.outHeight !== state.outHeight || prev.vfov !== state.vfov)) {
      gpuViewerInstance.setSafeFrame({ enabled: state.showSafeFrame, width: state.outWidth, height: state.outHeight, eqVfovDeg: state.vfov });
    }
    window.dispatchEvent(new CustomEvent("camera-store-changed", { detail: { state: get(), source: opts.source || "user" } }));
  }

  async function restoreFromScene(applyToGpu = true) {
    if (!sceneOrigin) return;
    set({ ...sceneOrigin, suggestedName: "" }, { source: "restore" });
    if (applyToGpu && isGpuMode && gpuViewerInstance) await gpuViewerInstance.setCameraView(get());
  }

  return { get, set, getSceneOrigin, setDefaultRange, setSceneOriginFromInfo, isDivergedFromScene, isFarFromSceneOrigin, restoreFromScene, PRESETS: CAMERA_PRESETS, derivePinholeVfov, getDefaultRange: () => defaultRangeM };
})();
window.cameraStore = cameraStore;


function setInputValIfAllowed(id, val, skipFocused) {
  const el = document.getElementById(id);
  if (!el || (skipFocused && document.activeElement === el)) return;
  const s = String(val);
  if (el.value !== s) el.value = s;
}

let lastGpuAglM = null;

function syncCameraPanelFromStore(skipIfEditing = false) {
  const grid = document.getElementById("camControlGrid");
  if (skipIfEditing && grid && grid.contains(document.activeElement)) return;
  const st = cameraStore.get();
  setInputValIfAllowed("camLat", st.lat.toFixed(5), skipIfEditing);
  setInputValIfAllowed("camLon", st.lon.toFixed(5), skipIfEditing);
  setInputValIfAllowed("camAlt", Math.round(st.alt), skipIfEditing);
  setInputValIfAllowed("camAltMode", st.altMode, skipIfEditing);
  setInputValIfAllowed("camAz", st.az.toFixed(1), skipIfEditing);
  setInputValIfAllowed("camEl", st.el.toFixed(1), skipIfEditing);
  setInputValIfAllowed("camHfov", st.hfov, skipIfEditing);
  setInputValIfAllowed("camProj", st.proj, skipIfEditing);
  setInputValIfAllowed("camMaxDistKm", Math.round(st.maxDist / 1000), skipIfEditing);
  setInputValIfAllowed("camHaze", st.haze === "" ? "" : st.haze, skipIfEditing);
  const vHint = document.getElementById("camVfovHint");
  if (vHint) vHint.textContent = `V ${st.vfov}°`;
  const mapLink = document.getElementById("camMapsLink");
  if (mapLink) {
    mapLink.href = buildGoogleMaps3DUrl(st, isGpuMode ? lastGpuAglM : null);
    mapLink.title = `在 Google Maps 3D 開啟目前視角 (${st.lat.toFixed(5)}, ${st.lon.toFixed(5)}, 方位 ${st.az.toFixed(1)}°)`;
  }
}

function readCameraPanelIntoStore() {
  const lat = parseFloat(document.getElementById("camLat")?.value);
  const lon = parseFloat(document.getElementById("camLon")?.value);
  const alt = parseFloat(document.getElementById("camAlt")?.value);
  const altMode = document.getElementById("camAltMode")?.value || "msl";
  const az = parseFloat(document.getElementById("camAz")?.value);
  const el = parseFloat(document.getElementById("camEl")?.value);
  const hfov = parseFloat(document.getElementById("camHfov")?.value);
  const proj = document.getElementById("camProj")?.value || "pinhole";
  const maxDistKm = parseFloat(document.getElementById("camMaxDistKm")?.value);
  const hazeRaw = document.getElementById("camHaze")?.value;
  const patch = { altMode, proj };
  if (isFinite(lat)) patch.lat = lat;
  if (isFinite(lon)) patch.lon = lon;
  if (isFinite(alt)) patch.alt = alt;
  if (isFinite(az)) patch.az = az;
  if (isFinite(el)) patch.el = el;
  if (isFinite(hfov)) patch.hfov = hfov;
  if (isFinite(maxDistKm)) patch.maxDist = maxDistKm * 1000;
  patch.haze = (hazeRaw !== "" && hazeRaw != null && isFinite(parseFloat(hazeRaw))) ? parseFloat(hazeRaw) : "";
  cameraStore.set(patch, { source: "panel" });
  return cameraStore.get();
}

function updateSafeFrameButton() {
  const btn = document.getElementById("btnGpuSafeFrame");
  if (!btn) return;
  const st = cameraStore.get();
  btn.classList.toggle("active", st.showSafeFrame);
  btn.textContent = `構圖框 ${computeAspectRatioLabel(st.outWidth, st.outHeight)}`;
}

function updateDivergeBanner() {
  const banner = document.getElementById("camDivergeBanner");
  if (banner) banner.classList.toggle("show", !isGpuMode && cameraStore.isDivergedFromScene());
}

function flashCameraCard() {
  const card = document.getElementById("cameraCard");
  if (!card) return;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  card.classList.add("cam-flash");
  setTimeout(() => card.classList.remove("cam-flash"), 900);
}
window.focusCameraPanel = function () {
  flashCameraCard();
  document.getElementById("camAz")?.focus();
};

// --- WebGL 2.0 Real-time GPU Viewer Controller ---
let gpuViewerInstance = null;
let gpuLoadedSceneId = null;
let isGpuMode = false;
const btnModeCpu = document.getElementById("btnModeCpu");
const btnModeGpu = document.getElementById("btnModeGpu");
const btnCamApply = document.getElementById("btnCamApply");
const gpuCanvas = document.getElementById("gpuCanvas");
const gpuOverlayCanvas = document.getElementById("gpuOverlayCanvas");
const gpuHud = document.getElementById("gpuHud");
const cpuCanvas = document.getElementById("canvas");

function syncModeButtonsUI() {
  document.body.classList.toggle("mode-gpu", isGpuMode);
  if (btnModeCpu) btnModeCpu.classList.toggle("active", !isGpuMode);
  if (btnModeGpu) btnModeGpu.classList.toggle("active", isGpuMode);
  if (btnCamApply) btnCamApply.textContent = isGpuMode ? "套用至 GPU 畫面" : "🚀 進入 GPU 預覽";
  const aglHint = document.getElementById("camAglHint");
  if (aglHint && !isGpuMode) aglHint.textContent = "";
  updateDivergeBanner();
}

function openGpuOverlayUI() {
  isGpuMode = true;
  syncModeButtonsUI();
  gpuCanvas.style.display = "block";
  if (gpuOverlayCanvas) gpuOverlayCanvas.style.display = "block";
  gpuHud.style.display = "flex";
  cpuCanvas.style.display = "none";
  if (!gpuViewerInstance) {
    try {
      gpuViewerInstance = new window.GPUViewer(gpuCanvas, gpuHud, gpuOverlayCanvas);
    } catch (err) {
      alert(`無法啟動 GPU 模式: ${err.message}`);
      isGpuMode = false;
      syncModeButtonsUI();
      gpuCanvas.style.display = "none";
      if (gpuOverlayCanvas) gpuOverlayCanvas.style.display = "none";
      gpuHud.style.display = "none";
      cpuCanvas.style.display = "block";
      return false;
    }
  }
  const st = cameraStore.get();
  gpuViewerInstance.setSafeFrame({ enabled: st.showSafeFrame, width: st.outWidth, height: st.outHeight, eqVfovDeg: st.vfov });
  syncGpuPointFilters();
  return true;
}

async function setViewMode(mode, forceCameraParams = null) {
  if (mode === "gpu") {
    if (!isGpuMode && !openGpuOverlayUI()) return;
    const targetCam = forceCameraParams || cameraStore.get();
    try {
      const sameSceneLoaded = Boolean(gpuViewerInstance.meta && (!currentInfo?.has_scene || gpuLoadedSceneId === currentInfo.active_scene_id));
      if (sameSceneLoaded) {
        gpuViewerInstance.resume();
        const curGpu = gpuViewerInstance.getCurrentViewParams();
        const needSync = Boolean(forceCameraParams) || !curGpu ||
          Math.abs(curGpu.lat - targetCam.lat) > 0.0005 || Math.abs(curGpu.lon - targetCam.lon) > 0.0005 ||
          Math.abs(curGpu.alt - targetCam.alt) > 8 || Math.abs((((curGpu.az - targetCam.az + 540) % 360) - 180)) > 0.8 ||
          Math.abs(curGpu.el - targetCam.el) > 0.8 || Math.abs(curGpu.hfov - targetCam.hfov) > 1.5 ||
          curGpu.proj !== targetCam.proj || targetCam.altMode === "agl";
        if (needSync) await gpuViewerInstance.setCameraView(targetCam);
      } else if (currentInfo && currentInfo.has_scene && !cameraStore.isFarFromSceneOrigin(3000)) {
        await gpuViewerInstance.loadScene();
        gpuLoadedSceneId = currentInfo.active_scene_id;
        if (forceCameraParams || cameraStore.isDivergedFromScene()) await gpuViewerInstance.setCameraView(targetCam);
      } else {
        await gpuViewerInstance.setCameraView(targetCam);
        gpuLoadedSceneId = currentInfo?.active_scene_id || null;
      }
    } catch (err) {
      alert(`載入 GPU 地形資料失敗: ${err.message}`);
    }
    return;
  }
  if (isGpuMode) {
    if (gpuViewerInstance) {
      const p = gpuViewerInstance.getCurrentViewParams();
      if (p) cameraStore.set(p, { source: "gpu-exit" });
      gpuViewerInstance.stop();
    }
    isGpuMode = false;
    syncModeButtonsUI();
    gpuCanvas.style.display = "none";
    if (gpuOverlayCanvas) gpuOverlayCanvas.style.display = "none";
    gpuHud.style.display = "none";
    cpuCanvas.style.display = "block";
    renderCpuMetaBox();
    resizeCanvas();
    draw();
  }
}

if (btnModeCpu) btnModeCpu.onclick = () => setViewMode("cpu");
if (btnModeGpu) btnModeGpu.onclick = () => setViewMode("gpu");
const btnGpuSafeFrame = document.getElementById("btnGpuSafeFrame");
if (btnGpuSafeFrame) btnGpuSafeFrame.onclick = () => cameraStore.set({ showSafeFrame: !cameraStore.get().showSafeFrame }, { source: "toolbar" });
const btnGpuResetOrigin = document.getElementById("btnGpuResetOrigin");
if (btnGpuResetOrigin) btnGpuResetOrigin.onclick = () => cameraStore.restoreFromScene(true);
const btnRestoreSceneCam = document.getElementById("btnRestoreSceneCam");
if (btnRestoreSceneCam) btnRestoreSceneCam.onclick = () => cameraStore.restoreFromScene(true);

if (btnCamApply) {
  btnCamApply.onclick = async () => { await setViewMode("gpu", readCameraPanelIntoStore()); };
}
const btnCamRender = document.getElementById("btnCamRender");
if (btnCamRender) {
  btnCamRender.onclick = () => {
    readCameraPanelIntoStore();
    if (typeof window.openRenderModal === "function") window.openRenderModal();
  };
}
window.syncCameraFromPanel = readCameraPanelIntoStore;

const camControlGrid = document.getElementById("camControlGrid");
if (camControlGrid) {
  camControlGrid.addEventListener("keydown", async (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const params = readCameraPanelIntoStore();
      if (isGpuMode) await setViewMode("gpu", params);
    }
  });
  camControlGrid.addEventListener("change", async (e) => {
    const params = readCameraPanelIntoStore();
    if (isGpuMode && (e.target.id === "camProj" || e.target.id === "camHaze")) {
      await setViewMode("gpu", params);
    }
  });
}
const camPresetSelect = document.getElementById("camPresetSelect");
if (camPresetSelect) {
  camPresetSelect.onchange = async (e) => {
    const p = CAMERA_PRESETS[e.target.value];
    e.target.value = "";
    if (!p) return;
    cameraStore.set({ ...p, suggestedName: p.name }, { source: "preset" });
    if (isGpuMode) await setViewMode("gpu", cameraStore.get());
  };
}

const camGmapsUrl = document.getElementById("camGmapsUrl");
const btnImportGmaps = document.getElementById("btnImportGmaps");
const camGmapsMsg = document.getElementById("camGmapsMsg");

function setGmapsMsg(text, isErr = false) {
  if (!camGmapsMsg) return;
  camGmapsMsg.textContent = text || "";
  camGmapsMsg.classList.toggle("show", Boolean(text));
  camGmapsMsg.classList.toggle("err", Boolean(isErr));
}

async function importGoogleMapsUrl(rawText) {
  const input = String(rawText != null ? rawText : (camGmapsUrl?.value || "")).trim();
  if (!input) {
    setGmapsMsg("請貼上 Google Maps / Earth 網址或經緯度座標", true);
    return;
  }
  const stNow = cameraStore.get();
  const aspect = Math.max(0.1, (stNow.outWidth || 1920) / Math.max(1, stNow.outHeight || 1080));
  let targetText = input;

  // Resolve short share links (maps.app.goo.gl / goo.gl/maps) via server-side allowlisted redirect follower
  const shortMatch = input.match(/https?:\/\/(?:maps\.app\.goo\.gl|goo\.gl)\/\S+/i);
  if (shortMatch) {
    setGmapsMsg("展開短網址中...", false);
    if (btnImportGmaps) btnImportGmaps.disabled = true;
    try {
      const resp = await fetch(`/api/resolve_url?url=${encodeURIComponent(shortMatch[0])}`);
      const data = await resp.json();
      if (!resp.ok || !data.resolved_url) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      targetText = data.resolved_url;
    } catch (err) {
      setGmapsMsg(`短網址展開失敗：${err.message}`, true);
      if (btnImportGmaps) btnImportGmaps.disabled = false;
      return;
    } finally {
      if (btnImportGmaps) btnImportGmaps.disabled = false;
    }
  }

  const parsed = parseGoogleMapsCameraUrl(targetText, aspect);
  if (!parsed) {
    setGmapsMsg("無法辨識網址中的視角或座標，請確認為 Google Maps / Earth 連結", true);
    return;
  }
  cameraStore.set({ ...parsed.patch, suggestedName: "" }, { source: "gmaps-import" });
  setGmapsMsg(`✓ 已匯入 ${parsed.summary}`, false);
  flashCameraCard();
  await setViewMode("gpu", cameraStore.get());
}

if (btnImportGmaps) {
  btnImportGmaps.onclick = () => importGoogleMapsUrl();
}
if (camGmapsUrl) {
  camGmapsUrl.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      importGoogleMapsUrl();
    }
  });
  camGmapsUrl.addEventListener("paste", (e) => {
    const pasted = (e.clipboardData || window.clipboardData)?.getData("text") || "";
    if (/https?:\/\/(?:maps\.app\.goo\.gl|goo\.gl|(?:www\.|maps\.)?google\.[^/\s]+\/maps|earth\.google\.com)/i.test(pasted)) {
      setTimeout(() => importGoogleMapsUrl(pasted), 0);
    }
  });
}
const btnFlyToSelected = document.getElementById("btnFlyToSelected");
if (btnFlyToSelected) {
  btnFlyToSelected.onclick = async () => {
    if (!currentSel) { alert("請先在畫面上移動滑鼠或輕點選取一個地面位置或三角點"); return; }
    const baseName = currentSel.point ? currentSel.point.name.replace(/[^\w\u4e00-\u9fff-]/g, "").slice(0, 16) : "point_view";
    cameraStore.set({
      lat: currentSel.lat, lon: currentSel.lon, alt: 15, altMode: "agl",
      az: Math.round((currentSel.az + 180) % 360), el: -2,
      suggestedName: `${baseName || "view"}_${Math.round(currentSel.elev)}m`,
    }, { source: "selected-point" });
    flashCameraCard();
    if (isGpuMode) await setViewMode("gpu", cameraStore.get());
  };
}

function renderCpuMetaBox() {
  const box = document.getElementById("metaBox");
  if (!box) return;
  if (!currentInfo || !currentInfo.has_scene || !currentInfo.width || !currentInfo.height) {
    box.innerHTML = '<div style="color:#94a3b8;">目前尚無繪製成果，請點擊上方「📸 高畫質繪製」或切換至「🚀 3D 飛行 (GPU)」。</div>';
    return;
  }
  const r = currentInfo.metadata?.render || {};
  const modeLabel = r.color_mode === "orthophoto" ? "內政部正射影像 (空照貼圖)" : r.color_mode === "earth" ? "經典大地色" : "海拔漸層配色";
  const rows = [
    ["場景名稱", currentInfo.active_scene_id || "-"],
    ["影像解析度", `${imgW} × ${imgH}`],
    ["著色模式", modeLabel],
    ["可見三角點", `${allVisiblePoints.length} 處`],
    ["DEM 來源", (r.sources_used || []).join(", ") || "-"],
  ];
  box.innerHTML = rows.map(([k, v]) => `<div class="meta-row"><span>${k}</span><span>${v}</span></div>`).join("");
}

window.updateGpuMetaBox = function (st) {
  if (!isGpuMode || !st) return;
  lastGpuAglM = Number.isFinite(st.agl) ? st.agl : null;
  cameraStore.set({
    lat: st.lat, lon: st.lon, alt: st.alt, altMode: "msl",
    az: st.az, el: st.el, hfov: st.hfov, vfov: st.vfov,
    proj: st.proj || "pinhole", maxDist: st.maxDist,
    haze: st.haze != null && Number.isFinite(st.haze) ? st.haze : "",
  }, { source: "gpu" });

  const aglHint = document.getElementById("camAglHint");
  if (aglHint) {
    aglHint.textContent = Number.isFinite(st.agl) ? `離地 ${st.agl >= 0 ? "+" : ""}${Math.round(st.agl)} m` : "";
  }

  const box = document.getElementById("metaBox");
  if (!box) return;
  const r = currentInfo?.metadata?.render || {};
  const statusBadge = st.isIdle
    ? '<span style="color:#94a3b8;">💤 待命 (省電)</span>'
    : `<span style="color:#22c55e;">🚀 即時 (${st.fps} FPS)</span>`;
  const rows = [
    ["檢視狀態", statusBadge],
    ["場景基底", st.scene_id || currentInfo?.active_scene_id || "獨立飛行"],
    ["渲染解析度", `${st.renderW} × ${st.renderH} (${st.qualityLabel})`],
    ["地形範圍", `±${st.radiusKm} km (距中心 ${st.offsetKm.toFixed(1)} km)`],
    ["可見三角點", `${st.visiblePeaks} / ${st.totalPeaks} 處`],
    ["DEM 來源", (r.sources_used || []).join(", ") || "內政部 20M / AWS"],
  ];
  box.innerHTML = rows.map(([k, v]) => `<div class="meta-row"><span>${k}</span><span>${v}</span></div>`).join("");
};
window.getGpuViewParams = function () {
  if (gpuViewerInstance) return gpuViewerInstance.getCurrentViewParams();
  return cameraStore.get();
};
window.applyCameraParamsToGpu = async function (p) {
  if (p) cameraStore.set(p, { source: "external" });
  await setViewMode("gpu", cameraStore.get());
};

const btnTogglePanel = document.getElementById("btnTogglePanel");
const asideEl = document.querySelector("aside");
if (btnTogglePanel && asideEl) {
  btnTogglePanel.onclick = () => {
    const hidden = asideEl.classList.toggle("collapsed");
    btnTogglePanel.classList.toggle("active", !hidden);
    btnTogglePanel.textContent = hidden ? "資訊欄 ▲" : "資訊欄 ▼";
    setTimeout(resizeCanvas, 20);
  };
}
document.querySelectorAll(".g-filter").forEach((cb) => {
  cb.onchange = () => {
    const g = Number(cb.value);
    if (cb.checked) enabledGrades.add(g); else enabledGrades.delete(g);
    applyPointFilters();
  };
});
document.getElementById("chkLost").onchange = (e) => {
  includeLost = e.target.checked;
  applyPointFilters();
};
window.addEventListener("resize", resizeCanvas);

let currentInfo = null;

async function reloadActiveScene() {
  loadingTag.textContent = "載入場景與三角點資料中...";
  loadingTag.style.display = "block";
  pins = [];
  currentSel = null;
  pendingRemote = null;
  pendingWater = null;
  buf = null;
  boundaryXY = new Int32Array(0);
  renderPins();
  updateSelectionPanel(null);

  const info = await fetch("/api/info").then((r) => r.json());
  currentInfo = info;
  if (info.default_range_m != null) cameraStore.setDefaultRange(info.default_range_m);
  cameraStore.setSceneOriginFromInfo(info);
  window.dispatchEvent(new CustomEvent("dem-scene-loaded", { detail: info }));

  if (!info.has_scene || !info.width || !info.height) {
    imgW = 0; imgH = 0; allVisiblePoints = []; applyPointFilters();
    renderCpuMetaBox();
    loadingTag.style.display = "none";
    resizeCanvas();
    return;
  }

  const ver = encodeURIComponent(`${info.active_scene_id || "s"}_${info.version || 1}`);
  const ptsResp = await fetch(`/api/points?v=${ver}`).then((r) => r.json());
  imgW = info.width; imgH = info.height;
  queryMode = info.query_mode || "binary";
  waterNamesEnabled = Boolean(info.water_names_enabled);
  allVisiblePoints = ptsResp.points || [];
  const counts = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0 };
  allVisiblePoints.forEach((p) => { const g = p.grade >= 1 && p.grade <= 6 ? p.grade : 6; counts[g] += 1; });
  for (let g = 1; g <= 6; g++) {
    const el = document.getElementById(`cntG${g}`);
    if (el) el.textContent = `(${counts[g]})`;
  }
  applyPointFilters();
  if (!isGpuMode) {
    renderCpuMetaBox();
  }

  const nextImg = new Image();
  nextImg.onload = () => {
    img = nextImg;
    resizeCanvas();
    resetView();
    if (queryMode !== "binary") loadingTag.style.display = "none";
  };
  nextImg.onerror = () => {
    loadingTag.textContent = "影像載入失敗，請重試";
  };
  const isSmallScreen = window.innerWidth <= 820;
  const maxWParam = (isSmallScreen && imgW > 4096) ? "&max_width=4096" : "";
  nextImg.src = `/api/image.png?v=${ver}${maxWParam}`;

  if (queryMode === "binary") {
    const ab = await (await fetch(`/api/data.bin?v=${ver}`)).arrayBuffer();
    buf = parseBinary(ab);
    boundaryXY = buildTerrainBoundary(buf);
    loadingTag.style.display = "none";
    draw();
  }

  if (isGpuMode && gpuViewerInstance) {
    gpuLoadedSceneId = null;
    gpuViewerInstance.loadScene().then(() => {
      gpuLoadedSceneId = info.active_scene_id;
    }).catch((err) => console.error(err));
  } else {
    gpuLoadedSceneId = null;
  }
}

syncModeButtonsUI();
syncCameraPanelFromStore(false);
updateSafeFrameButton();

window.demViewer = {
  reloadActiveScene,
  getCurrentInfo: () => currentInfo,
  getCurrentSelection: () => currentSel,
  setViewMode,
  isGpuMode: () => isGpuMode,
};
reloadActiveScene();
