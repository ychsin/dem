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
  el.innerHTML = "";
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
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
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

// --- WebGL 2.0 Real-time GPU Viewer Controller ---
let gpuViewerInstance = null;
let isGpuMode = false;
const btnToggleGpu = document.getElementById("btnToggleGpu");
const gpuCanvas = document.getElementById("gpuCanvas");
const gpuOverlayCanvas = document.getElementById("gpuOverlayCanvas");
const gpuHud = document.getElementById("gpuHud");
const cpuCanvas = document.getElementById("canvas");

function openGpuOverlayUI() {
  isGpuMode = true;
  if (btnToggleGpu) {
    btnToggleGpu.textContent = "✕ 退出 GPU 模式";
    btnToggleGpu.style.background = "#dc2626";
    btnToggleGpu.style.borderColor = "#ef4444";
  }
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
      if (btnToggleGpu) {
        btnToggleGpu.textContent = "🚀 GPU 3D 即時模式";
        btnToggleGpu.style.background = "#0284c7";
        btnToggleGpu.style.borderColor = "#38bdf8";
      }
      gpuCanvas.style.display = "none";
      if (gpuOverlayCanvas) gpuOverlayCanvas.style.display = "none";
      gpuHud.style.display = "none";
      cpuCanvas.style.display = "block";
      return false;
    }
  }
  syncGpuPointFilters();
  return true;
}

if (btnToggleGpu && gpuCanvas && gpuHud) {
  btnToggleGpu.onclick = async () => {
    if (!isGpuMode) {
      if (!openGpuOverlayUI()) return;
      try {
        if (currentInfo && currentInfo.has_scene) {
          await gpuViewerInstance.loadScene();
        } else if (typeof window.getRenderFormParams === "function") {
          const fp = window.getRenderFormParams();
          if (fp) {
            await gpuViewerInstance.setCameraView(fp);
          } else {
            await gpuViewerInstance.loadScene();
          }
        } else {
          await gpuViewerInstance.loadScene();
        }
      } catch (err) {
        alert(`載入 GPU 地形資料失敗: ${err.message}`);
      }
    } else {
      isGpuMode = false;
      btnToggleGpu.textContent = "🚀 GPU 3D 即時模式";
      btnToggleGpu.style.background = "#0284c7";
      btnToggleGpu.style.borderColor = "#38bdf8";
      if (gpuViewerInstance) {
        gpuViewerInstance.stop();
        const azDeg = (((gpuViewerInstance.azimuth * 180.0 / Math.PI) % 360) + 360) % 360;
        const elDeg = gpuViewerInstance.elevation * 180.0 / Math.PI;
        const hfovDeg = gpuViewerInstance.hfov * 180.0 / Math.PI;
        const rfAz = document.getElementById("rfAz");
        const rfEl = document.getElementById("rfEl");
        const rfHfov = document.getElementById("rfHfov");
        if (rfAz) rfAz.value = azDeg.toFixed(1);
        if (rfEl) rfEl.value = elDeg.toFixed(1);
        if (rfHfov) rfHfov.value = Math.round(hfovDeg);
      }
      gpuCanvas.style.display = "none";
      if (gpuOverlayCanvas) gpuOverlayCanvas.style.display = "none";
      gpuHud.style.display = "none";
      cpuCanvas.style.display = "block";
      renderCpuMetaBox();
      draw();
    }
  };
}

function renderCpuMetaBox() {
  const box = document.getElementById("metaBox");
  if (!box) return;
  if (!currentInfo || !currentInfo.has_scene || !currentInfo.width || !currentInfo.height) {
    box.innerHTML = '<div style="color:#94a3b8;">目前尚無繪製成果，請點擊上方「＋ 新增繪製」。</div>';
    return;
  }
  const c = currentInfo.metadata?.camera || {}, r = currentInfo.metadata?.render || {};
  const modeLabel = r.color_mode === "orthophoto" ? "內政部正射影像 (空照貼圖)" : r.color_mode === "earth" ? "經典大地色" : "海拔漸層配色";
  const rows = [
    ["場景名稱", currentInfo.active_scene_id || "-"],
    ["解析度", `${imgW} × ${imgH}`], ["投影模式", c.projection],
    ["著色模式", modeLabel],
    ["觀察點", `${Number(c.lat).toFixed(5)}, ${Number(c.lon).toFixed(5)}`],
    ["海拔 (MSL)", `${Number(c.altitude_msl_m).toFixed(1)} m`],
    ["方位 / 仰角", `${c.azimuth_deg}° / ${c.elevation_deg}°`],
    ["視野 (H×V)", `${c.hfov_deg}° × ${c.vfov_deg}°`],
    ["可見三角點", `${allVisiblePoints.length} 處`],
    ["DEM 來源", (r.sources_used || []).join(", ") || "-"],
  ];
  box.innerHTML = rows.map(([k, v]) => `<div class="meta-row"><span>${k}</span><span>${v}</span></div>`).join("");
}

window.updateGpuMetaBox = function(st) {
  if (!isGpuMode || !st) return;
  const box = document.getElementById("metaBox");
  if (!box) return;
  const r = currentInfo?.metadata?.render || {};
  const statusBadge = st.isIdle
    ? '<span style="color:#94a3b8;">💤 GPU 3D 待命 (省電)</span>'
    : `<span style="color:#22c55e;">🚀 GPU 3D 即時 (${st.fps} FPS)</span>`;
  const altStr = Number.isFinite(st.agl)
    ? `${st.alt} m (離地 ${st.agl >= 0 ? "+" : ""}${Math.round(st.agl)} m)`
    : `${st.alt} m`;
  const hazeStr = st.haze != null && Number.isFinite(st.haze)
    ? (st.haze <= 0.001 ? "關閉 (0.00)" : `${Number(st.haze).toFixed(2)}`)
    : "預設";
  const rows = [
    ["檢視模式", statusBadge],
    ["場景名稱", st.scene_id || currentInfo?.active_scene_id || "-"],
    ["渲染解析度", `${st.renderW} × ${st.renderH} (${st.qualityLabel})`],
    ["投影模式", st.proj || "pinhole"],
    ["觀察點", `${st.lat.toFixed(5)}, ${st.lon.toFixed(5)}`],
    ["海拔 (MSL)", altStr],
    ["方位 / 仰角", `${st.az.toFixed(1)}° / ${st.el.toFixed(1)}°`],
    ["視野 (H×V)", `${st.hfov}° × ${st.vfov}°`],
    ["大氣霧濃度", hazeStr],
    ["地形範圍", `±${st.radiusKm} km (距中心 ${st.offsetKm.toFixed(1)} km)`],
    ["可見三角點", `${st.visiblePeaks} / ${st.totalPeaks} 處`],
    ["DEM 來源", (r.sources_used || []).join(", ") || "-"],
  ];
  box.innerHTML = rows.map(([k, v]) => `<div class="meta-row"><span>${k}</span><span>${v}</span></div>`).join("");
};
window.getGpuViewParams = function() {
  if (gpuViewerInstance) {
    return gpuViewerInstance.getCurrentViewParams();
  }
  return null;
};

window.applyCameraParamsToGpu = async function(p) {
  if (!isGpuMode) {
    if (!openGpuOverlayUI()) return;
  }
  if (gpuViewerInstance) {
    await gpuViewerInstance.setCameraView(p);
  }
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
  window.dispatchEvent(new CustomEvent("dem-scene-loaded", { detail: info }));

  if (!info.has_scene || !info.width || !info.height) {
    imgW = 0; imgH = 0; allVisiblePoints = []; applyPointFilters();
    document.getElementById("metaBox").innerHTML = '<div style="color:#94a3b8;">目前尚無繪製成果，請點擊上方「＋ 新增繪製」。</div>';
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
    gpuViewerInstance.loadScene().catch((err) => console.error(err));
  }
}

window.demViewer = {
  reloadActiveScene,
  getCurrentInfo: () => currentInfo,
  getCurrentSelection: () => currentSel,
};
reloadActiveScene();
