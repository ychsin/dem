// Scene Manager & Web Render Controller (works alongside app.js via window.demViewer)

(function () {
  const sceneSelect = document.getElementById("sceneSelect");
  const btnScenes = document.getElementById("btnScenes");
  const btnNewRender = document.getElementById("btnNewRender");
  const scenesModal = document.getElementById("scenesModal");
  const renderModal = document.getElementById("renderModal");
  const renderBanner = document.getElementById("renderBanner");
  const renderForm = document.getElementById("renderForm");
  const btnStartRender = document.getElementById("btnStartRender");
  const btnCancelRender = document.getElementById("btnCancelRender");
  const renderStatusText = document.getElementById("renderStatusText");
  const renderLogBox = document.getElementById("renderLogBox");

  const PRESETS = {
    yushan: { name: "yushan_view", proj: "pinhole", lat: 23.4875, lon: 120.9594, alt: 3860, altMode: "msl", az: 185, el: 0, hfov: 65, vfov: 38, w: 1920, h: 1080, maxDist: 80000 },
    taipei101: { name: "taipei101_pano", proj: "equirectangular", lat: 25.03396, lon: 121.56447, alt: 400, altMode: "msl", az: 200, el: -2, hfov: 360, vfov: 45, w: 3600, h: 450, maxDist: 80000 },
    hehuan: { name: "hehuan_pano", proj: "equirectangular", lat: 24.1425, lon: 121.2715, alt: 3425, altMode: "msl", az: 180, el: -2, hfov: 180, vfov: 45, w: 2400, h: 600, maxDist: 90000 },
    sunmoon: { name: "sunmoon_lake", proj: "pinhole", lat: 23.8685, lon: 120.9278, alt: 920, altMode: "msl", az: 220, el: -6, hfov: 70, vfov: 40, w: 1920, h: 1080, maxDist: 70000 },
  };

  let scenesCache = [];
  let pollTimer = null;
  let lastJobState = "idle";
  let isReadonly = false;
  let defaultRangeM = 75000;

  async function apiJson(url, opts) {
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  function applyReadonlyUI(ro) {
    isReadonly = Boolean(ro);
    btnNewRender.style.display = isReadonly ? "none" : "";
  }

  async function refreshScenes() {
    const data = await apiJson("/api/scenes");
    scenesCache = data.scenes || [];
    sceneSelect.innerHTML = "";
    if (scenesCache.length === 0) {
      const opt = document.createElement("option");
      opt.value = ""; opt.textContent = "(尚無繪製成果)";
      sceneSelect.appendChild(opt);
    } else {
      scenesCache.forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.id} (${s.width || "?"}×${s.height || "?"})`;
        if (s.active) opt.selected = true;
        sceneSelect.appendChild(opt);
      });
    }
    renderScenesModalList();
  }

  function renderScenesModalList() {
    const box = document.getElementById("scenesListBox");
    document.getElementById("scenesSummary").textContent = `共 ${scenesCache.length} 筆成果`;
    box.innerHTML = "";
    if (scenesCache.length === 0) {
      box.innerHTML = '<div style="color:#94a3b8;padding:12px;">尚無任何 .demview.npz 檔案，請點擊「＋ 新增繪製」。</div>';
      return;
    }
    scenesCache.forEach((s) => {
      const div = document.createElement("div");
      div.className = `scene-list-item${s.active ? " active" : ""}`;
      const coord = s.lat != null ? `${Number(s.lat).toFixed(4)}, ${Number(s.lon).toFixed(4)}` : "-";
      div.innerHTML = `
        <div>
          <div><strong>${s.id}</strong> ${s.active ? '<span class="badge ground">使用中</span>' : ""}</div>
          <div style="color:#94a3b8;margin-top:2px;">
            ${s.width || "?"}×${s.height || "?"} · ${s.projection || "-"} · 方位 ${s.azimuth_deg ?? "-"}° · ${coord} · ${s.size_mb} MB · ${s.mtime}
          </div>
        </div>
        <div class="quick-row">
          <button class="btn-load"${s.active ? " disabled" : ""}>${s.active ? "已載入" : "載入"}</button>
          ${isReadonly ? "" : '<button class="danger btn-del">刪除</button>'}
        </div>`;
      div.querySelector(".btn-load").onclick = () => selectScene(s.id, true);
      const delBtn = div.querySelector(".btn-del");
      if (delBtn) delBtn.onclick = () => deleteScene(s.id);
      box.appendChild(div);
    });
  }

  async function selectScene(id, closeModal = false) {
    if (!id) return;
    const tag = document.getElementById("loadingTag");
    tag.textContent = `切換場景 ${id} 中...`;
    tag.style.display = "block";
    try {
      await apiJson("/api/scenes/select", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id }),
      });
      await window.demViewer.reloadActiveScene();
      await refreshScenes();
      if (closeModal) scenesModal.classList.remove("open");
    } catch (err) {
      alert(`切換失敗：${err.message}`);
      tag.style.display = "none";
    }
  }

  async function deleteScene(id) {
    if (!confirm(`確定要刪除「${id}」（包含 .png 與 .demview.npz）嗎？`)) return;
    try {
      await apiJson("/api/scenes/delete", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id }),
      });
      await window.demViewer.reloadActiveScene();
      await refreshScenes();
    } catch (err) {
      alert(`刪除失敗：${err.message}`);
    }
  }

  function fillForm(p) {
    if (p.name) document.getElementById("rfName").value = p.name;
    if (p.colorMode) document.getElementById("rfColorMode").value = p.colorMode;
    if (p.orthoQuality) document.getElementById("rfOrthoQuality").value = p.orthoQuality;
    if (p.proj) document.getElementById("rfProj").value = p.proj;
    if (p.lat != null) document.getElementById("rfLat").value = Number(p.lat).toFixed(5);
    if (p.lon != null) document.getElementById("rfLon").value = Number(p.lon).toFixed(5);
    if (p.alt != null) document.getElementById("rfAlt").value = Math.round(Number(p.alt));
    if (p.altMode) document.getElementById("rfAltMode").value = p.altMode;
    if (p.az != null) document.getElementById("rfAz").value = p.az;
    if (p.el != null) document.getElementById("rfEl").value = p.el;
    if (p.hfov != null) document.getElementById("rfHfov").value = p.hfov;
    if (p.vfov != null) document.getElementById("rfVfov").value = p.vfov;
    if (p.w != null) document.getElementById("rfWidth").value = p.w;
    if (p.h != null) document.getElementById("rfHeight").value = p.h;
    if (p.maxDist != null) document.getElementById("rfMaxDist").value = p.maxDist;
    if (p.haze != null) document.getElementById("rfHaze").value = p.haze;
    if (p.water != null) document.getElementById("rfWater").checked = Boolean(p.water);
  }

  function updateJobUI(st) {
    const running = st.state === "running";
    btnStartRender.disabled = running;
    btnCancelRender.style.display = running ? "" : "none";
    renderBanner.style.display = running ? "block" : "none";
    if (running) {
      renderBanner.textContent = `渲染中：${st.target_id} (${st.elapsed_s}s) — 點擊檢視`;
      renderStatusText.textContent = `執行中 (${st.elapsed_s}s)...`;
      renderStatusText.style.color = "#34d399";
    } else if (st.state === "succeeded") {
      renderStatusText.textContent = `完成！已自動載入 ${st.target_id} (${st.elapsed_s}s)`;
      renderStatusText.style.color = "#38bdf8";
    } else if (st.state === "failed" || st.state === "cancelled") {
      renderStatusText.textContent = st.error || st.state;
      renderStatusText.style.color = "#f87171";
    } else {
      renderStatusText.textContent = "";
    }
    if (st.logs && st.logs.length > 0) {
      renderLogBox.style.display = "block";
      renderLogBox.textContent = st.logs.join("\n");
      renderLogBox.scrollTop = renderLogBox.scrollHeight;
    }
  }

  async function pollRenderStatus() {
    try {
      const st = await apiJson("/api/render/status");
      updateJobUI(st);
      if (lastJobState === "running" && st.state === "succeeded") {
        await window.demViewer.reloadActiveScene();
        await refreshScenes();
      }
      lastJobState = st.state;
      if (st.state !== "running" && pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    } catch (_) {}
  }

  function ensurePolling() { if (!pollTimer) pollTimer = setInterval(pollRenderStatus, 1200); }

  sceneSelect.onchange = () => selectScene(sceneSelect.value, false);
  btnScenes.onclick = () => { refreshScenes(); scenesModal.classList.add("open"); };
  document.getElementById("btnCloseScenes").onclick = () => scenesModal.classList.remove("open");
  document.getElementById("btnRefreshScenes").onclick = refreshScenes;

  btnNewRender.onclick = () => { renderModal.classList.add("open"); pollRenderStatus(); };
  renderBanner.onclick = () => { renderModal.classList.add("open"); pollRenderStatus(); };
  document.getElementById("btnCloseRender").onclick = () => renderModal.classList.remove("open");

  document.getElementById("presetSelect").onchange = (e) => {
    const p = PRESETS[e.target.value];
    if (p) fillForm(p);
  };
  document.getElementById("btnFillCurrent").onclick = () => {
    const info = window.demViewer.getCurrentInfo();
    const c = info?.metadata?.camera, r = info?.metadata?.render || {};
    if (!c) return;
    fillForm({
      name: `${info.active_scene_id || "scene"}_new`,
      colorMode: r.color_mode || "orthophoto",
      proj: c.projection,
      lat: c.lat, lon: c.lon, alt: c.altitude_msl_m, altMode: "msl",
      az: c.azimuth_deg, el: c.elevation_deg, hfov: c.hfov_deg, vfov: c.vfov_deg,
      w: info.width, h: info.height, maxDist: r.max_distance_m || defaultRangeM,
      haze: r.haze_density ?? "",
    });
  };

  const applyGpuViewParams = (directRender = false) => {
    let p = typeof window.getGpuViewParams === "function" ? window.getGpuViewParams() : null;
    if (!p) {
      const info = window.demViewer?.getCurrentInfo();
      const c = info?.metadata?.camera;
      if (c) {
        p = {
          lat: c.lat, lon: c.lon, alt: c.altitude_msl_m, altMode: "msl",
          az: c.azimuth_deg, el: c.elevation_deg, hfov: c.hfov_deg, vfov: c.vfov_deg,
          proj: c.projection, scene_id: info.active_scene_id || "scene",
          maxDist: info?.metadata?.render?.max_distance_m || defaultRangeM,
        };
      }
    }
    if (!p) {
      alert("尚未取得 GPU 視角資料，請先開啟「🚀 GPU 3D 即時模式」旋轉或漫遊至喜好的視角。");
      return false;
    }

    const cleanAz = Number((((p.az % 360) + 360) % 360).toFixed(1));
    const cleanEl = Number(Math.max(-89.9, Math.min(89.9, p.el)).toFixed(1));
    const cleanHfov = Math.max(5, Math.min(170, Math.round(p.hfov)));
    const cleanVfov = Math.max(5, Math.min(170, Math.round(p.vfov || (cleanHfov * 9 / 16))));
    const cleanMaxDist = Math.round(Math.max(1000, Math.min(250000, p.maxDist || defaultRangeM)));

    const azStr = Math.round(cleanAz);
    const elStr = Math.round(cleanEl);
    const sceneBase = (p.scene_id || "gpu").replace(/_gpu.*$/, "").replace(/_new.*$/, "");
    const baseName = `${sceneBase}_gpu_az${azStr}_el${elStr}`;

    fillForm({
      name: baseName,
      colorMode: "orthophoto",
      orthoQuality: "ultra",
      proj: p.proj || "pinhole",
      lat: p.lat,
      lon: p.lon,
      alt: p.alt,
      altMode: "msl",
      az: cleanAz,
      el: cleanEl,
      hfov: cleanHfov,
      vfov: cleanVfov,
      w: 1920,
      h: 1080,
      maxDist: cleanMaxDist,
      haze: p.haze != null && !isNaN(p.haze) ? Number(Number(p.haze).toFixed(2)) : "",
      water: true,
    });

    if (directRender) {
      renderModal.classList.add("open");
      renderStatusText.textContent = "🚀 套用 GPU 視角參數中，準備啟動 CPU 渲染...";
      renderStatusText.style.color = "#38bdf8";
      setTimeout(() => {
        if (typeof renderForm.requestSubmit === "function") {
          renderForm.requestSubmit();
        } else {
          document.getElementById("btnStartRender").click();
        }
      }, 50);
    }
    return true;
  };

  const btnFillGpuAndRender = document.getElementById("btnFillGpuAndRender");
  if (btnFillGpuAndRender) {
    btnFillGpuAndRender.onclick = () => applyGpuViewParams(true);
  }
  const btnFillGpu = document.getElementById("btnFillGpu");
  if (btnFillGpu) {
    btnFillGpu.onclick = () => applyGpuViewParams(false);
  }
  function getRenderFormParams() {
    const lat = parseFloat(document.getElementById("rfLat").value);
    const lon = parseFloat(document.getElementById("rfLon").value);
    const alt = parseFloat(document.getElementById("rfAlt").value);
    const altMode = document.getElementById("rfAltMode")?.value || "msl";
    const az = parseFloat(document.getElementById("rfAz").value);
    const el = parseFloat(document.getElementById("rfEl").value);
    const hfov = parseFloat(document.getElementById("rfHfov").value);
    const proj = document.getElementById("rfProj").value === "equirectangular" ? 1 : 0;
    const maxDistRaw = document.getElementById("rfMaxDist")?.value;
    const maxDist = maxDistRaw !== "" && maxDistRaw != null ? parseFloat(maxDistRaw) : null;
    const hazeRaw = document.getElementById("rfHaze")?.value;
    const haze = hazeRaw !== "" && hazeRaw != null ? parseFloat(hazeRaw) : null;

    if (isNaN(lat) || isNaN(lon) || isNaN(alt) || isNaN(az) || isNaN(el)) {
      return null;
    }
    return {
      lat,
      lon,
      alt,
      altMode,
      az,
      el,
      hfov: isNaN(hfov) ? 65 : hfov,
      proj,
      maxDist: maxDist != null && !isNaN(maxDist) ? maxDist : null,
      haze: haze != null && !isNaN(haze) ? haze : null,
    };
  }
  window.getRenderFormParams = getRenderFormParams;

  const btnApplyFormToGpu = document.getElementById("btnApplyFormToGpu");
  if (btnApplyFormToGpu) {
    btnApplyFormToGpu.onclick = async () => {
      const params = getRenderFormParams();
      if (!params) {
        alert("請先在表單中輸入有效的經緯度、高度與視角數值");
        return;
      }

      renderModal.classList.remove("open");

      if (typeof window.applyCameraParamsToGpu === "function") {
        await window.applyCameraParamsToGpu(params);
      }
    };
  }
  window.renderGpuCurrentView = () => applyGpuViewParams(true);
  document.getElementById("btnFlyToSelected").onclick = () => {
    const sel = window.demViewer.getCurrentSelection();
    if (!sel) { alert("請先在畫面上移動滑鼠或輕點選取一個地面位置或三角點"); return; }
    const baseName = sel.point ? sel.point.name.replace(/[^\w\u4e00-\u9fff-]/g, "").slice(0, 16) : "point_view";
    fillForm({
      name: `${baseName || "view"}_${Math.round(sel.elev)}m`,
      lat: sel.lat, lon: sel.lon, alt: 15, altMode: "agl",
      az: Math.round((sel.az + 180) % 360), el: -2,
    });
  };

  renderForm.onsubmit = async (e) => {
    e.preventDefault();
    const payload = {
      name: document.getElementById("rfName").value.trim(),
      color_mode: document.getElementById("rfColorMode").value,
      imagery_quality: document.getElementById("rfOrthoQuality").value,
      projection: document.getElementById("rfProj").value,
      lat: Number(document.getElementById("rfLat").value),
      lon: Number(document.getElementById("rfLon").value),
      alt: Number(document.getElementById("rfAlt").value),
      alt_mode: document.getElementById("rfAltMode").value,
      azimuth: Number(document.getElementById("rfAz").value),
      elevation: Number(document.getElementById("rfEl").value),
      hfov: Number(document.getElementById("rfHfov").value),
      vfov: Number(document.getElementById("rfVfov").value),
      width: Number(document.getElementById("rfWidth").value),
      height: Number(document.getElementById("rfHeight").value),
      max_dist: Number(document.getElementById("rfMaxDist").value),
      haze_density: document.getElementById("rfHaze").value,
      water_enabled: document.getElementById("rfWater").checked,
    };
    try {
      const st = await apiJson("/api/render", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      lastJobState = st.state;
      updateJobUI(st);
      ensurePolling();
    } catch (err) {
      renderStatusText.textContent = err.message;
      renderStatusText.style.color = "#f87171";
    }
  };

  btnCancelRender.onclick = async () => {
    try {
      const st = await apiJson("/api/render/cancel", { method: "POST", body: "{}" });
      lastJobState = st.state;
      updateJobUI(st);
    } catch (err) { alert(`取消失敗：${err.message}`); }
  };

  window.addEventListener("dem-scene-loaded", (ev) => {
    applyReadonlyUI(ev.detail?.readonly);
    if (ev.detail?.default_range_m != null) {
      const cfgRange = Math.round(Number(ev.detail.default_range_m));
      if (Number.isFinite(cfgRange) && cfgRange >= 500) {
        const rfMaxDist = document.getElementById("rfMaxDist");
        if (rfMaxDist && Number(rfMaxDist.value) === defaultRangeM) {
          rfMaxDist.value = cfgRange;
        }
        defaultRangeM = cfgRange;
      }
    }
    refreshScenes();
  });

  pollRenderStatus().then(() => { if (lastJobState === "running") ensurePolling(); });
})();
