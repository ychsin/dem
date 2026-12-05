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

  let scenesCache = [];
  let pollTimer = null;
  let lastJobState = "idle";
  let isReadonly = false;
  let lastAutoName = "";

  const rfName = document.getElementById("rfName");
  const rfWidth = document.getElementById("rfWidth");
  const rfHeight = document.getElementById("rfHeight");
  const rfVfov = document.getElementById("rfVfov");
  const renderCamSummary = document.getElementById("renderCamSummary");

  async function apiJson(url, opts) {
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  function applyReadonlyUI(ro) {
    isReadonly = Boolean(ro);
    btnNewRender.style.display = isReadonly ? "none" : "";
    const btnCamRender = document.getElementById("btnCamRender");
    if (btnCamRender) btnCamRender.style.display = isReadonly ? "none" : "";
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

  function buildSuggestedName(st) {
    if (st.suggestedName) return st.suggestedName;
    const info = window.demViewer?.getCurrentInfo();
    const rawBase = (info?.active_scene_id || "view").replace(/_gpu.*$/, "").replace(/_az\d+.*$/, "");
    return `${rawBase}_az${Math.round(st.az)}_el${Math.round(st.el)}`;
  }

  function renderCameraSummaryInModal() {
    if (!renderCamSummary || !window.cameraStore) return;
    const st = window.cameraStore.get();
    const altLabel = `${Math.round(st.alt)} m ${st.altMode.toUpperCase()}`;
    const hazeLabel = st.haze === "" ? "預設" : (Number(st.haze) <= 0.001 ? "關閉" : st.haze);
    const projLabel = st.proj === "equirectangular" ? "全景" : "透視";
    renderCamSummary.innerHTML = `
      <div><strong>📍 ${st.lat.toFixed(5)}, ${st.lon.toFixed(5)}</strong> · ${altLabel}</div>
      <div style="color:#94a3b8;">🧭 方位 ${st.az.toFixed(1)}° · 仰角 ${st.el.toFixed(1)}° · 視野 ${st.hfov}°×${st.vfov}° (${projLabel}) · 視距 ${Math.round(st.maxDist / 1000)} km · 霧 ${hazeLabel}</div>
    `;
  }

  function openRenderModal() {
    if (typeof window.syncCameraFromPanel === "function") {
      window.syncCameraFromPanel();
    }
    if (window.cameraStore) {
      const st = window.cameraStore.get();
      if (rfWidth) rfWidth.value = st.outWidth;
      if (rfHeight) rfHeight.value = st.outHeight;
      if (rfVfov) rfVfov.value = st.vfov;
      const autoName = buildSuggestedName(st);
      if (rfName && (!rfName.value.trim() || rfName.value === lastAutoName)) {
        rfName.value = autoName;
        lastAutoName = autoName;
      }
      renderCameraSummaryInModal();
    }
    renderModal.classList.add("open");
    pollRenderStatus();
  }
  window.openRenderModal = openRenderModal;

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

  btnNewRender.onclick = () => openRenderModal();
  renderBanner.onclick = () => openRenderModal();
  document.getElementById("btnCloseRender").onclick = () => renderModal.classList.remove("open");

  const btnEditCam = document.getElementById("btnEditCameraFromModal");
  if (btnEditCam) {
    btnEditCam.onclick = () => {
      renderModal.classList.remove("open");
      if (typeof window.focusCameraPanel === "function") window.focusCameraPanel();
    };
  }

  document.querySelectorAll(".out-preset").forEach((btn) => {
    btn.onclick = () => {
      const w = Number(btn.dataset.w);
      const h = Number(btn.dataset.h);
      const proj = btn.dataset.proj || "pinhole";
      const patch = { outWidth: w, outHeight: h, proj };
      if (btn.dataset.hfov) patch.hfov = Number(btn.dataset.hfov);
      if (btn.dataset.vfov) patch.vfov = Number(btn.dataset.vfov);
      if (window.cameraStore) {
        window.cameraStore.set(patch, { source: "modal-preset" });
        const st = window.cameraStore.get();
        if (rfWidth) rfWidth.value = st.outWidth;
        if (rfHeight) rfHeight.value = st.outHeight;
        if (rfVfov) rfVfov.value = st.vfov;
        renderCameraSummaryInModal();
        if (window.demViewer?.isGpuMode?.() && typeof window.applyCameraParamsToGpu === "function") {
          window.applyCameraParamsToGpu(st);
        }
      }
    };
  });

  const syncOutputDims = () => {
    if (!window.cameraStore) return;
    const w = Number(rfWidth?.value);
    const h = Number(rfHeight?.value);
    if (w >= 64 && h >= 64) {
      window.cameraStore.set({ outWidth: w, outHeight: h }, { source: "modal-dims" });
      if (rfVfov) rfVfov.value = window.cameraStore.get().vfov;
      renderCameraSummaryInModal();
    }
  };
  if (rfWidth) rfWidth.onchange = syncOutputDims;
  if (rfHeight) rfHeight.onchange = syncOutputDims;
  if (rfVfov) {
    rfVfov.onchange = () => {
      const v = Number(rfVfov.value);
      if (window.cameraStore && isFinite(v) && v >= 5) {
        window.cameraStore.set({ vfov: v }, { source: "modal-vfov" });
        renderCameraSummaryInModal();
      }
    };
  }

  window.addEventListener("camera-store-changed", () => {
    if (renderModal.classList.contains("open")) renderCameraSummaryInModal();
  });

  renderForm.onsubmit = async (e) => {
    e.preventDefault();
    const st = window.cameraStore ? window.cameraStore.get() : null;
    if (!st) return;
    const payload = {
      name: rfName.value.trim(),
      color_mode: document.getElementById("rfColorMode").value,
      imagery_quality: document.getElementById("rfOrthoQuality").value,
      projection: st.proj,
      lat: Number(st.lat),
      lon: Number(st.lon),
      alt: Number(st.alt),
      alt_mode: st.altMode,
      azimuth: Number(st.az),
      elevation: Number(st.el),
      hfov: Number(st.hfov),
      vfov: Number(rfVfov.value),
      width: Number(rfWidth.value),
      height: Number(rfHeight.value),
      max_dist: Number(st.maxDist),
      haze_density: st.haze === "" ? "" : String(st.haze),
      water_enabled: document.getElementById("rfWater").checked,
    };
    try {
      const job = await apiJson("/api/render", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      lastJobState = job.state;
      updateJobUI(job);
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
    refreshScenes();
  });

  pollRenderStatus().then(() => { if (lastJobState === "running") ensurePolling(); });
})();
