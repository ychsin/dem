# DEM Terrain Ray Tracer（DEM 地形光追跡地景繪製程式）

讀取台灣內政部 20M DTM 及全球公開 DEM 高程資料，以 **C++17 + OpenMP 階層式光追跡引擎** 計算每一個像素命中的精確地球座標（經度、緯度、海拔、斜距）或天空，並依據地形坡度斜率繪製陰影地景與互動檢視。

## 主要功能

1. **多來源 DEM 與獨立下載更新工具**
   - `tools/download_tw_dem.py`：自動從政府資料開放平臺（資料集 `35430`）下載台灣內政部 20M DTM，轉換為分塊壓縮 GeoTIFF（EPSG:3826）並記錄 `manifest.json`，未來有更新直接重跑即可。亦支援 `--local-zip` 匯入從 `https://supply2.colife.org.tw/` 申請下載的圖資。
   - `config/dem_sources.yaml`：支援多來源優先權融合，預設整合本地台灣 20M DTM（優先權 100）與全球免費 AWS Mapzen Terrarium XYZ 高程圖磚（優先權 10，自動磁碟快取），並可自由擴充本地 GeoTIFF、遠端 COG 或自訂 XYZ 圖磚。另可於同一設定檔透過 `default_range_m`（預設 `75000.0`，即 75 km）與 `gpu_terrain` 調整 CPU 預設最大視距及 WebGL GPU 3D 地形範圍半徑。
2. **雙投影相機模型**
   - `--projection pinhole`：針孔透視投影（真實相機鏡頭成像）。
   - `--projection equirectangular`：球面等距角投影（適合超廣角與 360° 全景）。
   - 支援地球曲率與大氣折射修正（`--refraction-k`，預設 `0.13`）。
3. **精確光追跡與梯度陰影**
   - C++ OpenMP Max-Height Mipmap 金字塔階層遍歷＋網格雙三角形精確求交。
   - 依據 DEM 平滑法線計算坡度斜率陰影（Lambertian Hillshade），搭配海拔分層設色、遠距大氣霧效與天空漸層。
4. **資料檔儲存與互動式 Viewer**
   - 同時輸出 `.png` 渲染圖與 `.demview.npz`（包含每像素 `hit`、`lat`、`lon`、`elev`、`distance`、`az_deg`、`el_deg` 與相機中繼資料）。
   - 內建本機 Web Viewer（`dem-viewer`），滑鼠移動即時顯示經緯度/海拔/距離，支援滾輪縮放、拖曳平移、點擊釘選地點與開啟 Google Maps。

## 快速使用

### 1. 下載 / 更新台灣內政部 20M DEM（選配；若未下載會自動使用全球網路 DEM）

```bash
# 檢視可下載的區域清單
.venv/bin/python tools/download_tw_dem.py --list

# 下載並轉換「不分幅_全台及澎湖DEM」（日後更新直接重跑相同指令）
.venv/bin/python tools/download_tw_dem.py

# 或僅下載特定縣市（例如臺北市）
.venv/bin/python tools/download_tw_dem.py --region 臺北市

# 若已有手動從 supply2.colife.org.tw 下載的 ZIP 檔
.venv/bin/python tools/download_tw_dem.py --local-zip /path/to/dem.zip
```

### 2. 渲染地景影像與像素座標資料檔（示範指令）

海拔著色、光源、天空漸層與大氣霧色可在 `config/shading.yaml` 自由調整（支援多個 `[海拔高度, "#RGB" 或 "#RRGGBB"]` 漸層控制點），渲染時會自動讀取，也可用 `--shading-config` 指定不同配色檔。

#### 示範 A：玉山北峰望玉山主峰（1920×1080 正射影像空照貼圖 ＋ 坡度立體陰影）

支援藉由 `--imagery-quality extreme` 或 `--ortho-res 1.0` 套用內政部 NLSC 航照極限解析度圖磚（三層式 LOD，近景 4.5km 內自動套用 Zoom 18，解析度達 **0.55m ~ 1.0m**，稜線小徑與巨石岩理極度細緻）：

```bash
.venv/bin/dem-render \
  --lat 23.4875 --lon 120.9594 --alt 3860 --alt-mode msl \
  --azimuth 185 --elevation 0 \
  --hfov 65 --vfov 38 \
  --width 1920 --height 1080 \
  --projection pinhole \
  --color-mode orthophoto \
  --imagery-quality extreme \
  --ortho-fg-dist 4500 \
  --max-dist 60000 \
  --shading-config config/shading.yaml \
  -o output/yushan_ortho_extreme_1080p
```

#### 示範 B：台北 101 望西北（淡水河／基隆河／關渡／觀音山／台灣海峽，正射影像）

```bash
.venv/bin/dem-render \
  --lat 25.033964 --lon 121.564468 --alt 400 --alt-mode msl \
  --azimuth 315 --elevation -4 \
  --hfov 70 --vfov 40 \
  --width 1920 --height 1080 \
  --projection pinhole \
  --color-mode orthophoto \
  --max-dist 60000 \
  --shading-config config/shading.yaml \
  -o output/taipei101_nw_ortho
```

#### 示範 C：玉山北峰 160° 廣角全景（等距角投影）

```bash
.venv/bin/dem-render \
  --lat 23.4875 --lon 120.9594 --alt 3860 --alt-mode msl \
  --azimuth 185 --elevation -2 \
  --hfov 160 --vfov 50 \
  --width 1600 --height 500 \
  --projection equirectangular \
  --max-dist 60000 \
  --shading-config config/shading.yaml \
  -o output/yushan_pano
```

#### 示範 D：台北 101（91F 高度）360° 視野 16K 全景（方位角 200° 置中）

```bash
.venv/bin/dem-render \
  --lat 25.033964 --lon 121.564468 --alt 400 --alt-mode msl \
  --azimuth 200 --elevation -2 \
  --hfov 360 --vfov 45 \
  --width 16384 --height 2048 \
  --projection equirectangular \
  --max-dist 80000 --near-dist 24000 --near-res 20 --far-res 60 \
  --shading-config config/shading.yaml \
  -o output/taipei101_360
```

### 3. 下載 / 更新全台三角點基石與水體（河川／湖泊／海域）圖資

```bash
# 推薦：下載「全國三角點 TWTRIPT.gpx」（約 13,500 筆，含一～三等、圖根點、補點、森林三角點、水準點與尚存/遺失狀態）
.venv/bin/python tools/download_twtript.py

# （備選）僅下載內政部地政司一、二、三等三角點（約 2,500 筆，自動 TWD67 -> WGS84 轉換）
.venv/bin/python tools/download_tw_triangulation.py

# 下載日本國土地理院（GSI）全日本一～三等三角點（約 38,000 筆，含 10m DEM 標高，自動由 data/triangulation/ 載入）
.venv/bin/python tools/download_jp_triangulation.py
# 若也想納入四等三角點（約 108,000 筆）可加 --grades 1,2,3,4

# 下載經濟部水利署全台河川面／湖泊水庫圖資並建立 20m 水體遮罩（與 20M DTM 海域結合，渲染時自動套用水色）
.venv/bin/python tools/download_tw_water.py
```

### 4. 開啟互動式 Viewer（含繪製成果管理清單、網頁新增繪製與選配帳密保護）

Viewer 預設監聽 `0.0.0.0:8765` 以接受電腦與手機遠端瀏覽，支援**無參數直接啟動**（自動掃描 `output/` 目錄內所有成果）、熱切換／刪除成果，並可直接在網頁上新增地景繪製（含「帶入目前參數」與「以目前選取山頭為觀察點」）。

```bash
# 直接管理並檢視 output/ 內所有已繪製成果（自動載入最新一張）
.venv/bin/dem-viewer --port 8765

# 指定優先載入特定成果（同時可於上方選單切換同資料夾其他成果）
.venv/bin/dem-viewer output/taipei101_360.demview.npz --port 8765

# 選配安全模式：
# 1) 全站帳號密碼保護（瀏覽與操作均需登入）
.venv/bin/dem-viewer --auth admin:yourpass --port 8765

# 2) 公開瀏覽、但「新增繪製／刪除」需管理員帳密
.venv/bin/dem-viewer --write-auth admin:yourpass --port 8765

# 3) 純唯讀分享模式（隱藏並停用新增繪製與刪除）
.venv/bin/dem-viewer --readonly --port 8765
```

### 5. 🚀 WebGL 2.0 GPU 即時渲染模式（60 FPS 自由旋轉與漫遊飛行）

Viewer 內建 **「🚀 GPU 3D 即時模式」**，點選上方工具列按鈕即可一鍵啟動：
- **免建模高度場光線步進（Heightfield Raymarching）**：在使用者瀏覽器 WebGL 2.0 Fragment Shader 中即時執行具備地球曲率＋大氣折光修正、遠景最高 `4096×4096` 高解析 DEM（支援至 `±200 km` 超遠視距，如雪山望玉山 105 km）、自適應 Lipschitz 步長（遠距山頭精準繪製不穿透）、8 次二分交點細化與 1-pixel 稜線輪廓抗鋸齒（AA）的光線步進渲染。
- **無縫背景自動擴展地形**：自由飛行接近當前地形半徑邊緣時，背景靜默以目前位置重建遠／近景 DEM 並以 WGS84 精確座標交接，全程不中斷操作與畫面。
- **原生 XYZ 多層級虛擬貼圖（Virtual Texturing，`z=11..17`）**：
  - 採固定顯存 `TEXTURE_2D_ARRAY` 圖磚池（預設 `1024` 層，約 `345 MiB` VRAM）搭配 `R16UI` 多層級頁表與年齡＋距離 LRU 淘汰，零 JS 解碼殘留。
  - 透過 CPU 稀疏遮蔽探測光線僅抓取「視野內未被前山擋住」的圖磚（最遠覆蓋 `260 km`），支援即時切換航照來源（`Esri` / `Auto` / `NLSC` / `GSI`），相關參數（`vt_max_layers`、`vt_max_zoom`、`vt_zoom_bias`、`vt_max_concurrent`、`vt_default_source`）皆可於 `config/dem_sources.yaml` 調整。
- **統一相機狀態、WYSIWYG 安全框與 Google Maps 視角雙向互通**：
  - **Google Maps / Google Earth 網址自動匯入**：支援直接貼上 Google Maps 3D 衛星（`@lat,lon,a,y,h,t`）、街景（`3a`）、Google Earth Web 3D（`a,d,y,h,t`）、2D 地圖連結、手機分享短網址（`maps.app.goo.gl`）或純經緯度，自動換算座標／AGL 高度／方位角／仰角／HFOV 並飛至該視角；右上角 `🗺️` 按鈕亦可一鍵以目前 3D 視角開啟 Google Maps 3D。
  - **滑鼠拖曳 / 手機觸控**：0 毫秒無延遲自由環視 360° 方位角與仰角。
  - **滾輪 / 雙指縮放**：即時平滑縮放視野範圍（HFov 10° ~ 115°）。
  - **鍵盤 WASD / 方向鍵**：自由飛行移動（W/S 前進後退、A/D 左右平移、Q/E 上升下降、Shift 4倍加速）。
  - **精準三角點 LOS 遮蔽與視角同步**：採用與 GPU 步進一致的自適應視線遮蔽演算法與邊界裁切，且隨時可將當前 GPU 構圖無縫同步至 CPU 高解析渲染。

### 6. Agent Skill / 技術架構參考

若需讓其他 AI Coding Agent 快速掌握本專案的 WebGL 2.0 高度場光線步進與虛擬貼圖架構、顯存配置及程式碼對應位置，可直接參考或匯入：
- [`skills/gpu-terrain-raymarching-vt/SKILL.md`](skills/gpu-terrain-raymarching-vt/SKILL.md)
