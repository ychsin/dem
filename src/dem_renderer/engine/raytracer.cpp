#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr float NODATA_SENTINEL = -1e30f;

struct GridInput {
    int32_t nx;
    int32_t ny;
    double x0;
    double y0;
    double dx;
    double dy;
    const float* z_curved;
    const float* z_raw;
};

struct PyrLevel {
    int32_t w;
    int32_t h;
    std::vector<float> hmax;
};

struct GridPyramid {
    GridInput g;
    std::vector<PyrLevel> levels;
    int32_t top_level;

    explicit GridPyramid(const GridInput& in) : g(in), top_level(0) {
        int32_t cw = g.nx - 1;
        int32_t ch = g.ny - 1;
        PyrLevel l0;
        l0.w = cw;
        l0.h = ch;
        l0.hmax.resize(static_cast<size_t>(cw) * static_cast<size_t>(ch));

        for (int32_t iy = 0; iy < ch; ++iy) {
            const float* r0 = g.z_curved + static_cast<size_t>(iy) * g.nx;
            const float* r1 = g.z_curved + static_cast<size_t>(iy + 1) * g.nx;
            float* dst = l0.hmax.data() + static_cast<size_t>(iy) * cw;
            for (int32_t ix = 0; ix < cw; ++ix) {
                float a = r0[ix], b = r0[ix + 1], c = r1[ix], d = r1[ix + 1];
                if (std::isfinite(a) && std::isfinite(b) && std::isfinite(c) && std::isfinite(d)) {
                    dst[ix] = std::max(std::max(a, b), std::max(c, d));
                } else {
                    dst[ix] = NODATA_SENTINEL;
                }
            }
        }
        levels.push_back(std::move(l0));

        while (levels.back().w > 2 || levels.back().h > 2) {
            const PyrLevel& prev = levels.back();
            PyrLevel cur;
            cur.w = (prev.w + 1) / 2;
            cur.h = (prev.h + 1) / 2;
            cur.hmax.resize(static_cast<size_t>(cur.w) * static_cast<size_t>(cur.h));
            for (int32_t y = 0; y < cur.h; ++y) {
                int32_t py0 = 2 * y;
                int32_t py1 = std::min(py0 + 1, prev.h - 1);
                for (int32_t x = 0; x < cur.w; ++x) {
                    int32_t px0 = 2 * x;
                    int32_t px1 = std::min(px0 + 1, prev.w - 1);
                    float m = prev.hmax[static_cast<size_t>(py0) * prev.w + px0];
                    m = std::max(m, prev.hmax[static_cast<size_t>(py0) * prev.w + px1]);
                    m = std::max(m, prev.hmax[static_cast<size_t>(py1) * prev.w + px0]);
                    m = std::max(m, prev.hmax[static_cast<size_t>(py1) * prev.w + px1]);
                    cur.hmax[static_cast<size_t>(y) * cur.w + x] = m;
                }
            }
            levels.push_back(std::move(cur));
            if (static_cast<int32_t>(levels.size()) >= 9) break;
        }
        top_level = static_cast<int32_t>(levels.size()) - 1;
    }
};

struct HitInfo {
    bool hit = false;
    double t = 0.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    int32_t grid_idx = -1;
};

inline bool intersect_triangle(
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double t_min, double t_max,
    double& out_t
) {
    double e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    double e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    double px = dy * e2z - dz * e2y;
    double py = dz * e2x - dx * e2z;
    double pz = dx * e2y - dy * e2x;
    double det = e1x * px + e1y * py + e1z * pz;
    if (std::fabs(det) < 1e-12) return false;
    double inv_det = 1.0 / det;
    double tx = ox - ax, ty = oy - ay, tz = oz - az;
    double u = (tx * px + ty * py + tz * pz) * inv_det;
    if (u < -1e-6 || u > 1.0 + 1e-6) return false;
    double qx = ty * e1z - tz * e1y;
    double qy = tz * e1x - tx * e1z;
    double qz = tx * e1y - ty * e1x;
    double v = (dx * qx + dy * qy + dz * qz) * inv_det;
    if (v < -1e-6 || (u + v) > 1.0 + 1e-6) return false;
    double t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
    if (t >= t_min && t <= t_max) {
        out_t = t;
        return true;
    }
    return false;
}

inline bool intersect_cell(
    const GridInput& g, int32_t ix, int32_t iy,
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double t_min, double t_max,
    double& out_t
) {
    size_t r0 = static_cast<size_t>(iy) * g.nx;
    size_t r1 = static_cast<size_t>(iy + 1) * g.nx;
    float z00 = g.z_curved[r0 + ix];
    float z10 = g.z_curved[r0 + ix + 1];
    float z01 = g.z_curved[r1 + ix];
    float z11 = g.z_curved[r1 + ix + 1];
    if (!std::isfinite(z00) || !std::isfinite(z10) || !std::isfinite(z01) || !std::isfinite(z11)) {
        return false;
    }
    double x0 = g.x0 + ix * g.dx, x1 = x0 + g.dx;
    double y0 = g.y0 + iy * g.dy, y1 = y0 + g.dy;

    bool found = false;
    double best_t = t_max + 1.0;
    double th = 0.0;
    if (intersect_triangle(ox, oy, oz, dx, dy, dz, x0, y0, z00, x1, y0, z10, x1, y1, z11, t_min, best_t, th)) {
        found = true;
        best_t = th;
    }
    if (intersect_triangle(ox, oy, oz, dx, dy, dz, x0, y0, z00, x1, y1, z11, x0, y1, z01, t_min, best_t, th)) {
        found = true;
        best_t = th;
    }
    if (found) out_t = best_t;
    return found;
}

inline bool clip_ray_xy(
    double ox, double oy, double dx, double dy,
    double xmin, double ymin, double xmax, double ymax,
    double t_start, double t_end,
    double& out_t0, double& out_t1
) {
    double t0 = t_start, t1 = t_end;
    if (std::fabs(dx) < 1e-14) {
        if (ox < xmin || ox > xmax) return false;
    } else {
        double a = (xmin - ox) / dx, b = (xmax - ox) / dx;
        if (a > b) std::swap(a, b);
        t0 = std::max(t0, a);
        t1 = std::min(t1, b);
        if (t0 > t1) return false;
    }
    if (std::fabs(dy) < 1e-14) {
        if (oy < ymin || oy > ymax) return false;
    } else {
        double a = (ymin - oy) / dy, b = (ymax - oy) / dy;
        if (a > b) std::swap(a, b);
        t0 = std::max(t0, a);
        t1 = std::min(t1, b);
        if (t0 > t1) return false;
    }
    out_t0 = t0;
    out_t1 = t1;
    return t0 < t1;
}

inline void node_grad(const GridInput& g, int32_t ix, int32_t iy, double& gx, double& gy) {
    int32_t x0 = std::max(0, ix - 1), x1 = std::min(g.nx - 1, ix + 1);
    int32_t y0 = std::max(0, iy - 1), y1 = std::min(g.ny - 1, iy + 1);
    float zx0 = g.z_raw[static_cast<size_t>(iy) * g.nx + x0];
    float zx1 = g.z_raw[static_cast<size_t>(iy) * g.nx + x1];
    float zy0 = g.z_raw[static_cast<size_t>(y0) * g.nx + ix];
    float zy1 = g.z_raw[static_cast<size_t>(y1) * g.nx + ix];
    gx = (std::isfinite(zx0) && std::isfinite(zx1) && x1 > x0)
        ? (static_cast<double>(zx1) - static_cast<double>(zx0)) / ((x1 - x0) * g.dx) : 0.0;
    gy = (std::isfinite(zy0) && std::isfinite(zy1) && y1 > y0)
        ? (static_cast<double>(zy1) - static_cast<double>(zy0)) / ((y1 - y0) * g.dy) : 0.0;
}

inline void compute_smooth_normal(
    const GridInput& g, double x, double y, float& out_nx, float& out_ny, float& out_nz
) {
    double fx = std::clamp((x - g.x0) / g.dx, 0.0, static_cast<double>(g.nx - 1) - 1e-6);
    double fy = std::clamp((y - g.y0) / g.dy, 0.0, static_cast<double>(g.ny - 1) - 1e-6);
    int32_t ix = static_cast<int32_t>(fx);
    int32_t iy = static_cast<int32_t>(fy);
    double tx = fx - ix, ty = fy - iy;

    double gx00, gy00, gx10, gy10, gx01, gy01, gx11, gy11;
    node_grad(g, ix, iy, gx00, gy00);
    node_grad(g, ix + 1, iy, gx10, gy10);
    node_grad(g, ix, iy + 1, gx01, gy01);
    node_grad(g, ix + 1, iy + 1, gx11, gy11);

    double gx = (1 - tx) * (1 - ty) * gx00 + tx * (1 - ty) * gx10 + (1 - tx) * ty * gx01 + tx * ty * gx11;
    double gy = (1 - tx) * (1 - ty) * gy00 + tx * (1 - ty) * gy10 + (1 - tx) * ty * gy01 + tx * ty * gy11;

    double inv = 1.0 / std::sqrt(gx * gx + gy * gy + 1.0);
    out_nx = static_cast<float>(-gx * inv);
    out_ny = static_cast<float>(-gy * inv);
    out_nz = static_cast<float>(inv);
}

bool trace_grid(
    const GridPyramid& pyr,
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double t_start, double t_end,
    HitInfo& out_hit,
    double& out_t_exit
) {
    const GridInput& g = pyr.g;
    double xmax = g.x0 + (g.nx - 1) * g.dx;
    double ymax = g.y0 + (g.ny - 1) * g.dy;
    double t0 = 0.0, t1 = 0.0;
    if (!clip_ray_xy(ox, oy, dx, dy, g.x0, g.y0, xmax, ymax, t_start, t_end, t0, t1)) {
        out_t_exit = t_start;
        return false;
    }
    out_t_exit = t1;

    if (std::fabs(dx) < 1e-12 && std::fabs(dy) < 1e-12) {
        int32_t ix = std::clamp(static_cast<int32_t>(std::floor((ox - g.x0) / g.dx)), 0, g.nx - 2);
        int32_t iy = std::clamp(static_cast<int32_t>(std::floor((oy - g.y0) / g.dy)), 0, g.ny - 2);
        double th = 0.0;
        if (intersect_cell(g, ix, iy, ox, oy, oz, dx, dy, dz, t0, t1, th)) {
            out_hit = {true, th, ox + th * dx, oy + th * dy, oz + th * dz, -1};
            return true;
        }
        return false;
    }

    constexpr double INF = 1e30;
    double t = t0;
    int32_t level = pyr.top_level;
    int32_t max_steps = 4 * (g.nx + g.ny) + 1024;

    for (int32_t step = 0; step < max_steps && t < t1 - 1e-9; ++step) {
        const PyrLevel& lv = pyr.levels[level];
        double scale = static_cast<double>(1 << level);
        double sx = g.dx * scale, sy = g.dy * scale;
        double t_probe = std::min(t1, t + 1e-9 * (1.0 + t));
        int32_t cx = static_cast<int32_t>(std::floor((ox + t_probe * dx - g.x0) / sx));
        int32_t cy = static_cast<int32_t>(std::floor((oy + t_probe * dy - g.y0) / sy));
        if (cx < 0 || cy < 0 || cx >= lv.w || cy >= lv.h) break;

        double tx = INF, ty = INF;
        if (dx > 1e-14) tx = (g.x0 + (cx + 1) * sx - ox) / dx;
        else if (dx < -1e-14) tx = (g.x0 + cx * sx - ox) / dx;
        if (dy > 1e-14) ty = (g.y0 + (cy + 1) * sy - oy) / dy;
        else if (dy < -1e-14) ty = (g.y0 + cy * sy - oy) / dy;

        bool exit_x = (tx <= ty);
        double t_next = std::min(std::min(tx, ty), t1);
        if (t_next < t) t_next = t;

        float hmax = lv.hmax[static_cast<size_t>(cy) * lv.w + cx];
        double z_min = std::min(oz + t * dz, oz + t_next * dz);

        if (hmax <= NODATA_SENTINEL * 0.5f || z_min > static_cast<double>(hmax) + 1e-3) {
            t = std::max(t_next, t + 1e-8 * (1.0 + t));
            if (level < pyr.top_level) {
                bool on_parent = exit_x ? (dx > 0 ? ((cx & 1) == 1) : ((cx & 1) == 0))
                                        : (dy > 0 ? ((cy & 1) == 1) : ((cy & 1) == 0));
                if (on_parent) ++level;
            }
        } else if (level > 0) {
            --level;
        } else {
            double th = 0.0;
            if (intersect_cell(g, cx, cy, ox, oy, oz, dx, dy, dz,
                               std::max(t_start, t - 1e-3), std::min(t_end, t_next + 1e-3), th)) {
                out_hit = {true, th, ox + th * dx, oy + th * dy, oz + th * dz, -1};
                return true;
            }
            t = std::max(t_next, t + 1e-8 * (1.0 + t));
            if (level < pyr.top_level) {
                bool on_parent = exit_x ? (dx > 0 ? ((cx & 1) == 1) : ((cx & 1) == 0))
                                        : (dy > 0 ? ((cy & 1) == 1) : ((cy & 1) == 0));
                if (on_parent) ++level;
            }
        }
    }
    return false;
}

// Standalone single-ray tracer across nested grids (reusable for future shadow rays)
bool trace_single_ray(
    const std::vector<GridPyramid>& pyramids,
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double t_min, double t_max,
    HitInfo& out_hit
) {
    double t_cursor = t_min;
    for (int32_t i = 0; i < static_cast<int32_t>(pyramids.size()); ++i) {
        if (t_cursor >= t_max) break;
        double t_exit = t_cursor;
        if (trace_grid(pyramids[i], ox, oy, oz, dx, dy, dz, t_cursor, t_max, out_hit, t_exit)) {
            out_hit.grid_idx = i;
            return true;
        }
        if (t_exit > t_cursor) {
            t_cursor = std::max(t_min, t_exit - pyramids[i].g.dx);
        }
    }
    return false;
}

} // namespace

extern "C" void trace_rays_batch(
    const GridInput* grids,
    int32_t n_grids,
    double ox, double oy, double oz,
    const double* ray_dirs,
    int32_t width,
    int32_t height,
    double t_min,
    double t_max,
    uint8_t* out_hit,
    float* out_e,
    float* out_n,
    float* out_zc,
    float* out_dist,
    float* out_normal
) {
    std::vector<GridPyramid> pyramids;
    pyramids.reserve(n_grids);
    for (int32_t i = 0; i < n_grids; ++i) {
        pyramids.emplace_back(grids[i]);
    }

    #pragma omp parallel for schedule(dynamic, 16)
    for (int32_t py = 0; py < height; ++py) {
        for (int32_t px = 0; px < width; ++px) {
            size_t idx = static_cast<size_t>(py) * width + px;
            const double* d = ray_dirs + idx * 3;
            HitInfo hi;
            if (trace_single_ray(pyramids, ox, oy, oz, d[0], d[1], d[2], t_min, t_max, hi)) {
                out_hit[idx] = 1;
                out_e[idx] = static_cast<float>(hi.x);
                out_n[idx] = static_cast<float>(hi.y);
                out_zc[idx] = static_cast<float>(hi.z);
                out_dist[idx] = static_cast<float>(hi.t);
                float nx = 0.0f, ny = 0.0f, nz = 1.0f;
                compute_smooth_normal(pyramids[hi.grid_idx].g, hi.x, hi.y, nx, ny, nz);
                out_normal[idx * 3 + 0] = nx;
                out_normal[idx * 3 + 1] = ny;
                out_normal[idx * 3 + 2] = nz;
            } else {
                out_hit[idx] = 0;
            }
        }
    }
}
