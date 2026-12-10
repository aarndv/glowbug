"""OpenCL C geometry helpers and host packing utilities for the GPU simulation kernels.

The host packs obstacle types as 1=rectangle, 2=circle, 3=polygon, and packs
up to MAX_FOOD_NODES (64) collectible food nodes as (x, y, radius, energy) +
respawn_steps. By default (GB_USE_FP64=0), all raycasting, physics, and brain
math execute in FP32 for full native throughput on consumer GPUs; callers may
opt into FP64 (GB_USE_FP64=1) on devices supporting cl_khr_fp64.
"""
from __future__ import annotations

from .maps import MAX_FOOD_NODES

OPENCL_GEOMETRY = r"""
#if defined(GB_USE_FP64) && GB_USE_FP64
typedef double real;
typedef double2 real2;
typedef double4 real4;
#define REAL_HUGE ((real)1e100)
#define REAL_EPS ((real)1e-10)
#define REAL_BOUND_EPS ((real)1e-9)
#else
typedef float real;
typedef float2 real2;
typedef float4 real4;
#define REAL_HUGE ((real)1e30f)
#define REAL_EPS ((real)1e-6f)
#define REAL_BOUND_EPS ((real)1e-6f)
#endif

inline real gb_max(real a, real b) { return a > b ? a : b; }
inline real gb_min(real a, real b) { return a < b ? a : b; }
inline real gb_clamp(real x, real lo, real hi) {
    return gb_min(hi, gb_max(lo, x));
}

// ---------------------------------------------------------------------------
// Sensor Raycasting (FP64 when cl_khr_fp64 is available, FP32 fallback)
// ---------------------------------------------------------------------------

inline real bounds_exit_r(real2 o, real2 d, real4 bounds, real max_dist) {
    real best = max_dist;
    if (d.x > REAL_BOUND_EPS) {
        real t = (bounds.z - o.x) / d.x;
        if (t >= (real)0.0 && t < best) best = t;
    } else if (d.x < -REAL_BOUND_EPS) {
        real t = (bounds.x - o.x) / d.x;
        if (t >= (real)0.0 && t < best) best = t;
    }
    if (d.y > REAL_BOUND_EPS) {
        real t = (bounds.w - o.y) / d.y;
        if (t >= (real)0.0 && t < best) best = t;
    } else if (d.y < -REAL_BOUND_EPS) {
        real t = (bounds.y - o.y) / d.y;
        if (t >= (real)0.0 && t < best) best = t;
    }
    return best;
}

inline int gb_ray_hits_aabb_r(real2 o, real2 inv_d, int parallel_x, int parallel_y,
                              real4 box, real best) {
    real near_t = (real)0.0;
    real far_t = best;
    if (parallel_x) {
        if (o.x < box.x || o.x > box.z) return 0;
    } else {
        real t1 = (box.x - o.x) * inv_d.x;
        real t2 = (box.z - o.x) * inv_d.x;
        near_t = gb_max(near_t, gb_min(t1, t2));
        far_t = gb_min(far_t, gb_max(t1, t2));
        if (near_t > far_t) return 0;
    }
    if (parallel_y) {
        if (o.y < box.y || o.y > box.w) return 0;
    } else {
        real t1 = (box.y - o.y) * inv_d.y;
        real t2 = (box.w - o.y) * inv_d.y;
        near_t = gb_max(near_t, gb_min(t1, t2));
        far_t = gb_min(far_t, gb_max(t1, t2));
        if (near_t > far_t) return 0;
    }
    return near_t <= far_t;
}

inline real gb_ray_aabb_r(real2 o, real2 inv_d, int parallel_x, int parallel_y,
                          real4 box, real best) {
    real near_t = -REAL_HUGE;
    real far_t = best;
    if (parallel_x) {
        if (o.x < box.x || o.x > box.z) return best;
    } else {
        real t1 = (box.x - o.x) * inv_d.x;
        real t2 = (box.z - o.x) * inv_d.x;
        near_t = gb_max(near_t, gb_min(t1, t2));
        far_t = gb_min(far_t, gb_max(t1, t2));
        if (near_t > far_t) return best;
    }
    if (parallel_y) {
        if (o.y < box.y || o.y > box.w) return best;
    } else {
        real t1 = (box.y - o.y) * inv_d.y;
        real t2 = (box.w - o.y) * inv_d.y;
        near_t = gb_max(near_t, gb_min(t1, t2));
        far_t = gb_min(far_t, gb_max(t1, t2));
        if (near_t > far_t) return best;
    }
    if (near_t >= (real)0.0) return near_t < best ? near_t : best;
    return (far_t >= (real)0.0 && far_t < best) ? far_t : best;
}

inline real ray_circle_sensor_r(real2 origin, real2 direction,
                                real2 center, real radius_sq, real limit) {
    real2 q = origin - center;
    real vv = dot(q, q);
    if (vv <= radius_sq) return (real)0.0;
    real b = dot(q, direction);
    if (b > (real)0.0) return REAL_HUGE;
    real disc = b * b - (vv - radius_sq);
    if (disc < (real)0.0) return REAL_HUGE;
    real t = -b - sqrt(disc);
    return (t >= (real)0.0 && t <= limit) ? t : REAL_HUGE;
}

inline real ray_distance_r(real2 origin, real2 direction, real2 inv_d,
                           int parallel_x, int parallel_y, real best, int o,
                           __global const int *types,
                           __global const real4 *geom,
                           __global const real4 *aabb,
                           __global const int *vcounts,
                           __global const real2 *verts) {
    int type = types[o];
    if (type == 2) {
        real4 g = geom[o];
        real2 q = origin - g.xy;
        real c = dot(q, q) - g.w;
        real b = dot(q, direction);
        real disc = b * b - c;
        if (disc < (real)0.0) return best;
        real sq = sqrt(disc);
        real t1 = -b - sq;
        if (t1 >= (real)0.0) return t1 < best ? t1 : best;
        real t2 = -b + sq;
        return (t2 >= (real)0.0 && t2 < best) ? t2 : best;
    }
    if (type == 1) {
        return gb_ray_aabb_r(origin, inv_d, parallel_x, parallel_y, geom[o], best);
    }
    if (!gb_ray_hits_aabb_r(origin, inv_d, parallel_x, parallel_y, aabb[o], best)) {
        return best;
    }
    int n = vcounts[o];
    if (n <= 0) return best;
    const __global real2 *pv = verts + o * 64;
    real2 a = pv[n - 1];
    for (int i = 0; i < n; ++i) {
        real2 b = pv[i];
        real2 e = b - a;
        real den = direction.x * e.y - direction.y * e.x;
        if (fabs(den) >= REAL_EPS) {
            real inv_den = (real)1.0 / den;
            real2 q = a - origin;
            real ray_t = (q.x * e.y - q.y * e.x) * inv_den;
            if (ray_t >= (real)0.0 && ray_t < best) {
                real edge_t = (q.x * direction.y - q.y * direction.x) * inv_den;
                if (edge_t >= (real)0.0 && edge_t <= (real)1.0) {
                    best = ray_t;
                }
            }
        }
        a = b;
    }
    return best;
}

// ---------------------------------------------------------------------------
// Physics Geometry (clearance & swept-segment collision)
// ---------------------------------------------------------------------------

inline real gb_point_segment_sq(real2 p, real2 a, real2 b) {
    real2 v = b - a;
    real d = dot(v, v);
    real t = d == (real)0.0 ? (real)0.0 : gb_clamp(dot(p - a, v) / d, (real)0.0, (real)1.0);
    real2 diff = p - (a + t * v);
    return dot(diff, diff);
}

inline int gb_inside_polygon_r(real2 p, const __global real2 *pv, int n) {
    int inside = 0;
    real2 a = pv[n - 1];
    for (int i = 0; i < n; ++i) {
        real2 b = pv[i];
        if ((a.y > p.y) != (b.y > p.y) &&
            p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)
            inside = !inside;
        a = b;
    }
    return inside;
}

inline real shape_clearance_gpu(real2 p, real max_range, int o,
                                __global const int *types,
                                __global const real4 *geom,
                                __global const real4 *aabb,
                                __global const int *vcounts,
                                __global const real2 *verts) {
    real4 box = aabb[o];
    real adx = gb_max(gb_max(box.x - p.x, (real)0.0), p.x - box.z);
    real ady = gb_max(gb_max(box.y - p.y, (real)0.0), p.y - box.w);
    if (adx * adx + ady * ady >= max_range * max_range) {
        return INFINITY;
    }
    int type = types[o];
    if (type == 1) {
        if (adx != (real)0.0 || ady != (real)0.0) return sqrt(adx * adx + ady * ady);
        return -gb_min(gb_min(p.x - box.x, box.z - p.x), gb_min(p.y - box.y, box.w - p.y));
    }
    if (type == 2) {
        real4 g = geom[o];
        real2 diff = p - g.xy;
        return sqrt(dot(diff, diff)) - g.z;
    }
    int n = vcounts[o];
    if (n <= 0) return INFINITY;
    const __global real2 *pv = verts + o * 64;
    real best_sq = INFINITY;
    real2 a = pv[n - 1];
    for (int i = 0; i < n; ++i) {
        real2 b = pv[i];
        best_sq = gb_min(best_sq, gb_point_segment_sq(p, a, b));
        a = b;
    }
    real best = sqrt(best_sq);
    return gb_inside_polygon_r(p, pv, n) ? -best : best;
}

inline real gb_orient(real2 p, real2 q, real2 r) {
    return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
}
inline int gb_on_segment(real2 p, real2 q, real2 r) {
    return gb_min(p.x, q.x) - REAL_BOUND_EPS <= r.x && r.x <= gb_max(p.x, q.x) + REAL_BOUND_EPS &&
           gb_min(p.y, q.y) - REAL_BOUND_EPS <= r.y && r.y <= gb_max(p.y, q.y) + REAL_BOUND_EPS;
}
inline int gb_segments_intersect(real2 a, real2 b, real2 c, real2 d) {
    real x = gb_orient(a, b, c), y = gb_orient(a, b, d);
    real z = gb_orient(c, d, a), w = gb_orient(c, d, b);
    if (x * y < (real)0.0 && z * w < (real)0.0) return 1;
    return (fabs(x) <= REAL_BOUND_EPS && gb_on_segment(a, b, c)) ||
           (fabs(y) <= REAL_BOUND_EPS && gb_on_segment(a, b, d)) ||
           (fabs(z) <= REAL_BOUND_EPS && gb_on_segment(c, d, a)) ||
           (fabs(w) <= REAL_BOUND_EPS && gb_on_segment(c, d, b));
}

inline int gb_segment_rect_clear(real2 a, real2 b, real radius_sq, real4 box) {
    real l = box.x, t = box.y, r = box.z, bot = box.w;
    if ((a.x >= l && a.x <= r && a.y >= t && a.y <= bot) ||
        (b.x >= l && b.x <= r && b.y >= t && b.y <= bot)) {
        return 0;
    }
    real dx = b.x - a.x;
    real dy = b.y - a.y;
    real t0 = (real)0.0, t1 = (real)1.0;
    int hit = 1;
    if (fabs(dx) < (real)1e-12) {
        if (a.x < l || a.x > r) hit = 0;
    } else {
        real inv_x = (real)1.0 / dx;
        real u1 = (l - a.x) * inv_x;
        real u2 = (r - a.x) * inv_x;
        t0 = gb_max(t0, gb_min(u1, u2));
        t1 = gb_min(t1, gb_max(u1, u2));
        if (t0 > t1) hit = 0;
    }
    if (hit) {
        if (fabs(dy) < (real)1e-12) {
            if (a.y < t || a.y > bot) hit = 0;
        } else {
            real inv_y = (real)1.0 / dy;
            real u1 = (t - a.y) * inv_y;
            real u2 = (bot - a.y) * inv_y;
            t0 = gb_max(t0, gb_min(u1, u2));
            t1 = gb_min(t1, gb_max(u1, u2));
            if (t0 > t1) hit = 0;
        }
    }
    if (hit) return 0;

    real ax = gb_max(gb_max(l - a.x, (real)0.0), a.x - r);
    real ay = gb_max(gb_max(t - a.y, (real)0.0), a.y - bot);
    if (ax * ax + ay * ay <= radius_sq) return 0;
    real bx = gb_max(gb_max(l - b.x, (real)0.0), b.x - r);
    real by = gb_max(gb_max(t - b.y, (real)0.0), b.y - bot);
    if (bx * bx + by * by <= radius_sq) return 0;

    if (gb_point_segment_sq((real2)(l, t), a, b) <= radius_sq) return 0;
    if (gb_point_segment_sq((real2)(r, t), a, b) <= radius_sq) return 0;
    if (gb_point_segment_sq((real2)(r, bot), a, b) <= radius_sq) return 0;
    if (gb_point_segment_sq((real2)(l, bot), a, b) <= radius_sq) return 0;
    return 1;
}

inline int segment_clear_gpu(real2 a, real2 b, real radius, real4 bounds,
                             int nobs, __global const int *types,
                             __global const real4 *geom,
                             __global const real4 *aabb,
                             __global const int *vcounts,
                             __global const real2 *verts) {
    if (a.x < bounds.x + radius || a.x > bounds.z - radius ||
        a.y < bounds.y + radius || a.y > bounds.w - radius ||
        b.x < bounds.x + radius || b.x > bounds.z - radius ||
        b.y < bounds.y + radius || b.y > bounds.w - radius) return 0;
    real seg_min_x = gb_min(a.x, b.x) - radius;
    real seg_max_x = gb_max(a.x, b.x) + radius;
    real seg_min_y = gb_min(a.y, b.y) - radius;
    real seg_max_y = gb_max(a.y, b.y) + radius;
    real radius_sq = radius * radius;
    for (int o = 0; o < nobs; ++o) {
        real4 box = aabb[o];
        if (seg_max_x < box.x || seg_min_x > box.z || seg_max_y < box.y || seg_min_y > box.w)
            continue;
        int type = types[o];
        if (type == 1) {
            if (!gb_segment_rect_clear(a, b, radius_sq, box)) return 0;
        } else if (type == 2) {
            real4 g = geom[o];
            real lim = g.z + radius;
            if (gb_point_segment_sq(g.xy, a, b) <= lim * lim) return 0;
        } else {
            int n = vcounts[o];
            if (n <= 0) continue;
            const __global real2 *pv = verts + o * 64;
            if (gb_inside_polygon_r(a, pv, n) || gb_inside_polygon_r(b, pv, n)) return 0;
            real2 c = pv[n - 1];
            for (int i = 0; i < n; ++i) {
                real2 d = pv[i];
                if (gb_segments_intersect(a, b, c, d)) return 0;
                if (gb_point_segment_sq(a, c, d) <= radius_sq) return 0;
                if (gb_point_segment_sq(b, c, d) <= radius_sq) return 0;
                if (gb_point_segment_sq(c, a, b) <= radius_sq) return 0;
                c = d;
            }
        }
    }
    return 1;
}
"""


def pack_food_nodes(map_definition, np_module, real_dtype):
    """Pack up to MAX_FOOD_NODES (64) food nodes into contiguous GPU host arrays.

    Returns (food_geom, food_respawn, nfood) where:
      - food_geom has shape (max(1, nfood), 4) of real_dtype: (x, y, radius, energy)
      - food_respawn has shape (max(1, nfood),) of int32: respawn_steps
      - nfood is the actual food node count (0..MAX_FOOD_NODES)
    """
    nodes = tuple(getattr(map_definition, "food_nodes", ()))[:MAX_FOOD_NODES]
    nfood = len(nodes)
    cap = max(1, nfood)
    food_geom = np_module.zeros((cap, 4), dtype=real_dtype)
    food_respawn = np_module.zeros(cap, dtype=np_module.int32)
    for idx, node in enumerate(nodes):
        food_geom[idx] = (node.x, node.y, node.radius, node.energy)
        food_respawn[idx] = int(node.respawn_steps)
    return food_geom, food_respawn, nfood
