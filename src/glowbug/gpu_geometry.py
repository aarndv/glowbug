"""OpenCL C geometry helpers for the GPU physics and sensing kernels.

The host packs obstacle types as 1=rectangle, 2=circle, 3=polygon.
FP32 buffers (geom_f, aabb_f, verts_f) accelerate sensor raycasting while
FP64 buffers (geom_d, aabb_d, verts_d) preserve exact CPU-replayable physics.
"""

OPENCL_GEOMETRY = r"""
inline double gb_max(double a, double b) { return a > b ? a : b; }
inline double gb_min(double a, double b) { return a < b ? a : b; }
inline double gb_clamp(double x, double lo, double hi) {
    return gb_min(hi, gb_max(lo, x));
}

// ---------------------------------------------------------------------------
// FP32 Sensor Raycasting (fast path for consumer GPUs)
// ---------------------------------------------------------------------------

inline float bounds_exit_f32(float2 o, float2 d, float4 bounds, float max_dist) {
    float best = max_dist;
    if (d.x > 1e-7f) best = fmin(best, (bounds.z - o.x) / d.x);
    else if (d.x < -1e-7f) best = fmin(best, (bounds.x - o.x) / d.x);
    if (d.y > 1e-7f) best = fmin(best, (bounds.w - o.y) / d.y);
    else if (d.y < -1e-7f) best = fmin(best, (bounds.y - o.y) / d.y);
    return best >= 0.0f ? best : max_dist;
}

inline float gb_ray_aabb_f32(float2 o, float2 inv_d, int parallel_x, int parallel_y,
                             float4 box, float best) {
    float near_t = -1e30f;
    float far_t = best;
    if (parallel_x) {
        if (o.x < box.x || o.x > box.z) return best;
    } else {
        float t1 = (box.x - o.x) * inv_d.x;
        float t2 = (box.z - o.x) * inv_d.x;
        near_t = fmax(near_t, fmin(t1, t2));
        far_t = fmin(far_t, fmax(t1, t2));
        if (near_t > far_t) return best;
    }
    if (parallel_y) {
        if (o.y < box.y || o.y > box.w) return best;
    } else {
        float t1 = (box.y - o.y) * inv_d.y;
        float t2 = (box.w - o.y) * inv_d.y;
        near_t = fmax(near_t, fmin(t1, t2));
        far_t = fmin(far_t, fmax(t1, t2));
        if (near_t > far_t) return best;
    }
    if (near_t >= 0.0f) return near_t;
    return far_t >= 0.0f ? far_t : best;
}

inline float ray_distance_f32(float2 origin, float2 direction, float2 inv_d,
                              int parallel_x, int parallel_y, float best, int o,
                              __global const int *types,
                              __global const float4 *geom_f,
                              __global const float4 *aabb_f,
                              __global const int *vcounts,
                              __global const float2 *verts_f) {
    int type = types[o];
    if (type == 2) {
        float4 g = geom_f[o];
        float2 q = origin - g.xy;
        float c = dot(q, q) - g.w;
        if (c <= 0.0f) return 0.0f;
        float b = dot(q, direction);
        if (b > 0.0f) return best;
        float disc = b * b - c;
        if (disc < 0.0f) return best;
        float t = -b - sqrt(disc);
        return (t >= 0.0f && t < best) ? t : best;
    }
    if (type == 1) {
        return gb_ray_aabb_f32(origin, inv_d, parallel_x, parallel_y, geom_f[o], best);
    }
    // Polygon: cull against precomputed AABB before testing edges.
    if (gb_ray_aabb_f32(origin, inv_d, parallel_x, parallel_y, aabb_f[o], best) >= best) {
        return best;
    }
    int n = vcounts[o];
    if (n <= 0) return best;
    const __global float2 *pv = verts_f + o * 64;
    float2 a = pv[n - 1];
    for (int i = 0; i < n; ++i) {
        float2 b = pv[i];
        float2 e = b - a;
        float den = direction.x * e.y - direction.y * e.x;
        if (fabs(den) >= 1e-7f) {
            float inv_den = 1.0f / den;
            float2 q = a - origin;
            float ray_t = (q.x * e.y - q.y * e.x) * inv_den;
            if (ray_t >= 0.0f && ray_t < best) {
                float edge_t = (q.x * direction.y - q.y * direction.x) * inv_den;
                if (edge_t >= 0.0f && edge_t <= 1.0f) {
                    best = ray_t;
                }
            }
        }
        a = b;
    }
    return best;
}

// ---------------------------------------------------------------------------
// FP64 Physics Geometry (exact parity with CPU simulation)
// ---------------------------------------------------------------------------

inline double gb_point_segment_sq(double2 p, double2 a, double2 b) {
    double2 v = b - a;
    double d = dot(v, v);
    double t = d == 0.0 ? 0.0 : gb_clamp(dot(p - a, v) / d, 0.0, 1.0);
    double2 diff = p - (a + t * v);
    return dot(diff, diff);
}

inline int gb_inside_polygon_d(double2 p, const __global double2 *pv, int n) {
    int inside = 0;
    double2 a = pv[n - 1];
    for (int i = 0; i < n; ++i) {
        double2 b = pv[i];
        if ((a.y > p.y) != (b.y > p.y) &&
            p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)
            inside = !inside;
        a = b;
    }
    return inside;
}

inline double shape_clearance_gpu(double2 p, double max_range, int o,
                                  __global const int *types,
                                  __global const double4 *geom_d,
                                  __global const double4 *aabb_d,
                                  __global const int *vcounts,
                                  __global const double2 *verts_d) {
    // Quick AABB rejection for clearance queries bounded by recharge range.
    double4 box = aabb_d[o];
    double adx = gb_max(gb_max(box.x - p.x, 0.0), p.x - box.z);
    double ady = gb_max(gb_max(box.y - p.y, 0.0), p.y - box.w);
    if (adx * adx + ady * ady >= max_range * max_range) {
        return INFINITY;
    }
    int type = types[o];
    if (type == 1) {
        if (adx != 0.0 || ady != 0.0) return sqrt(adx * adx + ady * ady);
        return -gb_min(gb_min(p.x - box.x, box.z - p.x), gb_min(p.y - box.y, box.w - p.y));
    }
    if (type == 2) {
        double4 g = geom_d[o];
        double2 diff = p - g.xy;
        return sqrt(dot(diff, diff)) - g.z;
    }
    int n = vcounts[o];
    if (n <= 0) return INFINITY;
    const __global double2 *pv = verts_d + o * 64;
    double best_sq = INFINITY;
    double2 a = pv[n - 1];
    for (int i = 0; i < n; ++i) {
        double2 b = pv[i];
        best_sq = gb_min(best_sq, gb_point_segment_sq(p, a, b));
        a = b;
    }
    double best = sqrt(best_sq);
    return gb_inside_polygon_d(p, pv, n) ? -best : best;
}

inline double gb_orient(double2 p, double2 q, double2 r) {
    return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
}
inline int gb_on_segment(double2 p, double2 q, double2 r) {
    return fmin(p.x, q.x) - 1e-9 <= r.x && r.x <= fmax(p.x, q.x) + 1e-9 &&
           fmin(p.y, q.y) - 1e-9 <= r.y && r.y <= fmax(p.y, q.y) + 1e-9;
}
inline int gb_segments_intersect(double2 a, double2 b, double2 c, double2 d) {
    double x = gb_orient(a, b, c), y = gb_orient(a, b, d);
    double z = gb_orient(c, d, a), w = gb_orient(c, d, b);
    if (x * y < 0.0 && z * w < 0.0) return 1;
    return (fabs(x) <= 1e-9 && gb_on_segment(a, b, c)) ||
           (fabs(y) <= 1e-9 && gb_on_segment(a, b, d)) ||
           (fabs(z) <= 1e-9 && gb_on_segment(c, d, a)) ||
           (fabs(w) <= 1e-9 && gb_on_segment(c, d, b));
}

inline int gb_segment_rect_clear(double2 a, double2 b, double radius_sq, double4 box) {
    double l = box.x, t = box.y, r = box.z, bot = box.w;
    // Endpoint inside rectangle
    if ((a.x >= l && a.x <= r && a.y >= t && a.y <= bot) ||
        (b.x >= l && b.x <= r && b.y >= t && b.y <= bot)) {
        return 0;
    }
    // Analytical slab test for segment intersection with [l, r] x [t, bot]
    double dx = b.x - a.x;
    double dy = b.y - a.y;
    double t0 = 0.0, t1 = 1.0;
    int hit = 1;
    if (fabs(dx) < 1e-12) {
        if (a.x < l || a.x > r) hit = 0;
    } else {
        double inv_x = 1.0 / dx;
        double u1 = (l - a.x) * inv_x;
        double u2 = (r - a.x) * inv_x;
        t0 = gb_max(t0, gb_min(u1, u2));
        t1 = gb_min(t1, gb_max(u1, u2));
        if (t0 > t1) hit = 0;
    }
    if (hit) {
        if (fabs(dy) < 1e-12) {
            if (a.y < t || a.y > bot) hit = 0;
        } else {
            double inv_y = 1.0 / dy;
            double u1 = (t - a.y) * inv_y;
            double u2 = (bot - a.y) * inv_y;
            t0 = gb_max(t0, gb_min(u1, u2));
            t1 = gb_min(t1, gb_max(u1, u2));
            if (t0 > t1) hit = 0;
        }
    }
    if (hit) return 0;

    // Closest distance from endpoints a, b to rectangle
    double ax = gb_max(gb_max(l - a.x, 0.0), a.x - r);
    double ay = gb_max(gb_max(t - a.y, 0.0), a.y - bot);
    if (ax * ax + ay * ay <= radius_sq) return 0;
    double bx = gb_max(gb_max(l - b.x, 0.0), b.x - r);
    double by = gb_max(gb_max(t - b.y, 0.0), b.y - bot);
    if (bx * bx + by * by <= radius_sq) return 0;

    // Closest distance from rectangle corners to segment a->b
    if (gb_point_segment_sq((double2)(l, t), a, b) <= radius_sq) return 0;
    if (gb_point_segment_sq((double2)(r, t), a, b) <= radius_sq) return 0;
    if (gb_point_segment_sq((double2)(r, bot), a, b) <= radius_sq) return 0;
    if (gb_point_segment_sq((double2)(l, bot), a, b) <= radius_sq) return 0;
    return 1;
}

inline int segment_clear_gpu(double2 a, double2 b, double radius, double4 bounds,
                             int nobs, __global const int *types,
                             __global const double4 *geom_d,
                             __global const double4 *aabb_d,
                             __global const int *vcounts,
                             __global const double2 *verts_d) {
    if (a.x < bounds.x + radius || a.x > bounds.z - radius ||
        a.y < bounds.y + radius || a.y > bounds.w - radius ||
        b.x < bounds.x + radius || b.x > bounds.z - radius ||
        b.y < bounds.y + radius || b.y > bounds.w - radius) return 0;
    double seg_min_x = gb_min(a.x, b.x) - radius;
    double seg_max_x = gb_max(a.x, b.x) + radius;
    double seg_min_y = gb_min(a.y, b.y) - radius;
    double seg_max_y = gb_max(a.y, b.y) + radius;
    double radius_sq = radius * radius;
    for (int o = 0; o < nobs; ++o) {
        double4 box = aabb_d[o];
        if (seg_max_x < box.x || seg_min_x > box.z || seg_max_y < box.y || seg_min_y > box.w)
            continue;
        int type = types[o];
        if (type == 1) {
            if (!gb_segment_rect_clear(a, b, radius_sq, box)) return 0;
        } else if (type == 2) {
            double4 g = geom_d[o];
            double lim = g.z + radius;
            if (gb_point_segment_sq(g.xy, a, b) <= lim * lim) return 0;
        } else {
            int n = vcounts[o];
            if (n <= 0) continue;
            const __global double2 *pv = verts_d + o * 64;
            if (gb_inside_polygon_d(a, pv, n) || gb_inside_polygon_d(b, pv, n)) return 0;
            double2 c = pv[n - 1];
            for (int i = 0; i < n; ++i) {
                double2 d = pv[i];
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
