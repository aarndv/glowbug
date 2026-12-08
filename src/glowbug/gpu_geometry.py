"""OpenCL C geometry helpers for the GPU physics kernels.

The host packs obstacle types as 1=rectangle, 2=circle, 3=polygon. Geometry
records use four doubles per obstacle; polygon vertices use a 64-vertex stride.
"""

OPENCL_GEOMETRY = r"""
inline double gb_max(double a, double b) { return a > b ? a : b; }
inline double gb_min(double a, double b) { return a < b ? a : b; }
inline double gb_clamp(double x, double lo, double hi) {
    return gb_min(hi, gb_max(lo, x));
}

inline int gb_vertex_count(int o, __global const int *types,
                           __global const int *vcounts) {
    return types[o] == 1 ? 4 : (types[o] == 3 ? vcounts[o] : 0);
}

inline double2 gb_vertex(int o, int i, __global const double *geom,
                         __global const int *types,
                         __global const double2 *verts) {
    if (types[o] == 1) {
        double l = geom[4 * o], t = geom[4 * o + 1];
        double r = geom[4 * o + 2], b = geom[4 * o + 3];
        if (i == 0) return (double2)(l, t);
        if (i == 1) return (double2)(r, t);
        if (i == 2) return (double2)(r, b);
        return (double2)(l, b);
    }
    return verts[o * 64 + i];
}

inline double gb_point_segment(double2 p, double2 a, double2 b) {
    double2 v = b - a;
    double d = dot(v, v);
    double t = d == 0.0 ? 0.0 : gb_clamp(dot(p - a, v) / d, 0.0, 1.0);
    return length(p - (a + t * v));
}

inline int gb_inside_polygon(double2 p, int o, int n,
                             __global const double *geom,
                             __global const int *types,
                             __global const double2 *verts) {
    int inside = 0;
    for (int i = 0; i < n; ++i) {
        double2 a = gb_vertex(o, i, geom, types, verts);
        double2 b = gb_vertex(o, (i + 1) % n, geom, types, verts);
        if ((a.y > p.y) != (b.y > p.y) &&
            p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)
            inside = !inside;
    }
    return inside;
}

double shape_clearance_gpu(double2 p, int o, __global const int *types,
                           __global const double *geom,
                           __global const int *vcounts,
                           __global const double2 *verts) {
    int type = types[o];
    if (type == 2) {
        double2 c = (double2)(geom[4 * o], geom[4 * o + 1]);
        return length(p - c) - geom[4 * o + 2];
    }
    if (type == 1) {
        double l = geom[4 * o], t = geom[4 * o + 1];
        double r = geom[4 * o + 2], b = geom[4 * o + 3];
        double dx = gb_max(gb_max(l - p.x, 0.0), p.x - r);
        double dy = gb_max(gb_max(t - p.y, 0.0), p.y - b);
        if (dx != 0.0 || dy != 0.0) return hypot(dx, dy);
        return -gb_min(gb_min(p.x - l, r - p.x), gb_min(p.y - t, b - p.y));
    }
    int n = vcounts[o];
    if (n <= 0) return INFINITY;
    double best = INFINITY;
    for (int i = 0; i < n; ++i) {
        double2 a = gb_vertex(o, i, geom, types, verts);
        double2 b = gb_vertex(o, (i + 1) % n, geom, types, verts);
        best = gb_min(best, gb_point_segment(p, a, b));
    }
    return gb_inside_polygon(p, o, n, geom, types, verts) ? -best : best;
}

inline double gb_ray_rect(double2 o, double2 d, double l, double t,
                          double r, double b) {
    double near_t = -INFINITY, far_t = INFINITY;
    if (fabs(d.x) < 1e-10) {
        if (o.x < l || o.x > r) return INFINITY;
    } else {
        double inv_x = 1.0 / d.x;
        double t1 = (l - o.x) * inv_x;
        double t2 = (r - o.x) * inv_x;
        near_t = gb_max(near_t, gb_min(t1, t2));
        far_t = gb_min(far_t, gb_max(t1, t2));
        if (near_t > far_t) return INFINITY;
    }
    if (fabs(d.y) < 1e-10) {
        if (o.y < t || o.y > b) return INFINITY;
    } else {
        double inv_y = 1.0 / d.y;
        double t1 = (t - o.y) * inv_y;
        double t2 = (b - o.y) * inv_y;
        near_t = gb_max(near_t, gb_min(t1, t2));
        far_t = gb_min(far_t, gb_max(t1, t2));
        if (near_t > far_t) return INFINITY;
    }
    if (near_t >= 0.0) return near_t;
    return far_t >= 0.0 ? far_t : INFINITY;
}

double ray_distance_gpu(double2 origin, double2 direction, int o,
                        __global const int *types,
                        __global const double *geom,
                        __global const int *vcounts,
                        __global const double2 *verts) {
    int type = types[o];
    if (type == 2) {
        double2 q = origin - (double2)(geom[4 * o], geom[4 * o + 1]);
        double b = 2.0 * dot(q, direction);
        double radius = geom[4 * o + 2];
        double c = dot(q, q) - radius * radius;
        double disc = b * b - 4.0 * c;
        if (disc < 0.0) return INFINITY;
        double root = sqrt(disc);
        double x1 = (-b - root) / 2.0, x2 = (-b + root) / 2.0;
        if (x1 >= 0.0) return x1;
        return x2 >= 0.0 ? x2 : INFINITY;
    }
    if (type == 1)
        return gb_ray_rect(origin, direction, geom[4 * o], geom[4 * o + 1],
                           geom[4 * o + 2], geom[4 * o + 3]);
    int n = vcounts[o];
    double best = INFINITY;
    for (int i = 0; i < n; ++i) {
        double2 a = gb_vertex(o, i, geom, types, verts);
        double2 b = gb_vertex(o, (i + 1) % n, geom, types, verts);
        double2 e = b - a, q = a - origin;
        double den = direction.x * e.y - direction.y * e.x;
        if (fabs(den) < 1e-10) continue;
        double ray_t = (q.x * e.y - q.y * e.x) / den;
        double edge_t = (q.x * direction.y - q.y * direction.x) / den;
        if (ray_t >= 0.0 && edge_t >= 0.0 && edge_t <= 1.0)
            best = gb_min(best, ray_t);
    }
    return best;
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

inline double gb_segment_shape_distance(double2 a, double2 b, int o,
                        __global const int *types,
                        __global const double *geom,
                        __global const int *vcounts,
                        __global const double2 *verts) {
    if (types[o] == 2) {
        double2 c = (double2)(geom[4 * o], geom[4 * o + 1]);
        return gb_max(0.0, gb_point_segment(c, a, b) - geom[4 * o + 2]);
    }
    int n = gb_vertex_count(o, types, vcounts);
    if (n <= 0) return INFINITY;
    if (gb_inside_polygon(a, o, n, geom, types, verts) ||
        gb_inside_polygon(b, o, n, geom, types, verts)) return 0.0;
    double best = INFINITY;
    for (int i = 0; i < n; ++i) {
        double2 c = gb_vertex(o, i, geom, types, verts);
        double2 d = gb_vertex(o, (i + 1) % n, geom, types, verts);
        if (gb_segments_intersect(a, b, c, d)) return 0.0;
        best = gb_min(best, gb_point_segment(a, c, d));
        best = gb_min(best, gb_point_segment(b, c, d));
        best = gb_min(best, gb_point_segment(c, a, b));
        best = gb_min(best, gb_point_segment(d, a, b));
    }
    return best;
}

int segment_clear_gpu(double2 a, double2 b, double radius, double4 bounds,
                      int nobs, __global const int *types,
                      __global const double *geom,
                      __global const int *vcounts,
                      __global const double2 *verts) {
    if (a.x < bounds.x + radius || a.x > bounds.z - radius ||
        a.y < bounds.y + radius || a.y > bounds.w - radius ||
        b.x < bounds.x + radius || b.x > bounds.z - radius ||
        b.y < bounds.y + radius || b.y > bounds.w - radius) return 0;
    double seg_min_x = gb_min(a.x, b.x) - radius;
    double seg_max_x = gb_max(a.x, b.x) + radius;
    double seg_min_y = gb_min(a.y, b.y) - radius;
    double seg_max_y = gb_max(a.y, b.y) + radius;
    for (int o = 0; o < nobs; ++o) {
        int type = types[o];
        if (type == 1) {
            double l = geom[4 * o], t = geom[4 * o + 1];
            double r = geom[4 * o + 2], bot = geom[4 * o + 3];
            if (seg_max_x < l || seg_min_x > r || seg_max_y < t || seg_min_y > bot)
                continue;
        } else if (type == 2) {
            double cx = geom[4 * o], cy = geom[4 * o + 1], cr = geom[4 * o + 2];
            if (seg_max_x < cx - cr || seg_min_x > cx + cr || seg_max_y < cy - cr || seg_min_y > cy + cr)
                continue;
        }
        if (gb_segment_shape_distance(a, b, o, types, geom, vcounts, verts) <= radius)
            return 0;
    }
    return 1;
}

double bounds_exit_gpu(double2 o, double2 d, double4 bounds) {
    double best = INFINITY;
    double x = INFINITY, y = INFINITY;
    if (d.x > 1e-9) x = (bounds.z - o.x) / d.x;
    else if (d.x < -1e-9) x = (bounds.x - o.x) / d.x;
    if (d.y > 1e-9) y = (bounds.w - o.y) / d.y;
    else if (d.y < -1e-9) y = (bounds.y - o.y) / d.y;
    if (x >= 0.0) best = gb_min(best, x);
    if (y >= 0.0) best = gb_min(best, y);
    return best;
}
"""
