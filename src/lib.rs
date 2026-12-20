//! Polygon tessellation: a Rust port of the SGI GLU tessellator.
//!
//! Handles what simpler triangulators do not: self-intersecting contours,
//! overlapping contours, holes at any nesting depth, coincident and
//! collinear vertices, and five winding rules.
//!
//! The interface follows the GLU one. Contours are fed in vertex by vertex,
//! each vertex carrying a caller-chosen value; the result is delivered to a
//! [`Handler`], which is also asked to produce a value for any vertex
//! the tessellator has to create where edges cross.
//!
//! # Differences from GLU
//!
//! - Callbacks are the methods of one [`Handler`], passed to
//!   [`Tessellator::end_polygon`]. Nothing is called before that, so
//!   errors raised by earlier calls are delivered then, ahead of the
//!   output.
//! - Calling [`Tessellator::begin_polygon`] while a polygon is open drops
//!   the open one (with an error). GLU tessellates it first.
//! - A NaN coordinate is an error and the polygon produces no output. GLU
//!   leaves the result undefined.
//! - [`Handler::combine`] has to be implemented. In GLU the callback is
//!   optional.
//! - Edge flags are switched on with [`Tessellator::set_edge_flags`], not
//!   by registering a callback.
//! - Triangles are emitted in a different order, and the order is not
//!   something to rely on: it depends on details of the input (whether
//!   any vertices coincide, for one) and may change between versions.
//!
//! # Limits
//!
//! Coordinates beyond 1e150 in magnitude are clamped. Shapes so small that
//! products of their coordinate differences underflow (sizes around 1e-160
//! and below) may produce no output. A polygon is limited to about two
//! thousand million edges, counting those added where edges cross; beyond
//! that the tessellator panics.
//!
//! # Licence
//!
//! SGI Free Software License B, version 2.0. Derived from the OpenGL
//! Sample Implementation, version 1.2.1, copyright (c) 1991-2000 Silicon
//! Graphics, Inc., by way of libtess.js, copyright 2012 Google Inc. See the
//! LICENSE file.
//!
//! ```
//! use libtess::{Tessellator, Handler};
//!
//! struct Collect(Vec<[f64; 2]>);
//! impl Handler<[f64; 2]> for Collect {
//!     fn vertex(&mut self, data: &[f64; 2]) {
//!         self.0.push(*data);
//!     }
//!     fn combine(&mut self, coords: [f64; 3], _: [Option<&[f64; 2]>; 4], _: [f64; 4]) -> Option<[f64; 2]> {
//!         Some([coords[0], coords[1]])
//!     }
//! }
//!
//! let mut tess = Tessellator::new();
//! tess.set_normal(0.0, 0.0, 1.0);
//! tess.begin_polygon();
//! tess.begin_contour();
//! for p in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
//!     tess.vertex([p[0], p[1], 0.0], p);
//! }
//! tess.end_contour();
//! let mut out = Collect(Vec::new());
//! tess.end_polygon(&mut out);
//! assert_eq!(out.0.len(), 6); // two triangles
//! ```

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;

mod mesh;
mod pq;
mod render;
mod sweep;

use mesh::{F_HEAD, NIL, V_HEAD};
use render::Scratch;
use sweep::Core;

/// Coordinates beyond this in magnitude are clamped to it.
const MAX_COORD: f64 = 1e150;

/// Which regions of the plane count as inside the polygon, by winding
/// number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindingRule {
    Odd,
    NonZero,
    Positive,
    Negative,
    AbsGeqTwo,
}

impl WindingRule {
    /// Whether a region with winding number `n` is inside the polygon.
    #[inline]
    pub(crate) fn is_inside(self, n: i32) -> bool {
        match self {
            WindingRule::Odd => (n & 1) != 0,
            WindingRule::NonZero => n != 0,
            WindingRule::Positive => n > 0,
            WindingRule::Negative => n < 0,
            WindingRule::AbsGeqTwo => n >= 2 || n <= -2,
        }
    }
}

/// What a `begin` .. `end` group of vertices describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primitive {
    /// Every three vertices form one counter-clockwise triangle.
    Triangles,
    /// The vertices form one closed boundary loop.
    LineLoop,
}

/// A problem with the calls made or the input given. Reported through
/// [`Handler::error`]. After the first four the tessellator carries on
/// as if the missing call had been made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A contour, vertex or end call arrived with no polygon open.
    MissingBeginPolygon,
    /// A vertex or `end_contour` arrived with no contour open.
    MissingBeginContour,
    /// `begin_polygon` was called with a polygon still open. The open
    /// polygon is dropped.
    MissingEndPolygon,
    /// A contour was still open when the next one began or the polygon
    /// ended.
    MissingEndContour,
    /// A coordinate was beyond +-1e150 and has been clamped.
    CoordTooLarge,
    /// A coordinate was NaN. No output is produced for the polygon.
    NotANumber,
    /// Edges crossed and the handler's `combine` returned `None`. No output
    /// is produced for the polygon.
    NeedCombineCallback,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingBeginPolygon => "no polygon is open",
            Error::MissingBeginContour => "no contour is open",
            Error::MissingEndPolygon => "the previous polygon was not ended",
            Error::MissingEndContour => "the previous contour was not ended",
            Error::CoordTooLarge => "a coordinate was too large and has been clamped",
            Error::NotANumber => "a coordinate was NaN",
            Error::NeedCombineCallback => "edges cross and the handler did not combine the vertices",
        })
    }
}

impl std::error::Error for Error {}

/// Receives the result of a tessellation. `D` is the value attached to each
/// input vertex.
pub trait Handler<D> {
    fn begin(&mut self, _primitive: Primitive) {}

    /// One output vertex, identified by its value. In triangle output the
    /// calls come three at a time, one triangle after another.
    fn vertex(&mut self, data: &D);

    fn end(&mut self) {}

    /// Produce the value for a vertex created by the tessellator.
    ///
    /// `coords` is its position. `data` holds the values of up to four
    /// input vertices it derives from and `weights` their contributions
    /// (summing to 1). Called for an intersection of two edges (four
    /// sources) and when two coincident vertices are merged (two sources,
    /// weights 0.5 each).
    ///
    /// Returning `None` for a merge keeps the first vertex's value.
    /// Returning `None` for an intersection reports
    /// [`Error::NeedCombineCallback`] and suppresses the output, so only a
    /// handler whose input is known never to cross itself should do that.
    fn combine(&mut self, coords: [f64; 3], data: [Option<&D>; 4], weights: [f64; 4]) -> Option<D>;

    /// Only called when edge flags are enabled. Applies to every vertex
    /// that follows, until the next call: `true` if the triangle edge that
    /// starts at such a vertex lies on the polygon's boundary, `false` if
    /// it is an interior edge added by the tessellation.
    fn edge_flag(&mut self, _boundary: bool) {}

    /// Called from `end_polygon`, before any output, once for each error
    /// since the previous polygon ended.
    fn error(&mut self, _error: Error) {}
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Dormant,
    InPolygon,
    InContour,
}

/// A reusable tessellator. Reusing one instance across polygons keeps its
/// internal buffers allocated.
pub struct Tessellator<D> {
    core: Core<D>,
    scratch: Scratch,
    state: State,
    last_edge: u32,
    normal: [f64; 3],
    boundary_only: bool,
    edge_flags: bool,
    has_nonzero_z: bool,
    has_nan: bool,

    // Tracks whether the input could contain a zero-length edge or a
    // contour of fewer than three vertices. When it cannot, the pass that
    // removes them is skipped
    maybe_degenerate: bool,
    contour_len: usize,
    contour_first: [f64; 3],
    contour_last: [f64; 3],

    // When the normal is along Z, s and t are known as each vertex arrives,
    // so the projection pass can be skipped
    proj_done: bool,
    proj_t_mul: f64,
    proj_min: [f64; 2],
    proj_max: [f64; 2],

    /// Tests clear this to send `triangulate` and `outline` through
    /// `vertex` calls.
    #[cfg(test)]
    direct: bool,
}

impl<D> Default for Tessellator<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D> Tessellator<D> {
    pub fn new() -> Self {
        Tessellator {
            core: Core::new(),
            scratch: Scratch::default(),
            state: State::Dormant,
            last_edge: NIL,
            normal: [0.0; 3],
            boundary_only: false,
            edge_flags: false,
            has_nonzero_z: false,
            has_nan: false,
            maybe_degenerate: false,
            contour_len: 0,
            contour_first: [0.0; 3],
            contour_last: [0.0; 3],
            proj_done: false,
            proj_t_mul: 1.0,
            proj_min: [0.0; 2],
            proj_max: [0.0; 2],
            #[cfg(test)]
            direct: true,
        }
    }

    pub fn set_winding_rule(&mut self, rule: WindingRule) {
        self.core.rule = rule;
    }

    pub fn winding_rule(&self) -> WindingRule {
        self.core.rule
    }

    /// When set, the output is the boundary of the inside region as line
    /// loops instead of triangles.
    pub fn set_boundary_only(&mut self, on: bool) {
        self.boundary_only = on;
    }

    /// When set, [`Handler::edge_flag`] is called to say which triangle
    /// edges lie on the polygon's boundary. This takes a slower output
    /// path. In GLU this mode is switched on by registering an edge-flag
    /// callback.
    pub fn set_edge_flags(&mut self, on: bool) {
        self.edge_flags = on;
    }

    /// The polygon's plane normal. (0, 0, 0), the default, means compute it
    /// from the vertices. For 2D input, (0, 0, 1) is the fastest choice.
    pub fn set_normal(&mut self, x: f64, y: f64, z: f64) {
        self.normal = [x, y, z];
        if z != 0.0 && x == 0.0 && y == 0.0 {
            self.proj_t_mul = if z > 0.0 { 1.0 } else { -1.0 };
        }
    }

    /// Start a polygon. If one is already open it is dropped, and
    /// [`Error::MissingEndPolygon`] is reported when the new one ends.
    pub fn begin_polygon(&mut self) {
        if self.state != State::Dormant {
            // The previous polygon was never ended. It cannot be rendered
            // here, so it is dropped
            if self.state == State::InContour {
                self.core.errors.push(Error::MissingEndContour);
            }
            self.core.errors.push(Error::MissingEndPolygon);
        }
        self.start_polygon();
    }

    fn start_polygon(&mut self) {
        self.state = State::InPolygon;
        self.core.no_emit = false;
        self.core.m.reset();
        self.has_nonzero_z = false;
        self.has_nan = false;
        // After an out-of-order call the contour bookkeeping below is not
        // reliable, so assume the worst
        self.maybe_degenerate = !self.core.errors.is_empty();
        self.contour_len = 0;
        self.proj_done = self.normal[2] != 0.0 && self.normal[0] == 0.0 && self.normal[1] == 0.0;
        self.proj_min = [f64::INFINITY; 2];
        self.proj_max = [f64::NEG_INFINITY; 2];
        self.last_edge = NIL;
    }

    pub fn begin_contour(&mut self) {
        if self.state == State::Dormant {
            self.core.errors.push(Error::MissingBeginPolygon);
            self.start_polygon();
        } else if self.state == State::InContour {
            self.core.errors.push(Error::MissingEndContour);
        }
        self.state = State::InContour;
        self.last_edge = NIL;
        self.close_contour_check();
    }

    /// Called when a contour ends: it is degenerate if it is too short or
    /// its last vertex equals its first.
    #[inline]
    fn close_contour_check(&mut self) {
        if self.contour_len > 0 && (self.contour_len < 3 || self.contour_last == self.contour_first) {
            self.maybe_degenerate = true;
        }
        self.contour_len = 0;
    }

    /// Add a vertex to the current contour. `data` is handed back through
    /// the handler wherever this vertex appears in the output.
    pub fn vertex(&mut self, coords: [f64; 3], data: D) {
        if self.state != State::InContour {
            if self.state == State::Dormant {
                self.core.errors.push(Error::MissingBeginPolygon);
                self.start_polygon();
            }
            self.core.errors.push(Error::MissingBeginContour);
            self.state = State::InContour;
            self.last_edge = NIL;
            self.maybe_degenerate = true;
        }

        let mut too_large = false;
        let mut clamp = |c: f64| {
            if c < -MAX_COORD {
                too_large = true;
                -MAX_COORD
            } else if c > MAX_COORD {
                too_large = true;
                MAX_COORD
            } else {
                c
            }
        };
        let (x, y, z) = (clamp(coords[0]), clamp(coords[1]), clamp(coords[2]));
        if too_large {
            self.core.errors.push(Error::CoordTooLarge);
        }
        if x.is_nan() || y.is_nan() || z.is_nan() {
            // Every comparison the sweep makes would be meaningless. The
            // vertex is left out and the polygon will produce nothing
            self.core.errors.push(Error::NotANumber);
            self.has_nan = true;
            return;
        }

        let p = [x, y, z];
        if self.contour_len == 0 {
            self.contour_first = p;
        } else if p == self.contour_last {
            self.maybe_degenerate = true;
        }
        self.contour_last = p;
        self.contour_len += 1;

        if z != 0.0 {
            self.has_nonzero_z = true;
            self.proj_done = false;
        }

        let mut v = mesh::Vertex { next: NIL, prev: NIL, an_edge: NIL, s: 0.0, t: 0.0, pq_handle: 0 };
        if self.proj_done {
            let t = y * self.proj_t_mul;
            v.s = x;
            v.t = t;
            if x < self.proj_min[0] {
                self.proj_min[0] = x;
            }
            if x > self.proj_max[0] {
                self.proj_max[0] = x;
            }
            if t < self.proj_min[1] {
                self.proj_min[1] = t;
            }
            if t > self.proj_max[1] {
                self.proj_max[1] = t;
            }
        }

        // The new vertex becomes the origin of the contour's closing edge
        let m = &mut self.core.m;
        self.last_edge = if self.last_edge == NIL { m.contour_start(v, p, data) } else { m.contour_append(self.last_edge, v, p, data) };
    }

    pub fn end_contour(&mut self) {
        match self.state {
            State::InContour => {}
            State::InPolygon => self.core.errors.push(Error::MissingBeginContour),
            State::Dormant => {
                self.core.errors.push(Error::MissingBeginPolygon);
                self.start_polygon();
                self.core.errors.push(Error::MissingBeginContour);
            }
        }
        self.close_contour_check();
        self.state = State::InPolygon;
    }

    /// Tessellate the polygon and deliver the result to `handler`.
    pub fn end_polygon<H: Handler<D>>(&mut self, handler: &mut H) {
        self.core.want_log = !self.boundary_only && !self.edge_flags;
        if self.sweep(handler) {
            if self.boundary_only {
                self.emit_boundary(handler);
            } else if self.edge_flags {
                self.core.build_faces();
                render::tessellate_interior(&mut self.core.m);
                render::render_mesh(&self.core.m, handler);
            } else {
                self.emit_triangles(&mut render::ViaHandler(handler));
            }
        }
        self.release();
    }

    /// Close the polygon and run the sweep, delivering errors and combine
    /// requests to `handler`. Returns true if there is output to emit. The
    /// caller emits it and then calls `release`.
    fn sweep<H: Handler<D>>(&mut self, handler: &mut H) -> bool {
        match self.state {
            State::InPolygon => {}
            State::InContour => self.core.errors.push(Error::MissingEndContour),
            State::Dormant => {
                self.core.errors.push(Error::MissingBeginPolygon);
                self.start_polygon();
            }
        }
        self.state = State::Dormant;
        self.close_contour_check();

        if !self.has_nan {
            // Equal input coordinates are the only way to get equal
            // projected ones when the projection just drops z, which is
            // the case for 2D input with the normal along Z. Any other
            // projection can bring distinct vertices together
            let plain_2d = !self.has_nonzero_z && self.normal[0] == 0.0 && self.normal[1] == 0.0;
            let clean_input = plain_2d && !self.maybe_degenerate && self.core.errors.is_empty();

            self.project_polygon();
            self.core.compute_interior(clean_input, false, handler);
        } else {
            self.core.logging = false;
        }

        for err in self.core.errors.drain(..) {
            handler.error(err);
        }
        !self.has_nan && !self.core.no_emit
    }

    /// Emit the inside regions of the swept mesh as triangles. Leaves the
    /// mesh as the sweep left it, so `emit_boundary` can follow.
    fn emit_triangles<S: render::Sink<D>>(&mut self, handler: &mut S) {
        if self.core.logging {
            render::render_logs(&self.core.m, &mut self.scratch, &self.core.log, &self.core.closed, handler);
            return;
        }
        let rule = self.core.rule;
        if !render::render_loops(&mut self.core.m, &mut self.scratch, |n| rule.is_inside(n), handler) {
            self.core.build_faces();
            render::render_monotone_direct(&self.core.m, &mut self.scratch, handler);
        }
    }

    /// Emit the boundary of the inside regions of the swept mesh as line
    /// loops. This strips the mesh down to its boundary edges, so nothing
    /// else can be emitted afterwards.
    fn emit_boundary<H: Handler<D>>(&mut self, handler: &mut H) {
        if self.core.m.faceless {
            self.core.build_faces();
        }
        render::set_winding_number(&mut self.core.m, 1, true);
        render::render_boundary(&self.core.m, handler);
    }

    /// Let go of the polygon: drop the caller's values now instead of at
    /// the next `begin_polygon`.
    fn release(&mut self) {
        self.core.m.data.clear();
        self.last_edge = NIL;
    }

    /// Normal of the polygon, estimated from its vertices.
    fn compute_normal(&self) -> [f64; 3] {
        let m = &self.core.m;
        let first = m.v[V_HEAD as usize].next;
        let mut min_val = m.xyz[first as usize];
        let mut max_val = min_val;
        let mut min_vert = [first; 3];
        let mut max_vert = [first; 3];

        let mut vi = first;
        while vi != V_HEAD {
            let v = &m.v[vi as usize];
            let c = m.xyz[vi as usize];
            for i in 0..3 {
                if c[i] < min_val[i] {
                    min_val[i] = c[i];
                    min_vert[i] = vi;
                }
                if c[i] > max_val[i] {
                    max_val[i] = c[i];
                    max_vert[i] = vi;
                }
            }
            vi = v.next;
        }

        // Find two vertices separated by at least 1/sqrt(3) of the maximum
        // distance between any two vertices
        let mut axis = 0;
        let mut best = max_val[0] - min_val[0];
        if max_val[1] - min_val[1] > best {
            axis = 1;
            best = max_val[1] - min_val[1];
        }
        if max_val[2] - min_val[2] > best {
            axis = 2;
        }
        if min_val[axis] >= max_val[axis] {
            // All vertices are the same -- normal doesn't matter
            return [0.0, 0.0, 1.0];
        }

        // Find the third vertex that maximizes triangle area (the length of
        // the cross product is twice the triangle area)
        let v1 = m.xyz[min_vert[axis] as usize];
        let v2 = m.xyz[max_vert[axis] as usize];
        let (d1x, d1y, d1z) = (v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]);
        let mut max_len2 = 0.0;
        let mut norm = [0.0; 3];

        let mut vi = first;
        while vi != V_HEAD {
            let v = &m.v[vi as usize];
            let p = m.xyz[vi as usize];
            let (d2x, d2y, d2z) = (p[0] - v2[0], p[1] - v2[1], p[2] - v2[2]);
            let tnx = d1y * d2z - d1z * d2y;
            let tny = d1z * d2x - d1x * d2z;
            let tnz = d1x * d2y - d1y * d2x;
            let len2 = tnx * tnx + tny * tny + tnz * tnz;
            if len2 > max_len2 {
                max_len2 = len2;
                norm = [tnx, tny, tnz];
            }
            vi = v.next;
        }

        if max_len2 <= 0.0 {
            // All points collinear -- pick any perpendicular
            norm = [0.0; 3];
            if d1y.abs() > d1x.abs() {
                norm[if d1z.abs() > d1y.abs() { 2 } else { 1 }] = 1.0;
            } else {
                norm[if d1z.abs() > d1x.abs() { 2 } else { 0 }] = 1.0;
            }
        }
        norm
    }

    /// With a computed normal the contours might have come out clockwise
    /// overall. If the signed area is negative, flip t. Returns true if it
    /// flipped.
    fn check_orientation(&mut self) -> bool {
        let m = &mut self.core.m;
        let mut area = 0.0;
        let mut f = m.f[F_HEAD as usize].next;
        while f != F_HEAD {
            let start = m.f[f as usize].an_edge;
            if m.e[start as usize].winding > 0 {
                let mut e = start;
                loop {
                    let (o, d) = (&m.v[m.org(e) as usize], &m.v[m.dst(e) as usize]);
                    area += (o.s - d.s) * (o.t + d.t);
                    e = m.lnext(e);
                    if e == start {
                        break;
                    }
                }
            }
            f = m.f[f as usize].next;
        }

        if area < 0.0 {
            let mut vi = m.v[V_HEAD as usize].next;
            while vi != V_HEAD {
                let v = &mut m.v[vi as usize];
                v.t = -v.t;
                vi = v.next;
            }
            return true;
        }
        false
    }

    /// Set every vertex's (s, t) with `project`. Returns the bounds as
    /// [min_s, max_s, min_t, max_t].
    fn project_vertices(&mut self, project: impl Fn(&[f64; 3]) -> (f64, f64)) -> [f64; 4] {
        let m = &mut self.core.m;
        // With no vertices at all this is the list head, at the origin
        let mut vi = m.v[V_HEAD as usize].next;
        let (s, t) = project(&m.xyz[vi as usize]);
        let v = &mut m.v[vi as usize];
        v.s = s;
        v.t = t;
        let (mut min_s, mut max_s, mut min_t, mut max_t) = (s, s, t, t);
        vi = v.next;
        while vi != V_HEAD {
            let (s, t) = project(&m.xyz[vi as usize]);
            let v = &mut m.v[vi as usize];
            v.s = s;
            v.t = t;
            if s < min_s {
                min_s = s;
            } else if s > max_s {
                max_s = s;
            }
            if t < min_t {
                min_t = t;
            } else if t > max_t {
                max_t = t;
            }
            vi = v.next;
        }
        [min_s, max_s, min_t, max_t]
    }

    /// Record the bounds of the projected vertices. When the normal was
    /// computed, first make the contours counter-clockwise overall, which
    /// may negate every t.
    fn set_bounds(&mut self, [min_s, max_s, min_t, max_t]: [f64; 4], normal_was_computed: bool) {
        self.core.bmin[0] = min_s;
        self.core.bmax[0] = max_s;
        if normal_was_computed && self.check_orientation() {
            self.core.bmin[1] = -max_t;
            self.core.bmax[1] = -min_t;
        } else {
            self.core.bmin[1] = min_t;
            self.core.bmax[1] = max_t;
        }
    }

    /// Project the vertices onto the sweep plane and record their bounds.
    fn project_polygon(&mut self) {
        let [nx, ny, nz] = self.normal;

        if self.proj_done {
            self.core.bmin = self.proj_min;
            self.core.bmax = self.proj_max;
            return;
        }

        // 2D input with the normal along Z (given or to be computed): s is
        // x and t is +-y
        if !self.has_nonzero_z && nx == 0.0 && ny == 0.0 {
            let (t_mul, computed) = if nz != 0.0 {
                (if nz > 0.0 { 1.0 } else { -1.0 }, false)
            } else {
                let norm = self.compute_normal();
                (if norm[2] > 0.0 { 1.0 } else { -1.0 }, true)
            };
            let bounds = self.project_vertices(|p| (p[0], p[1] * t_mul));
            self.set_bounds(bounds, computed);
            return;
        }

        // General case
        let mut computed = false;
        let mut norm = [nx, ny, nz];
        if nx == 0.0 && ny == 0.0 && nz == 0.0 {
            norm = self.compute_normal();
            computed = true;
        }

        let mut axis = 0;
        if norm[1].abs() > norm[0].abs() {
            axis = 1;
        }
        if norm[2].abs() > norm[axis].abs() {
            axis = 2;
        }

        // Project perpendicular to a coordinate axis -- better numerically
        let mut s_unit = [0.0; 3];
        let mut t_unit = [0.0; 3];
        s_unit[(axis + 1) % 3] = 1.0;
        t_unit[(axis + 2) % 3] = if norm[axis] > 0.0 { 1.0 } else { -1.0 };

        let bounds = self.project_vertices(|p| (p[0] * s_unit[0] + p[1] * s_unit[1] + p[2] * s_unit[2], p[0] * t_unit[0] + p[1] * t_unit[1] + p[2] * t_unit[2]));
        self.set_bounds(bounds, computed);
    }
}

/// The boundary of a filled region as closed loops, produced by
/// [`Tessellator::outline`].
///
/// Outer boundaries run counter-clockwise and the boundaries of holes
/// clockwise, so the filled side is always on the left. A loop does not
/// repeat its first point at the end.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outline {
    /// Indices into the `points` filled by the same call, loop after loop.
    pub indices: Vec<u32>,
    /// For each loop, the position in `indices` just past its last index.
    pub ends: Vec<u32>,
}

impl Outline {
    /// The loops, each as a slice of indices.
    pub fn loops(&self) -> impl Iterator<Item = &[u32]> {
        let mut first = 0;
        self.ends.iter().map(move |&end| {
            let range = first..end as usize;
            first = end as usize;
            &self.indices[range]
        })
    }

    /// Empty the outline, keeping its memory.
    pub fn clear(&mut self) {
        self.indices.clear();
        self.ends.clear();
    }
}

/// The handler behind `triangulate` and `outline`: vertices are indices
/// into `points`. Triangles go to `indices` and line loops to `outline`.
struct Indexed<'a> {
    points: &'a mut Vec<[f64; 2]>,
    indices: Option<&'a mut Vec<u32>>,
    outline: Option<&'a mut Outline>,
    /// The group being received is a line loop.
    in_loop: bool,
    error: Option<Error>,
}

impl Handler<u32> for Indexed<'_> {
    fn begin(&mut self, primitive: Primitive) {
        self.in_loop = primitive == Primitive::LineLoop;
    }

    #[inline]
    fn vertex(&mut self, index: &u32) {
        let target = if self.in_loop { self.outline.as_mut().map(|o| &mut o.indices) } else { self.indices.as_deref_mut() };
        if let Some(target) = target {
            target.push(*index);
        }
    }

    fn end(&mut self) {
        if self.in_loop {
            if let Some(outline) = self.outline.as_mut() {
                outline.ends.push(outline.indices.len() as u32);
            }
        }
    }

    fn combine(&mut self, coords: [f64; 3], _sources: [Option<&u32>; 4], _weights: [f64; 4]) -> Option<u32> {
        self.points.push([coords[0], coords[1]]);
        Some(self.points.len() as u32 - 1)
    }

    fn error(&mut self, error: Error) {
        self.error.get_or_insert(error);
    }
}

impl render::Sink<u32> for Indexed<'_> {
    fn begin(&mut self) {}

    /// The output index itself, or NIL for a vertex with none.
    #[inline(always)]
    fn token(&mut self, _vertex: u32, data: Option<&u32>) -> u32 {
        data.copied().unwrap_or(NIL)
    }

    #[inline(always)]
    fn triangle(&mut self, _data: &[Option<u32>], a: u32, b: u32, c: u32) {
        if let Some(indices) = self.indices.as_deref_mut() {
            if a != NIL && b != NIL && c != NIL {
                indices.extend_from_slice(&[a, b, c]);
            }
        }
    }

    fn end(&mut self) {}
}

impl Tessellator<u32> {
    /// Triangulate a set of 2D contours into an indexed triangle list. This
    /// is the whole job for the usual case, with no [`Handler`] to write.
    ///
    /// `points` and `indices` are cleared and filled. `points` receives
    /// every input point, contour after contour, followed by a point for
    /// each place where edges cross. Every three `indices` are one
    /// counter-clockwise triangle of those points. Passing the same vectors
    /// (and using the same tessellator) again reuses their memory.
    ///
    /// The winding rule is the one set with
    /// [`set_winding_rule`](Self::set_winding_rule). The normal, boundary
    /// and edge-flag settings do not apply here and are left as they were.
    ///
    /// An `Err` reports the first problem with the coordinates. After
    /// [`Error::NotANumber`] there is no output. After
    /// [`Error::CoordTooLarge`] the output comes from the clamped
    /// coordinates, while `points` holds the coordinates as given.
    ///
    /// ```
    /// use libtess::{Tessellator, WindingRule};
    ///
    /// // A square with a square hole
    /// let contours = [
    ///     vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
    ///     vec![[1.0, 1.0], [1.0, 3.0], [3.0, 3.0], [3.0, 1.0]],
    /// ];
    /// let (mut points, mut indices) = (Vec::new(), Vec::new());
    ///
    /// let mut tess = Tessellator::new();
    /// tess.set_winding_rule(WindingRule::NonZero);
    /// tess.triangulate(&contours, &mut points, &mut indices).unwrap();
    ///
    /// assert_eq!(indices.len(), 8 * 3);
    /// ```
    pub fn triangulate<C: AsRef<[[f64; 2]]>>(&mut self, contours: &[C], points: &mut Vec<[f64; 2]>, indices: &mut Vec<u32>) -> Result<(), Error> {
        self.run_indexed(contours, points, Some(indices), None)
    }

    /// The boundary of the region the contours fill under the current
    /// winding rule: overlapping contours are merged and crossings
    /// resolved, leaving loops that do not cross. With
    /// [`WindingRule::NonZero`] this is the union of the contours.
    ///
    /// `points` is filled as by [`triangulate`](Self::triangulate), and
    /// `outline` is cleared and filled with loops of indices into it.
    /// Errors are reported the same way.
    ///
    /// ```
    /// use libtess::{Outline, Tessellator, WindingRule};
    ///
    /// // Two overlapping squares
    /// let contours = [
    ///     vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
    ///     vec![[2.0, 2.0], [6.0, 2.0], [6.0, 6.0], [2.0, 6.0]],
    /// ];
    /// let (mut points, mut outline) = (Vec::new(), Outline::default());
    ///
    /// let mut tess = Tessellator::new();
    /// tess.set_winding_rule(WindingRule::NonZero);
    /// tess.outline(&contours, &mut points, &mut outline).unwrap();
    ///
    /// // One loop of eight corners, two of them where the squares cross
    /// assert_eq!(outline.loops().count(), 1);
    /// assert_eq!(outline.indices.len(), 8);
    /// assert_eq!(points.len(), 10);
    /// ```
    ///
    /// # Removing overlaps
    ///
    /// Triangulating the loops gives triangles that use only the outline's
    /// corners, where [`triangulate`](Self::triangulate) on the original
    /// contours keeps every crossing point as a vertex. Continuing the
    /// example:
    ///
    /// ```
    /// # use libtess::{Outline, Tessellator, WindingRule};
    /// # let contours = [
    /// #     vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
    /// #     vec![[2.0, 2.0], [6.0, 2.0], [6.0, 6.0], [2.0, 6.0]],
    /// # ];
    /// # let (mut points, mut outline) = (Vec::new(), Outline::default());
    /// # let mut tess = Tessellator::new();
    /// # tess.set_winding_rule(WindingRule::NonZero);
    /// # tess.outline(&contours, &mut points, &mut outline).unwrap();
    /// let loops: Vec<Vec<[f64; 2]>> = outline
    ///     .loops()
    ///     .map(|l| l.iter().map(|&i| points[i as usize]).collect())
    ///     .collect();
    /// let mut indices = Vec::new();
    /// tess.triangulate(&loops, &mut points, &mut indices).unwrap();
    ///
    /// // 6 triangles on 8 points; the original contours give 10 triangles
    /// assert_eq!((points.len(), indices.len()), (8, 6 * 3));
    /// ```
    ///
    /// The loops are oriented, so the odd, non-zero and positive rules all
    /// fill them correctly. After the other two rules, switch to one of
    /// these before triangulating.
    pub fn outline<C: AsRef<[[f64; 2]]>>(&mut self, contours: &[C], points: &mut Vec<[f64; 2]>, outline: &mut Outline) -> Result<(), Error> {
        self.run_indexed(contours, points, None, Some(outline))
    }

    /// Build the mesh for 2D contours straight from the slices, one pass
    /// over the points, with the vertices already queued for the sweep.
    /// `count` is the total number of points.
    ///
    /// Returns None if the input needs something only the general path
    /// does: reporting an error or clamping a coordinate. The caller then
    /// starts again through `begin_polygon`. Otherwise returns whether the
    /// input is clean: no two consecutive points of a contour equal.
    fn build_direct<C: AsRef<[[f64; 2]]>>(&mut self, contours: &[C], count: usize, points: &mut Vec<[f64; 2]>) -> Option<bool> {
        #[cfg(test)]
        if !self.direct {
            return None;
        }
        if self.state != State::Dormant || !self.core.errors.is_empty() {
            return None;
        }
        let core = &mut self.core;
        // Everything sized once, so that a new tessellator does not grow
        // its arrays step by step
        core.m.reset_with_room(count, contours.len());
        core.pq.reset();
        core.pq.keys_mut().reserve(count);
        if core.want_log {
            core.log.clear();
            core.log.reserve(count + count / 2 + 8);
        }
        let mut bounds = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
        let mut in_range = true;
        let mut repeated = false;
        for contour in contours {
            let contour = contour.as_ref();
            let base = points.len() as u32;
            points.extend_from_slice(contour);
            if contour.len() < 3 {
                // Encloses nothing. The general path adds it to the mesh
                // and then removes it again before the sweep, so it only
                // has to be checked
                in_range &= contour.iter().flatten().all(|c| c.abs() <= MAX_COORD);
                continue;
            }
            let flags = core.m.contour_from_slice(contour, MAX_COORD, |i| base + i, pq::SORTED, core.pq.keys_mut(), &mut bounds);
            in_range &= flags.0;
            repeated |= flags.1;
        }
        if !in_range {
            return None;
        }

        let [min_s, max_s, min_t, max_t] = bounds;
        core.pq.set_range(min_s, max_s);
        core.bmin = [min_s, min_t];
        core.bmax = [max_s, max_t];
        core.no_emit = false;
        self.has_nan = false;
        Some(!repeated)
    }

    /// Sweep 2D contours and fill whichever output is asked for.
    fn run_indexed<C: AsRef<[[f64; 2]]>>(&mut self, contours: &[C], points: &mut Vec<[f64; 2]>, mut indices: Option<&mut Vec<u32>>, mut outline: Option<&mut Outline>) -> Result<(), Error> {
        let count: usize = contours.iter().map(|c| c.as_ref().len()).sum();
        // Points are numbered in 32 bits, with the top value kept free
        assert!(count < NIL as usize, "libtess: the polygon is too large");
        points.clear();
        points.reserve(count);
        if let Some(indices) = indices.as_deref_mut() {
            indices.clear();
            indices.reserve(count * 3);
        }
        if let Some(outline) = outline.as_deref_mut() {
            outline.clear();
            outline.indices.reserve(count);
        }

        // 2D input: use the plane directly, and put the caller's normal
        // back afterwards
        let saved = (self.normal, self.proj_t_mul);
        self.set_normal(0.0, 0.0, 1.0);

        self.core.want_log = indices.is_some();
        let direct = self.build_direct(contours, count, points);
        if direct.is_none() {
            points.clear();
            self.begin_polygon();
            for contour in contours {
                self.begin_contour();
                for p in contour.as_ref() {
                    let index = points.len() as u32;
                    points.push(*p);
                    self.vertex([p[0], p[1], 0.0], index);
                }
                self.end_contour();
            }
        }

        let (want_triangles, want_outline) = (indices.is_some(), outline.is_some());
        let mut out = Indexed { points, indices, outline, in_loop: false, error: None };
        let swept = if let Some(clean_input) = direct {
            self.core.compute_interior(clean_input, true, &mut out);
            for err in self.core.errors.drain(..) {
                out.error(err);
            }
            !self.core.no_emit
        } else {
            self.sweep(&mut out)
        };
        if swept {
            if want_triangles {
                self.emit_triangles(&mut out);
            }
            if want_outline {
                self.emit_boundary(&mut out);
            }
        }
        self.release();

        (self.normal, self.proj_t_mul) = saved;
        match out.error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything a handler is told, in order.
    #[derive(Clone, Debug, PartialEq)]
    enum Event {
        Begin(Primitive),
        Vertex(u32),
        End,
        EdgeFlag(bool),
        Error(Error),
        Combine([u64; 3], [Option<u32>; 4], [u64; 4]),
    }

    struct Record {
        events: Vec<Event>,
        combine: bool,
        next_id: u32,
    }

    impl Handler<u32> for Record {
        fn begin(&mut self, primitive: Primitive) {
            self.events.push(Event::Begin(primitive));
        }
        fn vertex(&mut self, data: &u32) {
            self.events.push(Event::Vertex(*data));
        }
        fn end(&mut self) {
            self.events.push(Event::End);
        }
        fn combine(&mut self, coords: [f64; 3], data: [Option<&u32>; 4], weights: [f64; 4]) -> Option<u32> {
            self.events.push(Event::Combine(coords.map(f64::to_bits), data.map(|d| d.copied()), weights.map(f64::to_bits)));
            if !self.combine {
                return None;
            }
            self.next_id += 1;
            Some(self.next_id)
        }
        fn edge_flag(&mut self, boundary: bool) {
            self.events.push(Event::EdgeFlag(boundary));
        }
        fn error(&mut self, error: Error) {
            self.events.push(Event::Error(error));
        }
    }

    /// One input from the corpus with the settings it was recorded under.
    struct Case<'a> {
        name: &'a str,
        rule: WindingRule,
        boundary: bool,
        flags: bool,
        combine: bool,
        normal: [f64; 3],
        contours: Vec<Vec<[f64; 3]>>,
    }

    impl Case<'_> {
        /// The contours as 2D points, if every z is zero.
        fn flat(&self) -> Option<Vec<Vec<[f64; 2]>>> {
            let flat = self.contours.iter().flatten().all(|p| p[2] == 0.0);
            flat.then(|| self.contours.iter().map(|c| c.iter().map(|p| [p[0], p[1]]).collect()).collect())
        }
    }

    const RULES: [WindingRule; 5] = [WindingRule::Odd, WindingRule::NonZero, WindingRule::Positive, WindingRule::Negative, WindingRule::AbsGeqTwo];

    /// The corpus the identity test uses, or None (with a note) in the
    /// published package, which does not include it. In a checkout a
    /// missing corpus is a failure.
    fn corpus() -> Option<String> {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures.txt")).ok();
        if text.is_none() {
            // The published package has no tests directory at all. In a
            // checkout it is there, and the corpus just has not been made
            let checkout = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests")).is_dir();
            assert!(!checkout, "tests/fixtures.txt is missing; generate it with node tests/gen-fixtures.mjs <path to libtess-ts>");
            eprintln!("no corpus in this package, so this test checks nothing");
        }
        text
    }

    fn cases(text: &str) -> Vec<Case<'_>> {
        let bits = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
        let point = |s: &str| {
            let mut it = s.split(',').map(bits);
            [it.next().unwrap(), it.next().unwrap(), it.next().unwrap()]
        };
        let mut all = Vec::new();
        let mut header: Vec<&str> = Vec::new();
        let mut contours = Vec::new();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("CASE ") {
                header = rest.split(' ').collect();
                contours = Vec::new();
            } else if let Some(rest) = line.strip_prefix("C ") {
                contours.push(rest.split(' ').filter(|s| !s.is_empty()).map(point).collect());
            } else if line.starts_with("OUT") {
                all.push(Case {
                    name: header[0],
                    rule: RULES[header[1].parse::<usize>().unwrap()],
                    boundary: header[2] == "1",
                    flags: header[3] == "1",
                    combine: header[4] == "1",
                    normal: point(header[5]),
                    contours: std::mem::take(&mut contours),
                });
            }
        }
        all
    }

    /// Each distinct 2D geometry in the corpus, once. (The same geometry
    /// is recorded once per setting.)
    fn flat_geometries<'a>(cases: &'a [Case<'a>]) -> Vec<(&'a str, Vec<Vec<[f64; 2]>>)> {
        let mut seen = std::collections::HashSet::new();
        cases.iter().filter(|c| seen.insert(c.name)).filter_map(|c| Some((c.name, c.flat()?))).collect()
    }

    /// Triangles as a sorted list, each turned so its smallest index comes
    /// first. Two runs that produce the same triangles in a different
    /// order, or starting at a different corner, compare equal.
    fn canonical(indices: &[u32]) -> Vec<[u32; 3]> {
        let mut triangles: Vec<[u32; 3]> = indices
            .chunks_exact(3)
            .map(|t| {
                let first = (0..3).min_by_key(|&i| t[i]).unwrap();
                [t[first], t[(first + 1) % 3], t[(first + 2) % 3]]
            })
            .collect();
        triangles.sort();
        triangles
    }

    /// The shortcuts in the sweep must be pure shortcuts: with them switched
    /// off, every input in the corpus has to produce the same calls to the
    /// handler, in the same order, with the same arguments. The face
    /// records are checked here too, through the handler interface and
    /// with 3D input: without them the triangles have to be the same ones
    /// (they come in a different order) and every other call identical.
    #[test]
    fn shortcuts_change_nothing() {
        let Some(text) = corpus() else { return };
        let cases = cases(&text);

        let mut with: Tessellator<u32> = Tessellator::new();
        let mut without: Tessellator<u32> = Tessellator::new();
        without.core.shortcuts = false;
        let mut walked: Tessellator<u32> = Tessellator::new();
        walked.core.use_log = false;

        for case in &cases {
            let run = |tess: &mut Tessellator<u32>| {
                tess.set_winding_rule(case.rule);
                tess.set_boundary_only(case.boundary);
                tess.set_edge_flags(case.flags);
                tess.set_normal(case.normal[0], case.normal[1], case.normal[2]);
                let mut id = 0;
                tess.begin_polygon();
                for c in &case.contours {
                    tess.begin_contour();
                    for p in c {
                        tess.vertex(*p, id);
                        id += 1;
                    }
                    tess.end_contour();
                }
                let mut record = Record { events: Vec::new(), combine: case.combine, next_id: id };
                tess.end_polygon(&mut record);
                record.events
            };
            let what = format!("{} ({:?}, boundary {}, flags {}, combine {})", case.name, case.rule, case.boundary, case.flags, case.combine);
            let a = run(&mut with);
            assert!(a == run(&mut without), "{} differs with the shortcuts off", what);

            // Vertices apart from everything else
            let split = |events: Vec<Event>| {
                let vertices: Vec<u32> = events.iter().filter_map(|e| if let Event::Vertex(v) = e { Some(*v) } else { None }).collect();
                let rest: Vec<Event> = events.into_iter().filter(|e| !matches!(e, Event::Vertex(_))).collect();
                (vertices, rest)
            };
            let ((va, ra), (vc, rc)) = (split(a), split(run(&mut walked)));
            assert!(ra == rc, "{} makes different calls without face records", what);
            if case.boundary || case.flags {
                assert!(va == vc, "{} differs without face records", what);
            } else {
                assert!(va.len() == vc.len() && canonical(&va) == canonical(&vc), "{} gives different triangles without face records", what);
            }
        }
        assert!(cases.len() > 1000, "only {} cases found", cases.len());
    }

    /// `triangulate` and `outline` build the mesh straight from the
    /// slices. Sent through `vertex` calls instead, every 2D input in the
    /// corpus has to give exactly the same output.
    #[test]
    fn direct_build_changes_nothing() {
        let Some(text) = corpus() else { return };
        let cases = cases(&text);
        let geometries = flat_geometries(&cases);

        let mut direct: Tessellator<u32> = Tessellator::new();
        let mut stepwise: Tessellator<u32> = Tessellator::new();
        stepwise.direct = false;

        let mut repeats = 0;
        for (name, contours) in &geometries {
            repeats += contours.iter().any(|c| c.len() > 1 && c.first() == c.last()) as usize;
            for rule in RULES {
                let run = |tess: &mut Tessellator<u32>| {
                    tess.set_winding_rule(rule);
                    let (mut points, mut indices, mut outline) = (Vec::new(), Vec::new(), Outline::default());
                    let a = tess.triangulate(contours, &mut points, &mut indices);
                    let mut line_points = Vec::new();
                    let b = tess.outline(contours, &mut line_points, &mut outline);
                    let bits = |ps: Vec<[f64; 2]>| ps.into_iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>();
                    (a, bits(points), indices, b, bits(line_points), outline)
                };
                assert!(run(&mut direct) == run(&mut stepwise), "{} with {:?} differs when built directly", name, rule);
            }
        }
        assert!(geometries.len() > 200, "only {} cases found", geometries.len());
        assert!(repeats > 10, "only {} cases repeat a contour's first point", repeats);
    }

    /// Triangulate with face records and by walking the mesh, and require
    /// the same triangles. Returns whether the records were usable.
    fn same_with_and_without_records(with: &mut Tessellator<u32>, without: &mut Tessellator<u32>, contours: &[Vec<[f64; 2]>], rule: WindingRule, what: &str) -> bool {
        let run = |tess: &mut Tessellator<u32>| {
            tess.set_winding_rule(rule);
            let (mut points, mut indices) = (Vec::new(), Vec::new());
            let result = tess.triangulate(contours, &mut points, &mut indices);
            (result, points.len(), canonical(&indices), indices.len())
        };
        let (a, b) = (run(with), run(without));
        assert!(!without.core.logging);
        assert!(a == b, "{} with {:?}: face records give different triangles", what, rule);
        with.core.logging
    }

    /// A pair of tessellators, the second with face records switched off.
    fn record_pair() -> (Tessellator<u32>, Tessellator<u32>) {
        let mut without: Tessellator<u32> = Tessellator::new();
        without.core.use_log = false;
        (Tessellator::new(), without)
    }

    /// A source of numbers in [0, 1), the same every run.
    fn random_from(mut seed: u64) -> impl FnMut() -> f64 {
        move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// The sweep's face records are a shortcut for the output stage. With
    /// them switched off the triangles have to be the same, for every 2D
    /// input in the corpus and under every winding rule.
    #[test]
    fn face_records_change_nothing() {
        let Some(text) = corpus() else { return };
        let cases = cases(&text);
        let (mut with, mut without) = record_pair();
        let (mut runs, mut usable) = (0, 0);
        for (name, contours) in &flat_geometries(&cases) {
            for rule in RULES {
                runs += 1;
                usable += same_with_and_without_records(&mut with, &mut without, contours, rule, name) as usize;
            }
        }
        assert!(runs > 1000, "only {} runs", runs);
        // Much of the corpus has coincident points on purpose
        assert!(usable > 100, "records usable in only {} of {} runs", usable, runs);
    }

    /// The same check on generated polygons with no crossings, where the
    /// records are expected to be usable every time: rings whose radius
    /// wanders, alone, nested as holes, and side by side.
    #[test]
    fn face_records_match_on_clean_polygons() {
        let mut random = random_from(12345);
        let mut ring = |n: usize, cx: f64, cy: f64, radius: f64, wobble: f64, reverse: bool| -> Vec<[f64; 2]> {
            let phase = random();
            let mut points: Vec<[f64; 2]> = (0..n)
                .map(|i| {
                    let a = (i as f64 + phase) / n as f64 * std::f64::consts::TAU;
                    let r = radius * (1.0 - wobble * random());
                    [cx + a.cos() * r, cy + a.sin() * r]
                })
                .collect();
            if reverse {
                points.reverse();
            }
            points
        };

        let (mut with, mut without) = record_pair();
        for round in 0..300 {
            // Enough corners that no ring cuts inside the next one in
            let n = 8 + round % 97;
            let mut contours = vec![ring(n, 0.0, 0.0, 100.0, 0.5, round % 2 == 1)];
            if round % 3 > 0 {
                // A hole, well inside the outer ring's smallest radius
                contours.push(ring(8 + round % 31, 3.0, -2.0, 40.0, 0.6, round % 2 == 0));
            }
            if round % 3 == 2 {
                // An island in the hole, and a second shape to the side
                contours.push(ring(3 + round % 17, 2.0, -1.0, 12.0, 0.5, round % 2 == 1));
                contours.push(ring(3 + round % 53, 230.0, 20.0, 100.0, 0.7, false));
            }
            for rule in [WindingRule::Odd, WindingRule::NonZero] {
                let ok = same_with_and_without_records(&mut with, &mut without, &contours, rule, &format!("round {}", round));
                assert!(ok, "round {} {:?}: records stopped at sweep.rs:{}", round, rule, with.core.log_stop);
            }
        }
    }

    /// And on closed paths through random points, which cross themselves
    /// many times. Records survive an ordinary crossing, so most of these
    /// are triangulated from them.
    #[test]
    fn face_records_match_on_crossing_paths() {
        let mut random = random_from(99);
        let (mut with, mut without) = record_pair();
        let (mut runs, mut usable) = (0, 0);
        for round in 0..400 {
            let n = 4 + round % 60;
            let mut contours = vec![(0..n).map(|_| [random() * 1000.0, random() * 1000.0]).collect::<Vec<_>>()];
            if round % 4 == 3 {
                contours.push((0..5 + round % 9).map(|_| [random() * 1000.0, random() * 1000.0]).collect());
            }
            for rule in [WindingRule::Odd, WindingRule::NonZero, WindingRule::Positive, WindingRule::AbsGeqTwo] {
                runs += 1;
                usable += same_with_and_without_records(&mut with, &mut without, &contours, rule, &format!("round {}", round)) as usize;
            }
        }
        assert!(usable * 2 > runs, "records usable in only {} of {} runs", usable, runs);
    }

    /// And on the inputs most likely to trip them up: shapes on a whole
    /// number grid, full of collinear runs and vertical edges, placed so
    /// that they share edges and corners or overlap, and crossed by a
    /// diagonal whose crossings land exactly on grid points. Here the
    /// records are often abandoned part way; the triangles have to agree
    /// either way.
    #[test]
    fn face_records_match_on_grid_shapes() {
        let mut random = random_from(7);
        // A column chart: flat base, one grid point per unit along the
        // top, heights 1..=4. Equal neighbours make collinear runs
        let mut chart = |x0: i32, y0: i32, columns: i32, flip: bool| -> Vec<[f64; 2]> {
            let sign = if flip { -1 } else { 1 };
            let mut points = vec![[x0 as f64, y0 as f64]];
            points.extend((0..=columns).map(|i| [(x0 + i) as f64, y0 as f64]).skip(1));
            for i in (0..=columns).rev() {
                let height = 1 + (random() * 4.0) as i32;
                points.push([(x0 + i) as f64, (y0 + sign * height) as f64]);
            }
            if flip {
                points.reverse();
            }
            points
        };

        let (mut with, mut without) = record_pair();
        let (mut runs, mut usable) = (0, 0);
        for round in 0..300 {
            let columns = 2 + round % 9;
            let mut contours = vec![chart(0, 0, columns, false)];
            match round % 5 {
                // Mirrored below: the whole base is shared
                1 => contours.push(chart(0, 0, columns, true)),
                // To the right: one corner, or part of a side, is shared
                2 => contours.push(chart(columns, 0, 3, false)),
                // Shifted: overlapping, with edges crossing on grid lines
                3 => contours.push(chart(1, 1, columns, false)),
                // A diagonal sliver through the grid points
                4 => contours.push(vec![[0.0, 0.0], [columns as f64, columns as f64], [columns as f64, columns as f64 - 1.0]]),
                _ => {}
            }
            for rule in [WindingRule::Odd, WindingRule::NonZero, WindingRule::AbsGeqTwo] {
                runs += 1;
                usable += same_with_and_without_records(&mut with, &mut without, &contours, rule, &format!("round {}", round)) as usize;
            }
        }
        // The lone charts at least are clean
        assert!(usable * 6 > runs, "records usable in only {} of {} runs", usable, runs);
    }
}
