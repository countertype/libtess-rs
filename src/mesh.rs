//! Half-edge mesh.
//!
//! Every object lives in a `Vec` and is referred to by index. Half-edges are
//! allocated in pairs, so the opposite half-edge is always `e ^ 1`. Nothing
//! is freed while a polygon is being processed: a deleted vertex, edge or
//! face is unlinked but keeps its contents, and the whole mesh is cleared
//! when the next polygon begins.
//!
//! Faces are only labels on the edge loops. The sweep does not need them
//! to make any decision, and keeping them current is expensive (joining or
//! splitting two loops means relabeling one of them edge by edge), so the
//! sweep runs with `faceless` set and records the winding number of each
//! region on an edge instead. Triangle output never builds faces: it works
//! from the sweep's own record of each inside face where there is one
//! (`render::render_logs`), and otherwise reads the winding numbers
//! straight from the loops (`render::render_loops`). The other output
//! modes, which edit the mesh, build faces in one pass after the sweep
//! (`rebuild_faces`).

pub const NIL: u32 = u32::MAX;

/// List heads. They are the first objects created by `Mesh::reset`.
pub const V_HEAD: u32 = 0;
pub const F_HEAD: u32 = 0;
pub const E_HEAD: u32 = 0;

#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub struct HalfEdge {
    pub org: u32,
    pub onext: u32,
    pub lnext: u32,
    pub lface: u32,
    /// Sweep region whose upper edge this is, or NIL.
    pub region: u32,
    pub winding: i32,
    /// Winding number of the plane just left of this half-edge, recorded by
    /// the sweep when the region there was closed, or NO_MARK.
    pub mark: i32,
    /// When `mark` was recorded. The sweep sometimes records a region
    /// before it is really closed and records it again later, so on one
    /// loop the latest mark is the one that counts.
    pub mark_seq: u32,
}

const _: () = assert!(std::mem::size_of::<HalfEdge>() == 32);

pub const NO_MARK: i32 = i32::MIN;
/// `HalfEdge::mark` of an edge that has been deleted.
pub const DEAD: i32 = i32::MIN + 1;

// What the sweep and the output stage read, in 32 bytes (checked below).
// The position as the caller gave it is kept apart, in `Mesh::xyz`: it is
// only needed to project the vertices and to place new ones
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub struct Vertex {
    pub next: u32,
    pub prev: u32,
    pub an_edge: u32,
    pub pq_handle: i32,
    /// Coordinates projected onto the sweep plane.
    pub s: f64,
    pub t: f64,
}

const _: () = assert!(std::mem::size_of::<Vertex>() == 32);

#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub struct Face {
    pub next: u32,
    pub prev: u32,
    pub an_edge: u32,
    pub inside: bool,
}

pub struct Mesh<D> {
    pub e: Vec<HalfEdge>,
    /// The global edge list, parallel to `e`: the next pair after this
    /// half-edge's. The previous pair is `link[sym(e)]`. Kept out of
    /// `HalfEdge` so that one is 32 bytes.
    pub link: Vec<u32>,
    pub v: Vec<Vertex>,
    /// Each vertex's position in space, parallel to `v`.
    pub xyz: Vec<[f64; 3]>,
    pub f: Vec<Face>,
    /// Caller data, parallel to `v`.
    pub data: Vec<Option<D>>,
    /// While true (during the sweep), mesh operations leave the faces
    /// alone. `lface` and the face list are stale until `rebuild_faces`.
    pub faceless: bool,
    /// Counter behind `HalfEdge::mark_seq`.
    mark_count: u32,
    // Scratch for rebuild_faces
    face_winding: Vec<i32>,
    face_stack: Vec<u32>,
}

#[inline(always)]
pub fn sym(e: u32) -> u32 {
    e ^ 1
}

impl<D> Mesh<D> {
    pub fn new() -> Self {
        // Nothing is allocated until the first polygon, which calls
        // `reset` or, if it knows the size, `reset_with_room`
        Mesh { e: Vec::new(), link: Vec::new(), v: Vec::new(), xyz: Vec::new(), f: Vec::new(), data: Vec::new(), faceless: false, mark_count: 0, face_winding: Vec::new(), face_stack: Vec::new() }
    }

    /// Empty the mesh, with room for `vertices` input vertices in
    /// `contours` contours and what the sweep usually adds to them.
    pub fn reset_with_room(&mut self, vertices: usize, contours: usize) {
        // Emptied first, so that making room does not move old contents
        self.v.clear();
        self.xyz.clear();
        self.data.clear();
        self.e.clear();
        self.link.clear();
        self.f.clear();
        self.v.reserve(vertices + 8);
        self.xyz.reserve(vertices + 8);
        self.data.reserve(vertices + 8);
        self.e.reserve(3 * vertices + 16);
        self.link.reserve(3 * vertices + 16);
        self.f.reserve(2 * contours + 4);
        self.reset();
    }

    /// Empty the mesh, keeping the allocations.
    pub fn reset(&mut self) {
        self.e.clear();
        self.link.clear();
        self.v.clear();
        self.xyz.clear();
        self.f.clear();
        self.data.clear();
        self.faceless = false;
        self.mark_count = 0;

        self.v.push(Vertex { next: V_HEAD, prev: V_HEAD, an_edge: NIL, s: 0.0, t: 0.0, pq_handle: 0 });
        self.xyz.push([0.0; 3]);
        self.data.push(None);
        self.f.push(Face { next: F_HEAD, prev: F_HEAD, an_edge: NIL, inside: false });
        let blank = HalfEdge { org: NIL, onext: NIL, lnext: NIL, lface: NIL, region: NIL, winding: 0, mark: NO_MARK, mark_seq: 0 };
        self.e.extend([blank, blank]);
        self.link.extend([E_HEAD, sym(E_HEAD)]);
    }

    #[inline(always)]
    pub fn org(&self, e: u32) -> u32 {
        self.e[e as usize].org
    }
    #[inline(always)]
    pub fn dst(&self, e: u32) -> u32 {
        self.e[(e ^ 1) as usize].org
    }
    #[inline(always)]
    pub fn onext(&self, e: u32) -> u32 {
        self.e[e as usize].onext
    }
    #[inline(always)]
    pub fn lnext(&self, e: u32) -> u32 {
        self.e[e as usize].lnext
    }
    #[inline(always)]
    pub fn lface(&self, e: u32) -> u32 {
        self.e[e as usize].lface
    }

    /// The index a new object will get in an array `len` long. Indices
    /// are 32 bits with the top value reserved, and half-edges take two
    /// at a time, so an array stops just short of that.
    #[inline]
    fn index_after(len: usize) -> u32 {
        assert!(len < (NIL - 2) as usize, "libtess: the polygon is too large");
        len as u32
    }

    fn new_vertex(&mut self) -> u32 {
        let i = Self::index_after(self.v.len());
        self.v.push(Vertex { next: NIL, prev: NIL, an_edge: NIL, s: 0.0, t: 0.0, pq_handle: 0 });
        self.xyz.push([0.0; 3]);
        self.data.push(None);
        i
    }

    fn new_face(&mut self) -> u32 {
        let i = Self::index_after(self.f.len());
        self.f.push(Face { next: NIL, prev: NIL, an_edge: NIL, inside: false });
        i
    }

    /// Create a new pair of half-edges which form their own loop.
    fn make_edge_internal(&mut self, e_next: u32) -> u32 {
        let e = Self::index_after(self.e.len());
        let e_sym = e + 1;

        // Insert in the circular doubly-linked list before e_next (see
        // `link` for where the previous pair is found)
        let e_prev = self.link[sym(e_next) as usize];
        self.e.push(HalfEdge { org: NIL, onext: e, lnext: e_sym, lface: NIL, region: NIL, winding: 0, mark: NO_MARK, mark_seq: 0 });
        self.link.push(e_next);
        self.e.push(HalfEdge { org: NIL, onext: e_sym, lnext: e, lface: NIL, region: NIL, winding: 0, mark: NO_MARK, mark_seq: 0 });
        self.link.push(e_prev);
        self.link[sym(e_prev) as usize] = e;
        self.link[sym(e_next) as usize] = e_sym;
        e
    }

    /// Exchange a.onext and b.onext (see the Guibas/Stolfi paper).
    #[inline]
    fn splice_internal(&mut self, a: u32, b: u32) {
        let a_onext = self.e[a as usize].onext;
        let b_onext = self.e[b as usize].onext;
        self.e[sym(a_onext) as usize].lnext = b;
        self.e[sym(b_onext) as usize].lnext = a;
        self.e[a as usize].onext = b_onext;
        self.e[b as usize].onext = a_onext;
    }

    /// Attach v_new as the origin of all edges in e_orig's vertex loop,
    /// listed just before v_next.
    fn make_vertex(&mut self, v_new: u32, e_orig: u32, v_next: u32) {
        let v_prev = self.v[v_next as usize].prev;
        self.v[v_new as usize].prev = v_prev;
        self.v[v_prev as usize].next = v_new;
        self.v[v_new as usize].next = v_next;
        self.v[v_next as usize].prev = v_new;

        self.v[v_new as usize].an_edge = e_orig;

        let mut e = e_orig;
        loop {
            self.e[e as usize].org = v_new;
            e = self.e[e as usize].onext;
            if e == e_orig {
                break;
            }
        }
    }

    /// Attach f_new as the left face of all edges in e_orig's face loop,
    /// listed just before f_next.
    fn make_face(&mut self, f_new: u32, e_orig: u32, f_next: u32) {
        let f_prev = self.f[f_next as usize].prev;
        self.f[f_new as usize].prev = f_prev;
        self.f[f_prev as usize].next = f_new;
        self.f[f_new as usize].next = f_next;
        self.f[f_next as usize].prev = f_new;

        self.f[f_new as usize].an_edge = e_orig;
        self.f[f_new as usize].inside = self.f[f_next as usize].inside;

        let mut e = e_orig;
        loop {
            self.e[e as usize].lface = f_new;
            e = self.e[e as usize].lnext;
            if e == e_orig {
                break;
            }
        }
    }

    fn kill_edge(&mut self, e_del: u32) {
        let e_next = self.link[e_del as usize];
        let e_prev = self.link[sym(e_del) as usize];
        self.link[sym(e_next) as usize] = e_prev;
        self.link[sym(e_prev) as usize] = e_next;
        self.e[e_del as usize].mark = DEAD;
        self.e[sym(e_del) as usize].mark = DEAD;
    }

    /// Unlink a vertex and point its edge loop at new_org (NIL when the
    /// edges are about to be removed too). The vertex also leaves the
    /// sweep's queue, if it was waiting there in the sorted part. If it is
    /// in the queue's heap the caller has to take it out first
    /// (`PriorityQ::delete`): the heap would go on to hand it out.
    fn kill_vertex(&mut self, v_del: u32, new_org: u32) {
        debug_assert!(self.v[v_del as usize].pq_handle <= 0, "a vertex was removed while still in the queue's heap");
        let e_start = self.v[v_del as usize].an_edge;
        let mut e = e_start;
        loop {
            self.e[e as usize].org = new_org;
            e = self.e[e as usize].onext;
            if e == e_start {
                break;
            }
        }

        let v_prev = self.v[v_del as usize].prev;
        let v_next = self.v[v_del as usize].next;
        self.v[v_next as usize].prev = v_prev;
        self.v[v_prev as usize].next = v_next;
        self.v[v_del as usize].pq_handle = crate::pq::DELETED;
    }

    fn kill_face(&mut self, f_del: u32, new_lface: u32) {
        let e_start = self.f[f_del as usize].an_edge;
        let mut e = e_start;
        loop {
            self.e[e as usize].lface = new_lface;
            e = self.e[e as usize].lnext;
            if e == e_start {
                break;
            }
        }

        let f_prev = self.f[f_del as usize].prev;
        let f_next = self.f[f_del as usize].next;
        self.f[f_next as usize].prev = f_prev;
        self.f[f_prev as usize].next = f_next;
    }

    /// Start a contour: one vertex and one edge that loops back to it,
    /// with a face on each side. Returns that edge.
    ///
    /// The general operations could build this (`make_edge`, then
    /// `splice(e, sym(e))`), but every input vertex comes through here or
    /// through `contour_append`, so the records are written once, directly.
    /// The vertex, edge and face lists come out in the order those
    /// operations would produce. That order is visible: it decides which of
    /// two coincident vertices the sweep meets first.
    pub fn contour_start(&mut self, mut vertex: Vertex, xyz: [f64; 3], data: D) -> u32 {
        let v = Self::index_after(self.v.len());
        let e = Self::index_after(self.e.len());
        let v_tail = self.v[V_HEAD as usize].prev;
        vertex.prev = v_tail;
        vertex.next = V_HEAD;
        vertex.an_edge = e;
        self.v.push(vertex);
        self.xyz.push(xyz);
        self.data.push(Some(data));
        self.v[v_tail as usize].next = v;
        self.v[V_HEAD as usize].prev = v;

        // The loop on the edge's right comes first in the face list
        let outer = self.new_face();
        let inner = self.new_face();
        let f_tail = self.f[F_HEAD as usize].prev;
        self.f[outer as usize] = Face { next: inner, prev: f_tail, an_edge: e + 1, inside: false };
        self.f[inner as usize] = Face { next: F_HEAD, prev: outer, an_edge: e, inside: false };
        self.f[f_tail as usize].next = outer;
        self.f[F_HEAD as usize].prev = inner;

        let e_prev = self.link[sym(E_HEAD) as usize];
        self.e.push(HalfEdge { org: v, onext: e + 1, lnext: e, lface: inner, region: NIL, winding: 1, mark: NO_MARK, mark_seq: 0 });
        self.link.push(E_HEAD);
        self.e.push(HalfEdge { org: v, onext: e, lnext: e + 1, lface: outer, region: NIL, winding: -1, mark: NO_MARK, mark_seq: 0 });
        self.link.push(e_prev);
        self.link[sym(e_prev) as usize] = e;
        self.link[sym(E_HEAD) as usize] = e + 1;
        e
    }

    /// Add a vertex to a contour. `closing` is the edge from the contour's
    /// last vertex back to its first. Returns the new closing edge, whose
    /// origin is the new vertex. The direct equivalent of
    /// `split_edge(closing)`; see `contour_start` about list order.
    pub fn contour_append(&mut self, closing: u32, mut vertex: Vertex, xyz: [f64; 3], data: D) -> u32 {
        let s_old = sym(closing);
        let first = self.e[s_old as usize].org;
        let e1 = self.e[closing as usize].lnext; // the contour's first edge

        // n runs from the first vertex to the new one; c = sym(n) is the
        // new closing edge
        let n = Self::index_after(self.e.len());
        let c = n + 1;

        let nv = Self::index_after(self.v.len());
        let v_prev = self.v[first as usize].prev;
        vertex.prev = v_prev;
        vertex.next = first;
        vertex.an_edge = c;
        self.v.push(vertex);
        self.xyz.push(xyz);
        self.data.push(Some(data));
        self.v[v_prev as usize].next = nv;
        self.v[first as usize].prev = nv;

        let e_prev = self.link[s_old as usize];
        let (lf_inner, lf_outer) = (self.e[closing as usize].lface, self.e[s_old as usize].lface);
        self.e.push(HalfEdge { org: first, onext: e1, lnext: s_old, lface: lf_outer, region: NIL, winding: -1, mark: NO_MARK, mark_seq: 0 });
        self.link.push(closing);
        self.e.push(HalfEdge { org: nv, onext: s_old, lnext: e1, lface: lf_inner, region: NIL, winding: 1, mark: NO_MARK, mark_seq: 0 });
        self.link.push(e_prev);
        self.link[sym(e_prev) as usize] = n;
        self.link[s_old as usize] = c;

        self.e[closing as usize].lnext = c;
        self.e[sym(e1) as usize].lnext = n;
        self.e[s_old as usize].onext = c;
        self.e[s_old as usize].org = nv;
        self.e[e1 as usize].onext = n;

        self.v[first as usize].an_edge = n;
        c
    }

    /// Add a whole 2D contour of at least three points at once: the same
    /// records `contour_start` and `contour_append` arrive at, each
    /// written once in its final form. (`contour_matches_incremental`
    /// checks that.) Vertex `i` gets the data `data(i)`, and (s, t) are
    /// the point's x and y, and every vertex the queue handle `pq_handle`.
    ///
    /// `keys` receives one sort key per vertex, in vertex list order.
    /// `bounds` is widened to cover the points. Returns two flags: whether
    /// every coordinate is a number no larger than `limit` in magnitude
    /// (if not, the mesh has to be discarded), and whether two consecutive
    /// points, the last and first included, are equal.
    pub fn contour_from_slice(&mut self, pts: &[[f64; 2]], limit: f64, mut data: impl FnMut(u32) -> D, pq_handle: i32, keys: &mut Vec<crate::pq::Key>, bounds: &mut [f64; 4]) -> (bool, bool) {
        debug_assert!(pts.len() >= 3);
        let v0 = Self::index_after(self.v.len());
        let e0 = Self::index_after(self.e.len());
        // The last of the new half-edges has to have a valid index too
        Self::index_after(self.e.len().saturating_add(pts.len().saturating_mul(2)));
        let k = pts.len() as u32;
        let last = k - 1;
        let v_tail = self.v[V_HEAD as usize].prev;
        let e_prev = self.link[sym(E_HEAD) as usize];

        // The loop on the first edge's right comes first in the face list
        let outer = self.new_face();
        let inner = self.new_face();
        let f_tail = self.f[F_HEAD as usize].prev;
        self.f[outer as usize] = Face { next: inner, prev: f_tail, an_edge: e0 + 1, inside: false };
        self.f[inner as usize] = Face { next: F_HEAD, prev: outer, an_edge: e0, inside: false };
        self.f[f_tail as usize].next = outer;
        self.f[F_HEAD as usize].prev = inner;

        // Validity and bounds
        let [mut min_s, mut max_s, mut min_t, mut max_t] = *bounds;
        let mut in_range = true;
        let mut repeated = false;
        let mut prev = pts[last as usize];
        for p in pts {
            // A NaN fails the comparison
            in_range &= (p[0].abs() <= limit) & (p[1].abs() <= limit);
            repeated |= *p == prev;
            prev = *p;
            min_s = min_s.min(p[0]);
            max_s = max_s.max(p[0]);
            min_t = min_t.min(p[1]);
            max_t = max_t.max(p[1]);
        }
        *bounds = [min_s, max_s, min_t, max_t];

        // Pair i is (n_i, c_i) = (e0 + 2i, e0 + 2i + 1): c_i runs from
        // vertex i to vertex i + 1, inside on its left, and n_i is its
        // opposite. Pair 0 is the other way round
        let n = |i: u32| e0 + 2 * i;
        let c = |i: u32| e0 + 2 * i + 1;

        // Every record is a simple function of its position, except near
        // the two ends of the contour. So each array is first filled with
        // the general form by a plain loop, and the exceptions are then
        // written over it

        // The vertex list holds the contour as 1, 2, ..., last, 0, and the
        // keys follow that order
        self.v.extend(pts.iter().zip(0..k).map(|(p, i)| {
            let v = v0 + i;
            Vertex { next: v + 1, prev: v.wrapping_sub(1), an_edge: c(i), s: p[0], t: p[1], pq_handle }
        }));
        self.xyz.extend(pts.iter().map(|p| [p[0], p[1], 0.0]));
        let first = &mut self.v[v0 as usize];
        (first.next, first.prev, first.an_edge) = (V_HEAD, v0 + last, n(last));
        self.v[v0 as usize + 1].prev = v_tail;
        self.v[(v0 + last) as usize].next = v0;

        self.data.extend((0..k).map(|i| Some(data(i))));
        keys.extend(pts[1..].iter().zip(v0 + 1..).map(|(p, v)| crate::pq::key(p[0], p[1], v)));
        keys.push(crate::pq::key(pts[0][0], pts[0][1], v0));

        let half = |org, onext, lnext, lface, winding| HalfEdge { org, onext, lnext, lface, region: NIL, winding, mark: NO_MARK, mark_seq: 0 };
        let e_base = self.e.len();
        self.e.extend((0..2 * k).map(|j| {
            let (i, pair) = (j >> 1, e0 + (j & !1));
            if j & 1 == 0 {
                half(v0 + i + 1, pair + 3, pair.wrapping_sub(2), outer, -1)
            } else {
                half(v0 + i, pair.wrapping_sub(2), pair + 3, inner, 1)
            }
        }));
        for i in [0, 1, last] {
            let v = v0 + i;
            let pair = &mut self.e[e_base + 2 * i as usize..][..2];
            pair[0] = match i {
                0 => half(v0, n(last), c(1), inner, 1),
                _ => half(if i < last { v + 1 } else { v0 }, if i < last { c(i + 1) } else { e0 }, if i == 1 { e0 + 1 } else { n(i - 1) }, outer, -1),
            };
            pair[1] = match i {
                0 => half(v0 + 1, c(1), n(last), outer, -1),
                _ => half(v, if i == 1 { e0 + 1 } else { n(i - 1) }, if i < last { c(i + 1) } else { e0 }, inner, 1),
            };
        }

        // Each new pair went into the global edge list just before the
        // pair before it, entered through its other half
        self.link.extend((0..2 * k).map(|j| if j & 1 == 0 { e0 + j + 4 } else { (e0 + j).wrapping_sub(4) }));
        for i in [0, 1, 2, last - 1, last] {
            let pair = &mut self.link[e_base + 2 * i as usize..][..2];
            pair[0] = match i {
                0 => E_HEAD,
                _ if i + 2 <= last => n(i + 2),
                _ if i < last => c(last),
                _ => c(last - 1),
            };
            pair[1] = match i {
                0 => n(2),
                1 => e_prev,
                2 => e0,
                _ => c(i - 2),
            };
        }

        self.v[v_tail as usize].next = v0 + 1;
        self.v[V_HEAD as usize].prev = v0;
        self.link[sym(e_prev) as usize] = n(1);
        self.link[sym(E_HEAD) as usize] = e0 + 1;

        (in_range, repeated)
    }

    /// Create one edge, two vertices and a loop (face).
    pub fn make_edge(&mut self) -> u32 {
        let v1 = self.new_vertex();
        let v2 = self.new_vertex();
        let e = self.make_edge_internal(E_HEAD);
        self.make_vertex(v1, e, V_HEAD);
        self.make_vertex(v2, sym(e), V_HEAD);
        if !self.faceless {
            let f = self.new_face();
            self.make_face(f, e, F_HEAD);
        }
        e
    }

    /// The basic operation for changing mesh connectivity:
    ///   e_org.onext <- OLD(e_dst.onext), e_dst.onext <- OLD(e_org.onext).
    /// Merges or splits the two origins, and independently merges or splits
    /// the two left faces. e_dst.org and e_dst.lface change; e_org's do not.
    pub fn splice(&mut self, e_org: u32, e_dst: u32) {
        if e_org == e_dst {
            return;
        }
        let mut joining_loops = false;
        let mut joining_vertices = false;

        if self.org(e_dst) != self.org(e_org) {
            joining_vertices = true;
            self.kill_vertex(self.org(e_dst), self.org(e_org));
        }
        if !self.faceless && self.lface(e_dst) != self.lface(e_org) {
            joining_loops = true;
            self.kill_face(self.lface(e_dst), self.lface(e_org));
        }

        self.splice_internal(e_dst, e_org);

        if !joining_vertices {
            let nv = self.new_vertex();
            let o = self.org(e_org);
            self.make_vertex(nv, e_dst, o);
            self.v[o as usize].an_edge = e_org;
        }
        if !self.faceless && !joining_loops {
            let lf = self.lface(e_org);
            let nf = self.new_face();
            self.make_face(nf, e_dst, lf);
            self.f[lf as usize].an_edge = e_org;
        }
    }

    /// Remove an edge. Joins two loops into one, or splits one into two.
    pub fn delete(&mut self, e_del: u32) {
        let e_del_sym = sym(e_del);
        let faces = !self.faceless;
        let mut joining_loops = false;

        if faces && self.lface(e_del) != self.lface(e_del_sym) {
            joining_loops = true;
            self.kill_face(self.lface(e_del), self.lface(e_del_sym));
        }

        if self.onext(e_del) == e_del {
            self.kill_vertex(self.org(e_del), NIL);
        } else {
            let e_oprev = self.lnext(e_del_sym);
            if faces {
                let lf = self.lface(e_del_sym);
                self.f[lf as usize].an_edge = e_oprev;
            }
            let o = self.org(e_del);
            self.v[o as usize].an_edge = self.onext(e_del);

            self.splice_internal(e_del, e_oprev);
            if faces && !joining_loops {
                let lf = self.lface(e_del);
                let nf = self.new_face();
                self.make_face(nf, e_del, lf);
            }
        }

        if self.onext(e_del_sym) == e_del_sym {
            self.kill_vertex(self.org(e_del_sym), NIL);
            if faces {
                self.kill_face(self.lface(e_del_sym), NIL);
            }
        } else {
            if faces {
                let lf = self.lface(e_del);
                self.f[lf as usize].an_edge = self.lnext(e_del);
            }
            let o = self.org(e_del_sym);
            self.v[o as usize].an_edge = self.onext(e_del_sym);
            let l = self.lnext(e_del);
            self.splice_internal(e_del_sym, l);
        }

        self.kill_edge(e_del);
    }

    /// Create a new edge e_new = e_org.lnext ending at a new vertex.
    pub fn add_edge_vertex(&mut self, e_org: u32) -> u32 {
        let e_new = self.make_edge_internal(e_org);
        let e_new_sym = sym(e_new);

        let l = self.lnext(e_org);
        self.splice_internal(e_new, l);

        let o = self.dst(e_org);
        self.e[e_new as usize].org = o;

        let nv = self.new_vertex();
        self.make_vertex(nv, e_new_sym, o);

        let lf = self.lface(e_org);
        self.e[e_new as usize].lface = lf;
        self.e[e_new_sym as usize].lface = lf;
        e_new
    }

    /// Split e_org into e_org and e_new = e_org.lnext. The new vertex is
    /// e_org.dst == e_new.org.
    pub fn split_edge(&mut self, e_org: u32) -> u32 {
        let temp = self.add_edge_vertex(e_org);
        let e_new = sym(temp);
        let e_org_sym = sym(e_org);

        let l = self.lnext(e_org);
        self.splice_internal(e_org_sym, l);
        self.splice_internal(e_org_sym, e_new);

        let no = self.org(e_new);
        self.e[e_org_sym as usize].org = no;
        let d = self.dst(e_new);
        self.v[d as usize].an_edge = sym(e_new);
        self.e[sym(e_new) as usize].lface = self.lface(e_org_sym);
        self.e[e_new as usize].winding = self.e[e_org as usize].winding;
        self.e[sym(e_new) as usize].winding = self.e[e_org_sym as usize].winding;
        e_new
    }

    /// Take `e` out of the ring of edges around its origin, leaving it
    /// with that origin but in a ring of its own, ready for
    /// `link_into_ring`. Together the two move an edge to a different
    /// place around its vertex.
    ///
    /// This is `splice(lnext(sym(e)), e)` without the new vertex that
    /// would give `e`, which the second step would only discard again.
    /// For use during the sweep, while faces are not maintained.
    pub fn unlink_from_ring(&mut self, e: u32) {
        debug_assert!(self.faceless);
        let before = self.lnext(sym(e));
        debug_assert!(before != e);
        self.splice_internal(e, before);
        let origin = self.org(e);
        self.v[origin as usize].an_edge = before;
    }

    /// Put `e`, taken out by `unlink_from_ring`, back into the ring
    /// around its origin, directly after `after`. This is
    /// `splice(after, e)`.
    pub fn link_into_ring(&mut self, after: u32, e: u32) {
        debug_assert!(self.faceless && self.org(after) == self.org(e));
        self.splice_internal(e, after);
    }

    /// Two edges cross: split each of them there and join the two halves
    /// at one new vertex, which is returned. `up` and `lo` are the upper
    /// edges of two neighbouring regions, each directed from its right end
    /// to its left, and it is their right-hand parts that become the new
    /// edges.
    ///
    /// This is `split_edge(sym(up))`, `split_edge(sym(lo))` and
    /// `splice(lnext(sym(lo)), up)` in one step. Those make a vertex for
    /// each split and then discard one of them; here the links are written
    /// once, in their final form, around a single vertex. The edges get the
    /// same indices and the same places in the edge list. Faces are not
    /// maintained, so it is for use during the sweep only.
    pub fn cross(&mut self, up: u32, lo: u32) -> u32 {
        debug_assert!(self.faceless);
        let (ups, los) = (sym(up), sym(lo));
        let (right_up, right_lo) = (self.org(up), self.org(lo));
        // The neighbours of each edge around its right end, before any
        // link changes: the next edge round, the previous one, and the
        // edge whose loop the edge continues
        let (next_up, next_lo) = (self.onext(up), self.onext(lo));
        let (prev_up, prev_lo) = (self.lnext(ups), self.lnext(los));
        let (into_up, into_lo) = (sym(next_up), sym(next_lo));
        debug_assert!(next_up != up && next_lo != lo && right_up != right_lo);
        debug_assert!(self.onext(prev_up) == up && self.onext(prev_lo) == lo, "the ring around an edge's right end is broken");
        debug_assert!(self.lnext(into_up) == up && self.lnext(into_lo) == lo, "the loop through an edge's right end is broken");

        // n1 runs from up's right end to the crossing and n1s back; n2
        // and n2s likewise for lo
        let n1 = self.make_edge_internal(ups);
        let n2 = self.make_edge_internal(los);
        let (n1s, n2s) = (n1 + 1, n2 + 1);

        // The vertex goes in the list just before lo's right end
        let x = self.new_vertex();
        let before = self.v[right_lo as usize].prev;
        self.v[x as usize] = Vertex { next: right_lo, prev: before, an_edge: n2s, s: 0.0, t: 0.0, pq_handle: 0 };
        self.v[before as usize].next = x;
        self.v[right_lo as usize].prev = x;
        self.v[right_up as usize].an_edge = n1;
        self.v[right_lo as usize].an_edge = n2;

        let half = |org, onext, lnext, like: &HalfEdge| HalfEdge { org, onext, lnext, lface: like.lface, region: NIL, winding: like.winding, mark: NO_MARK, mark_seq: 0 };
        self.e[n1 as usize] = half(right_up, next_up, n2s, &self.e[up as usize]);
        self.e[n1s as usize] = half(x, up, prev_up, &self.e[ups as usize]);
        self.e[n2 as usize] = half(right_lo, next_lo, lo, &self.e[lo as usize]);
        self.e[n2s as usize] = half(x, n1s, prev_lo, &self.e[los as usize]);

        // Around the crossing: n2s, n1s, up, lo
        self.e[up as usize].org = x;
        self.e[up as usize].onext = lo;
        self.e[lo as usize].org = x;
        self.e[lo as usize].onext = n2s;
        self.e[ups as usize].lnext = n1s;
        self.e[los as usize].lnext = up;
        // The new edges take the old ones' places around the right ends
        self.e[prev_up as usize].onext = n1;
        self.e[prev_lo as usize].onext = n2;
        self.e[into_up as usize].lnext = n1;
        self.e[into_lo as usize].lnext = n2;
        x
    }

    /// Create an edge from e_org.dst to e_dst.org. Splits a loop in two
    /// (the new loop is e_new.lface) or merges two loops.
    pub fn connect(&mut self, e_org: u32, e_dst: u32) -> u32 {
        let faces = !self.faceless;
        let mut joining_loops = false;
        let e_new = self.make_edge_internal(e_org);
        let e_new_sym = sym(e_new);

        if faces && self.lface(e_dst) != self.lface(e_org) {
            joining_loops = true;
            self.kill_face(self.lface(e_dst), self.lface(e_org));
        }

        let l = self.lnext(e_org);
        self.splice_internal(e_new, l);
        self.splice_internal(e_new_sym, e_dst);

        self.e[e_new as usize].org = self.dst(e_org);
        self.e[e_new_sym as usize].org = self.org(e_dst);

        if faces {
            let lf = self.lface(e_org);
            self.e[e_new as usize].lface = lf;
            self.e[e_new_sym as usize].lface = lf;
            self.f[lf as usize].an_edge = e_new_sym;
            if !joining_loops {
                let nf = self.new_face();
                self.make_face(nf, e_new, lf);
            }
        }
        e_new
    }

    /// Record that the plane just left of half-edge `e` has winding number
    /// `winding`.
    #[inline]
    pub fn set_mark(&mut self, e: u32, winding: i32) {
        self.mark_count += 1;
        let he = &mut self.e[e as usize];
        he.mark = winding;
        he.mark_seq = self.mark_count;
    }

    /// Reserve a face index that no half-edge is labelled with, for a
    /// caller that wants to tick off half-edges as it visits them by
    /// writing the index to `lface`.
    pub fn new_stamp(&mut self) -> u32 {
        self.new_face()
    }

    /// Recreate every face from the edge loops, after a faceless sweep.
    ///
    /// Each loop becomes one face. Its winding number comes from the latest
    /// mark the sweep left on its edges, or, for a loop with no mark, from a
    /// neighbouring loop: crossing an edge from its right side to its left
    /// changes the winding number by that edge's `winding`. `inside` says
    /// which winding numbers are interior. A loop that cannot be reached
    /// from any mark (it never bounded a closed region) is exterior.
    ///
    /// Returns true if some loop has only two edges. Such a loop encloses
    /// nothing and has to be collapsed first (see
    /// `Core::remove_degenerate_loops`), after which this is called again.
    pub fn rebuild_faces(&mut self, inside: impl Fn(i32) -> bool) -> bool {
        // Every face index handed out before this point is stale: the
        // faces from before the sweep, and any stamp from `new_stamp`.
        // They stay in the Vec, unlinked. A half-edge labelled with one of
        // them (or with nothing) has not been visited yet, so no clearing
        // pass is needed
        let base = self.f.len() as u32;
        self.f[F_HEAD as usize].next = F_HEAD;
        self.f[F_HEAD as usize].prev = F_HEAD;
        self.face_winding.clear();
        self.face_stack.clear();
        let mut unmarked = 0;
        let mut degenerate = false;
        let mut tail = F_HEAD;

        let mut pair = self.link[E_HEAD as usize];
        while pair != E_HEAD {
            for start in [pair, sym(pair)] {
                let label = self.e[start as usize].lface;
                if label != NIL && label >= base {
                    continue;
                }
                let f = self.f.len() as u32;

                let mut winding = NO_MARK;
                let mut latest = 0;
                let mut h = start;
                loop {
                    let he = &mut self.e[h as usize];
                    he.lface = f;
                    if he.mark != NO_MARK && he.mark_seq > latest {
                        winding = he.mark;
                        latest = he.mark_seq;
                    }
                    h = he.lnext;
                    if h == start {
                        break;
                    }
                }
                degenerate |= self.e[self.e[start as usize].lnext as usize].lnext == start;

                self.f.push(Face { next: F_HEAD, prev: tail, an_edge: start, inside: winding != NO_MARK && inside(winding) });
                self.f[tail as usize].next = f;
                tail = f;
                self.face_winding.push(winding);
                if winding == NO_MARK {
                    unmarked += 1;
                } else {
                    self.face_stack.push(f);
                }
            }
            pair = self.link[pair as usize];
        }
        self.f[F_HEAD as usize].prev = tail;

        if unmarked == 0 || degenerate {
            return degenerate;
        }

        // Carry winding numbers across edges into the loops with no mark
        while let Some(f) = self.face_stack.pop() {
            let w = self.face_winding[(f - base) as usize];
            let start = self.f[f as usize].an_edge;
            let mut h = start;
            loop {
                let he = self.e[h as usize];
                let g = self.e[sym(h) as usize].lface;
                if self.face_winding[(g - base) as usize] == NO_MARK {
                    let wg = w - he.winding;
                    self.face_winding[(g - base) as usize] = wg;
                    self.f[g as usize].inside = inside(wg);
                    self.face_stack.push(g);
                }
                h = he.lnext;
                if h == start {
                    break;
                }
            }
        }
        false
    }

    // Geometric predicates on the projected (s, t) coordinates

    /// Projected coordinates of a vertex.
    #[inline(always)]
    pub fn st(&self, v: u32) -> Pt {
        let p = &self.v[v as usize];
        (p.s, p.t)
    }

    #[inline(always)]
    pub fn vert_eq(&self, u: u32, v: u32) -> bool {
        self.st(u) == self.st(v)
    }

    /// True if u is lexicographically <= v.
    #[inline(always)]
    pub fn vert_leq(&self, u: u32, v: u32) -> bool {
        leq2(self.st(u), self.st(v))
    }

    #[inline(always)]
    pub fn edge_goes_left(&self, e: u32) -> bool {
        self.vert_leq(self.dst(e), self.org(e))
    }

    #[inline(always)]
    pub fn edge_goes_right(&self, e: u32) -> bool {
        self.vert_leq(self.org(e), self.dst(e))
    }

    /// See `eval3`.
    #[inline]
    pub fn edge_eval(&self, u: u32, v: u32, w: u32) -> f64 {
        eval3(self.st(u), self.st(v), self.st(w))
    }

    /// See `sign3`.
    #[inline]
    pub fn edge_sign(&self, u: u32, v: u32, w: u32) -> f64 {
        sign3(self.st(u), self.st(v), self.st(w))
    }

    /// Intersection point of edges (o1, d1) and (o2, d2), as (s, t). The
    /// result is guaranteed to lie in the intersection of the two edges'
    /// bounding rectangles. Not the fastest approach, but very stable.
    ///
    /// Each coordinate is found the same way: put the four endpoints in
    /// order along that axis and interpolate between the middle two. The t
    /// pass reorders the points as the s pass left them, not as they were
    /// given, which matters when endpoints coincide.
    pub fn intersect(&self, o1: u32, d1: u32, o2: u32, d2: u32) -> Pt {
        let by_s = ordered([self.st(o1), self.st(d1), self.st(o2), self.st(d2)]);
        let by_t = ordered(by_s.map(swapped));
        (middle(by_s), middle(by_t))
    }
}

/// A point in the sweep plane: (s, t).
pub type Pt = (f64, f64);

/// True if u is lexicographically <= v.
#[inline(always)]
pub fn leq2(u: Pt, v: Pt) -> bool {
    u.0 < v.0 || (u.0 == v.0 && u.1 <= v.1)
}

/// Given u <= v <= w, the signed distance from the edge uw to v, evaluated
/// at v's s. Positive when v is above the edge. Zero if uw is vertical.
#[inline(always)]
pub fn eval3(u: Pt, v: Pt, w: Pt) -> f64 {
    let gap_l = v.0 - u.0;
    let gap_r = w.0 - v.0;
    let sum = gap_l + gap_r;
    if sum > 0.0 {
        // Measure from the nearer end. (Written as a choice of operands
        // for one formula so that it compiles without a branch.)
        let (near, far, gap) = if gap_l < gap_r { (u.1, w.1, gap_l) } else { (w.1, u.1, gap_r) };
        return v.1 - near + (near - far) * (gap / sum);
    }
    0.0
}

/// Same sign as `eval3`, cheaper to compute.
#[inline(always)]
pub fn sign3(u: Pt, v: Pt, w: Pt) -> f64 {
    let gap_l = v.0 - u.0;
    let gap_r = w.0 - v.0;
    let sign = (v.1 - w.1) * gap_l + (v.1 - u.1) * gap_r;
    if gap_l + gap_r > 0.0 {
        sign
    } else {
        0.0
    }
}

#[inline(always)]
fn swapped(p: Pt) -> Pt {
    (p.1, p.0)
}

/// Returns (b*x + a*y) / (a + b), or (x + y) / 2 if a == b == 0. Requires
/// a, b >= 0 and clamps slightly negative values. The result always lies
/// between x and y.
#[inline(always)]
fn interpolate(a: f64, x: f64, b: f64, y: f64) -> f64 {
    let a = if a < 0.0 { 0.0 } else { a };
    let b = if b < 0.0 { 0.0 } else { b };
    if a <= b && b == 0.0 {
        return (x + y) / 2.0;
    }
    let (from, to, share) = if a <= b { (x, y, a) } else { (y, x, b) };
    from + (to - from) * (share / (a + b))
}

/// Reorder two edges [o1, d1, o2, d2] so that each runs forward
/// (o <= d) and the first starts no later than the second (o1 <= o2).
#[inline(always)]
fn ordered(p: [Pt; 4]) -> [Pt; 4] {
    let (a, b) = if leq2(p[0], p[1]) { (p[0], p[1]) } else { (p[1], p[0]) };
    let (c, d) = if leq2(p[2], p[3]) { (p[2], p[3]) } else { (p[3], p[2]) };
    if leq2(a, c) {
        [a, b, c, d]
    } else {
        [c, d, a, b]
    }
}

/// The first coordinate of the intersection of two edges put in order by
/// `ordered`: an interpolation between the two middle endpoints.
#[inline(always)]
fn middle([o1, d1, o2, d2]: [Pt; 4]) -> f64 {
    if !leq2(o2, d1) {
        // No intersection -- do our best
        (o2.0 + d1.0) * 0.5
    } else if leq2(d1, d2) {
        let mut z1 = eval3(o1, o2, d1);
        let mut z2 = eval3(o2, d1, d2);
        if z1 + z2 < 0.0 {
            z1 = -z1;
            z2 = -z2;
        }
        interpolate(z1, o2.0, z2, d1.0)
    } else {
        let mut z1 = sign3(o1, o2, d1);
        let mut z2 = -sign3(o1, d2, d1);
        if z1 + z2 < 0.0 {
            z1 = -z1;
            z2 = -z2;
        }
        interpolate(z1, o2.0, z2, d2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contour_matches_incremental() {
        let point = |c: usize, i: usize| [(c * 100 + i * 7 % 13) as f64, (i * i % 11) as f64 + c as f64];
        // Every length that takes a different branch, in several orders
        for lens in [vec![3], vec![4], vec![5, 3], vec![3, 4, 5, 6, 7], vec![9, 3, 12, 4]] {
            let mut step: Mesh<u32> = Mesh::new();
            let mut whole: Mesh<u32> = Mesh::new();
            step.reset();
            whole.reset();
            let mut keys = Vec::new();
            let mut bounds = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
            let mut id = 0;
            for (c, &len) in lens.iter().enumerate() {
                let pts: Vec<[f64; 2]> = (0..len).map(|i| point(c, i)).collect();
                let mut closing = NIL;
                for (i, p) in pts.iter().enumerate() {
                    let v = Vertex { next: NIL, prev: NIL, an_edge: NIL, s: p[0], t: p[1], pq_handle: 0 };
                    let (xyz, d) = ([p[0], p[1], 0.0], id + i as u32);
                    closing = if closing == NIL { step.contour_start(v, xyz, d) } else { step.contour_append(closing, v, xyz, d) };
                }
                assert_eq!(whole.contour_from_slice(&pts, 1e150, |i| id + i, 0, &mut keys, &mut bounds), (true, false));
                id += len as u32;
            }
            assert_eq!(step.e, whole.e, "{:?}", lens);
            assert_eq!(step.link, whole.link, "{:?}", lens);
            assert_eq!(step.v, whole.v, "{:?}", lens);
            assert_eq!(step.xyz, whole.xyz, "{:?}", lens);
            assert_eq!(step.f, whole.f, "{:?}", lens);
            assert_eq!(step.data, whole.data, "{:?}", lens);

            // One key per vertex, in vertex list order
            let mut listed = Vec::new();
            let mut v = step.v[V_HEAD as usize].next;
            while v != V_HEAD {
                listed.push((step.v[v as usize].s, step.v[v as usize].t, v));
                v = step.v[v as usize].next;
            }
            assert_eq!(keys, listed, "{:?}", lens);
        }
    }

    /// Two contours, a triangle and a square, with faces switched off as
    /// during the sweep. Half-edges 2..8 belong to the triangle and 8..16
    /// to the square.
    fn two_contours() -> Mesh<u32> {
        let mut m: Mesh<u32> = Mesh::new();
        m.reset();
        let (mut keys, mut bounds) = (Vec::new(), [0.0; 4]);
        m.contour_from_slice(&[[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]], 1e150, |i| i, 0, &mut keys, &mut bounds);
        m.contour_from_slice(&[[9.0, 0.0], [13.0, 0.0], [13.0, 4.0], [9.0, 4.0]], 1e150, |i| 3 + i, 0, &mut keys, &mut bounds);
        m.faceless = true;
        m
    }

    /// Everything about a mesh's connectivity that does not depend on how
    /// its vertices happen to be numbered: the half-edges with each origin
    /// replaced by its place in the vertex list, the edge list, and each
    /// listed vertex's edge.
    fn connectivity(m: &Mesh<u32>) -> (Vec<HalfEdge>, Vec<u32>, Vec<u32>) {
        let mut place = vec![NIL; m.v.len()];
        let mut an_edges = Vec::new();
        let mut v = m.v[V_HEAD as usize].next;
        while v != V_HEAD {
            place[v as usize] = an_edges.len() as u32;
            an_edges.push(m.v[v as usize].an_edge);
            v = m.v[v as usize].next;
        }
        let edges = m.e[2..].iter().map(|h| HalfEdge { org: place[h.org as usize], ..*h }).collect();
        (edges, m.link.clone(), an_edges)
    }

    /// `cross` leaves the mesh as the three operations it stands for do,
    /// for every pair of edges that end at different vertices.
    #[test]
    fn cross_matches_split_split_splice() {
        let mut pairs = 0;
        for up in 2..16 {
            for lo in 2..16 {
                let sample = two_contours();
                if up >> 1 == lo >> 1 || sample.org(up) == sample.org(lo) {
                    continue;
                }
                let mut long = two_contours();
                long.split_edge(sym(up));
                long.split_edge(sym(lo));
                let a = long.lnext(sym(lo));
                long.splice(a, up);

                let mut short = two_contours();
                let x = short.cross(up, lo);
                assert_eq!(short.org(up), x);
                assert_eq!(connectivity(&long), connectivity(&short), "up {} lo {}", up, lo);
                pairs += 1;
            }
        }
        assert!(pairs > 100);
    }

    /// `unlink_from_ring` and `link_into_ring` leave the mesh as the two
    /// splices they stand for do, for every edge around a four-edge vertex
    /// and every place it can be moved to.
    #[test]
    fn ring_move_matches_two_splices() {
        let crossed = || {
            let mut m = two_contours();
            m.cross(2, 8);
            m
        };
        let ring = {
            let m = crossed();
            let mut ring = vec![2];
            while m.onext(*ring.last().unwrap()) != 2 {
                ring.push(m.onext(*ring.last().unwrap()));
            }
            ring
        };
        assert_eq!(ring.len(), 4);
        for &e in &ring {
            for &after in ring.iter().filter(|&&after| after != e) {
                let mut long = crossed();
                let before = long.lnext(sym(e));
                long.splice(before, e);
                long.splice(after, e);

                let mut short = crossed();
                short.unlink_from_ring(e);
                short.link_into_ring(after, e);
                assert_eq!(connectivity(&long), connectivity(&short), "e {} after {}", e, after);
            }
        }
    }

    #[test]
    fn contour_from_slice_reports_bad_input() {
        let run = |pts: &[[f64; 2]]| {
            let mut m: Mesh<u32> = Mesh::new();
            m.reset();
            m.contour_from_slice(pts, 1e150, |i| i, 0, &mut Vec::new(), &mut [0.0; 4])
        };
        // (in range, repeated)
        assert_eq!(run(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), (true, false));
        assert_eq!(run(&[[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), (true, true));
        assert_eq!(run(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]), (true, true));
        assert_eq!(run(&[[0.0, 0.0], [-0.0, 0.0], [0.0, 1.0]]), (true, true));
        assert!(!run(&[[0.0, 0.0], [f64::NAN, 0.0], [0.0, 1.0]]).0);
        assert!(!run(&[[0.0, 0.0], [1e200, 0.0], [0.0, 1.0]]).0);
        assert!(!run(&[[0.0, 0.0], [1.0, f64::NEG_INFINITY], [0.0, 1.0]]).0);
    }
}
