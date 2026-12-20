//! The sweep: computes the planar arrangement of the input contours and
//! the winding number of every region in it. Each region that the winding
//! rule makes interior is left monotone.
//!
//! Faces are not maintained while this runs (see the `mesh` module). When
//! a region closes, its winding number is recorded on one of its edges.
//!
//! Three kinds of vertex, which between them are nearly all vertices of
//! ordinary input, are handled by shortcuts that do directly what the
//! general code would arrive at: `sweep_regular_vertex`, `start_contour`
//! and `sweep_contour_end`. Each one first establishes, with the same
//! tests the general code makes, that none of its special cases applies,
//! and otherwise changes nothing and leaves the vertex to the general
//! code. `pair_is_settled` plays the same part for the neighbour checks.
//! Any change to the general code has to be reflected in them; the
//! `shortcuts_change_nothing` test runs the whole corpus with them
//! switched off and requires identical output.
//!
//! Face records. While nothing unusual happens, the sweep also knows, for
//! every inside face, exactly which vertices lie on its boundary and in
//! what order it met them, and it writes that down (`Core::log`): each
//! active region of an inside face points at the latest entry of that
//! face's record, and each entry points at the one before. A finished
//! record lists the face's vertices from right to left with the chain each
//! is on, which is what the triangulation needs, so the output stage does
//! not have to walk the mesh to find the faces again. At an event vertex
//! with left-going and right-going edges:
//! - a face between two left-going edges ends at the vertex
//! - the face below the lowest left-going edge carries on below the
//!   lowest right-going edge, with the vertex on its upper chain
//! - the face above the edges carries on, with the vertex on its lower
//!   chain
//! - a face between two right-going edges starts at the vertex
//!
//! The records are only kept while every step is one of those. Anything
//! that changes the part of the mesh already swept, or that the rules
//! above do not describe (a vertex on an edge, coincident vertices, a
//! splice that repairs a rounding error), clears
//! `Core::logging`, and the output stage then finds the faces by walking
//! the mesh as it otherwise would. The `face_records_change_nothing` test
//! and its neighbours compare the two over the whole corpus and over
//! generated polygons. An ordinary intersection does not stop the records:
//! it splits two edges ahead of the sweep line and the new vertex is an
//! event like any other when its turn comes. Any new code that edits the
//! swept part of the mesh has to stop the records (`stop_logging!`), the
//! same way a change to the general code has to be carried into the
//! shortcuts.
//!
//! Invariants for the edge dictionary:
//! - each pair of adjacent edges e2 = succ(e1) satisfies edge_leq(e1, e2)
//!   at any valid location of the sweep event
//! - if edge_leq(e2, e1) as well, then e1 and e2 share a common endpoint
//! - for each e, e.dst has been processed, but not e.org
//! - each edge e satisfies vert_leq(e.dst, event) && vert_leq(event, e.org)
//! - no edge e has zero length
//!
//! Invariants for the mesh (the processed portion):
//! - the portion left of the sweep line is a planar graph
//! - no processed edge has zero length
//! - no two processed vertices have identical coordinates
//! - each inside region is monotone (its two chains may intersect very
//!   slightly)
//!
//! Invariants for the event vertex:
//! - if none of its edges is in the dictionary, it has only right-going
//!   edges
//! - an edge marked fix_upper_edge (a temporary edge introduced by
//!   connect_right_vertex) is the only right-going edge from its vertex

use crate::mesh::{leq2, sign3, sym, Mesh, Pt, E_HEAD, NIL, V_HEAD};
use crate::pq::{PriorityQ, NOT_QUEUED};
use crate::render::Corner;
use crate::{Error, Handler, WindingRule};

/// An active region of the sweep line: the gap below `e_up`. Regions form
/// the edge dictionary, a circular list ordered bottom to top.
// The size makes indexing a shift (checked below)
#[derive(Clone, Copy)]
#[repr(align(32))]
pub struct Region {
    pub next: u32,
    pub prev: u32,
    /// Upper edge, directed right to left. NIL on the list head.
    pub e_up: u32,
    pub winding_number: i32,
    pub inside: bool,
    pub sentinel: bool,
    /// Set when an edge of the region changed and its ordering against the
    /// neighbours must be rechecked.
    pub dirty: bool,
    /// The upper edge is temporary and should be reconnected to the next
    /// vertex processed on the region's boundary.
    pub fix_upper_edge: bool,
    /// Latest entry in the record of the face this region is part of, or
    /// NIL if the face is not inside (or no records are being kept).
    pub log: u32,
}

const _: () = assert!(std::mem::size_of::<Region>() == 32);

/// Stop keeping face records. (Tests note where.)
macro_rules! stop_logging {
    ($core:expr) => {{
        #[cfg(test)]
        if $core.logging {
            $core.log_stop = line!();
        }
        $core.logging = false;
    }};
}

/// Dictionary list head.
const R_HEAD: u32 = 0;

pub struct Core<D> {
    pub m: Mesh<D>,
    pub r: Vec<Region>,
    pub pq: PriorityQ,
    pub event: u32,
    pub rule: WindingRule,
    pub bmin: [f64; 2],
    pub bmax: [f64; 2],
    /// Set when output must be suppressed (an intersection needed a
    /// combined vertex and the handler did not supply one).
    pub no_emit: bool,
    pub errors: Vec<Error>,
    /// Face records (see the module documentation): every entry of every
    /// record, linked backwards through `Corner::prev`.
    pub log: Vec<Corner>,
    /// The last entry of each finished record.
    pub closed: Vec<u32>,
    /// The caller wants face records kept if possible.
    pub want_log: bool,
    /// Records are being kept and are complete so far. After the sweep:
    /// the records describe every inside face.
    pub logging: bool,
    /// The record of the face below an event's lowest left-going edge, and
    /// whether that face is inside, held between `finish_left_regions` and
    /// `add_right_edges`.
    carry: (u32, bool),
    /// Tests clear this to run the general code alone.
    #[cfg(test)]
    pub shortcuts: bool,
    /// Tests clear this to have the output stage always walk the mesh.
    #[cfg(test)]
    pub use_log: bool,
    /// The line that stopped the face records, for tests to report.
    #[cfg(test)]
    pub log_stop: u32,
}

/// edge_leq(lo, new) for a new edge that leaves the event: true if the
/// event `ev` is on or above the edge from `lo_dst` (left) to `lo_org`.
/// When it is, the new edge sorts directly above that edge.
#[inline(always)]
fn on_or_above(ev: Pt, lo_dst: Pt, lo_org: Pt) -> bool {
    sign3(lo_dst, ev, lo_org) >= 0.0
}

/// The endpoints of a region's upper edge: `org` on the right, `dst` on
/// the left. `fixable` is the region's fix_upper_edge flag.
struct Edge {
    org: u32,
    dst: u32,
    fixable: bool,
}

/// True if walk_dirty_regions would find nothing to do for two adjacent
/// regions whose upper edges are `up` (the higher one) and `lo`: no vertex
/// to splice into the other edge, no intersection, and the two edges are
/// not the same. Evaluates the same tests as check_for_left_splice,
/// check_for_intersect and check_for_right_splice, in the same order.
/// `ou`, `du`, `ol`, `dl` are the (s, t) of the four endpoints.
#[inline(always)]
fn pair_is_settled(event: u32, up: &Edge, ou: Pt, du: Pt, lo: &Edge, ol: Pt, dl: Pt) -> bool {
    if up.dst != lo.dst {
        // check_for_left_splice
        if leq2(du, dl) {
            if sign3(du, dl, ou) >= 0.0 {
                return false;
            }
        } else if sign3(dl, du, ol) <= 0.0 {
            return false;
        }
    }
    if up.org == lo.org {
        // Same origin: fine unless they are the same edge twice
        return up.dst != lo.dst;
    }

    let can_intersect = up.dst != lo.dst && !up.fixable && !lo.fixable && (up.dst == event || lo.dst == event);
    if can_intersect && ou.1.min(du.1) > ol.1.max(dl.1) {
        // check_for_intersect stops here: the t ranges do not overlap
        return true;
    }
    // The remaining test is the same in check_for_intersect and
    // check_for_right_splice
    if leq2(ou, ol) {
        sign3(dl, ou, ol) > 0.0
    } else {
        sign3(du, ol, ou) < 0.0
    }
}

impl<D> Core<D> {
    pub fn new() -> Self {
        Core {
            m: Mesh::new(),
            r: Vec::new(),
            pq: PriorityQ::new(),
            event: NIL,
            rule: WindingRule::Odd,
            bmin: [0.0; 2],
            bmax: [0.0; 2],
            no_emit: false,
            errors: Vec::new(),
            log: Vec::new(),
            closed: Vec::new(),
            want_log: false,
            logging: false,
            carry: (NIL, false),
            #[cfg(test)]
            shortcuts: true,
            #[cfg(test)]
            use_log: true,
            #[cfg(test)]
            log_stop: 0,
        }
    }

    #[inline(always)]
    fn below(&self, r: u32) -> u32 {
        self.r[r as usize].prev
    }
    #[inline(always)]
    fn above(&self, r: u32) -> u32 {
        self.r[r as usize].next
    }
    #[inline(always)]
    fn e_up(&self, r: u32) -> u32 {
        self.r[r as usize].e_up
    }
    #[inline(always)]
    fn region_of(&self, e: u32) -> u32 {
        self.m.e[e as usize].region
    }

    /// False only in tests that run the general code alone.
    #[inline(always)]
    fn shortcuts_on(&self) -> bool {
        #[cfg(test)]
        {
            self.shortcuts
        }
        #[cfg(not(test))]
        {
            true
        }
    }

    // Face records

    /// Begin a record at vertex `v`, the left end of a new face.
    fn log_start(&mut self, v: u32, (s, t): Pt) -> u32 {
        self.log.push(Corner { s, t, vertex: v, prev: NIL, token: NIL, upper: true });
        self.log.len() as u32 - 1
    }

    /// Note that vertex `v` is on the boundary of the face region `reg`
    /// is part of, on its upper or lower chain.
    #[inline]
    fn log_vertex(&mut self, reg: u32, v: u32, (s, t): Pt, upper: bool) {
        let r = &mut self.r[reg as usize];
        if !r.inside || !self.logging {
            return;
        }
        if r.log == NIL {
            // An inside face whose beginning was not seen
            stop_logging!(self);
            return;
        }
        self.log.push(Corner { s, t, vertex: v, prev: r.log, token: NIL, upper });
        r.log = self.log.len() as u32 - 1;
    }

    /// The face region `reg` is part of ends at vertex `v`.
    fn log_close(&mut self, reg: u32, v: u32, p: Pt) {
        self.log_vertex(reg, v, p, true);
        if self.logging && self.r[reg as usize].inside {
            self.closed.push(self.r[reg as usize].log);
        }
    }

    // Edge dictionary

    /// True if edge e1 is below or on e2 at the sweep event. Both edges
    /// must be directed right to left and span the event.
    fn edge_leq(&self, e1: u32, e2: u32) -> bool {
        let m = &self.m;
        let ev = self.event;
        let (d1, d2) = (m.dst(e1), m.dst(e2));

        if d1 == ev {
            if d2 == ev {
                // Two edges right of the sweep line which meet at the
                // event: sort them by slope
                if m.vert_leq(m.org(e1), m.org(e2)) {
                    return m.edge_sign(d2, m.org(e1), m.org(e2)) <= 0.0;
                }
                return m.edge_sign(d1, m.org(e2), m.org(e1)) >= 0.0;
            }
            return m.edge_sign(d2, ev, m.org(e2)) <= 0.0;
        }
        if d2 == ev {
            return m.edge_sign(d1, ev, m.org(e1)) >= 0.0;
        }

        // General case: compare signed distances from each edge to the event
        let t1 = m.edge_eval(d1, ev, m.org(e1));
        let t2 = m.edge_eval(d2, ev, m.org(e2));
        t1 >= t2
    }

    /// The lowest region whose upper edge is at or above `key`, or the
    /// list head if there is none.
    fn dict_search(&self, key: u32) -> u32 {
        let mut node = R_HEAD;
        loop {
            node = self.r[node as usize].next;
            let e = self.r[node as usize].e_up;
            if e == NIL || self.edge_leq(key, e) {
                return node;
            }
        }
    }

    /// Insert `new` at its sorted position somewhere below `node`.
    fn dict_insert_before(&mut self, mut node: u32, new: u32) {
        let key = self.r[new as usize].e_up;
        loop {
            node = self.r[node as usize].prev;
            let e = self.r[node as usize].e_up;
            if e == NIL || self.edge_leq(e, key) {
                break;
            }
        }
        let next = self.r[node as usize].next;
        self.r[new as usize].next = next;
        self.r[next as usize].prev = new;
        self.r[new as usize].prev = node;
        self.r[node as usize].next = new;
    }

    fn dict_delete(&mut self, node: u32) {
        let next = self.r[node as usize].next;
        let prev = self.r[node as usize].prev;
        self.r[next as usize].prev = prev;
        self.r[prev as usize].next = next;
    }

    // Sweep helpers

    /// Merge e_src into the parallel edge e_dst, which has the same origin
    /// and destination and lies clockwise next to it around the origin
    /// (e_src's left side faces away from e_dst). The caller deletes e_src
    /// afterwards.
    ///
    /// The zero-width face between the two edges disappears. The half of
    /// e_dst that bordered it borders the face beyond e_src from now on,
    /// so it takes over that side's recorded winding number.
    fn absorb_edge(&mut self, e_dst: u32, e_src: u32) {
        self.m.e[e_dst as usize].winding += self.m.e[e_src as usize].winding;
        self.m.e[sym(e_dst) as usize].winding += self.m.e[sym(e_src) as usize].winding;
        self.m.e[e_dst as usize].mark = self.m.e[e_src as usize].mark;
        self.m.e[e_dst as usize].mark_seq = self.m.e[e_src as usize].mark_seq;
    }

    fn delete_region(&mut self, reg: u32) {
        let e = self.e_up(reg);
        self.m.e[e as usize].region = NIL;
        self.dict_delete(reg);
    }

    /// Replace an upper edge which needs fixing (see connect_right_vertex).
    fn fix_upper_edge(&mut self, reg: u32, new_edge: u32) {
        let old = self.e_up(reg);
        self.m.delete(old);
        self.r[reg as usize].fix_upper_edge = false;
        self.r[reg as usize].e_up = new_edge;
        self.m.e[new_edge as usize].region = reg;
    }

    fn top_left_region(&mut self, mut reg: u32) -> u32 {
        let org = self.m.org(self.e_up(reg));

        // Find the region above the uppermost edge with the same origin
        loop {
            reg = self.above(reg);
            if self.m.org(self.e_up(reg)) != org {
                break;
            }
        }

        // If the edge above was a temporary edge introduced by
        // connect_right_vertex, now is the time to fix it
        if self.r[reg as usize].fix_upper_edge {
            let a = sym(self.e_up(self.below(reg)));
            let b = self.m.lnext(self.e_up(reg));
            let e = self.m.connect(a, b);
            self.fix_upper_edge(reg, e);
            reg = self.above(reg);
        }
        reg
    }

    fn top_right_region(&self, mut reg: u32) -> u32 {
        let dst = self.m.dst(self.e_up(reg));
        // Find the region above the uppermost edge with the same destination
        loop {
            reg = self.above(reg);
            if self.m.dst(self.e_up(reg)) != dst {
                break;
            }
        }
        reg
    }

    /// Add a new active region somewhere below `reg_above`, with upper edge
    /// `e_new_up`. Winding number and inside flag are not set.
    fn add_region_below(&mut self, reg_above: u32, e_new_up: u32) -> u32 {
        let reg = self.r.len() as u32;
        self.r.push(Region { next: NIL, prev: NIL, e_up: e_new_up, winding_number: 0, inside: false, sentinel: false, dirty: false, fix_upper_edge: false, log: NIL });
        self.dict_insert_before(reg_above, reg);
        self.m.e[e_new_up as usize].region = reg;
        reg
    }

    fn compute_winding(&mut self, reg: u32) {
        let n = self.r[self.above(reg) as usize].winding_number + self.m.e[self.e_up(reg) as usize].winding;
        self.r[reg as usize].winding_number = n;
        self.r[reg as usize].inside = self.rule.is_inside(n);
    }

    /// Delete a region from the sweep line. This happens when its upper and
    /// lower chains meet at a vertex on the sweep line. The area left of
    /// the upper edge is now closed off, so its winding number is recorded
    /// on that edge, which is where the output stage looks for it.
    fn finish_region(&mut self, reg: u32) {
        let e = self.e_up(reg);
        self.m.set_mark(e, self.r[reg as usize].winding_number);
        self.delete_region(reg);
    }

    /// Given a vertex with one or more left-going edges, all in the
    /// dictionary: starting at reg_first.e_up, walk down deleting every
    /// region where both edges have the same origin, recording its winding
    /// number and relinking the mesh so the edge order around the origin
    /// matches the dictionary. Stops at the region above
    /// reg_last (NIL: as far as possible). Returns the last edge visited.
    fn finish_left_regions(&mut self, reg_first: u32, reg_last: u32) -> u32 {
        let mut reg_prev = reg_first;
        let mut e_prev = self.e_up(reg_first);

        while reg_prev != reg_last {
            self.r[reg_prev as usize].fix_upper_edge = false; // placement was OK
            let reg = self.below(reg_prev);
            let mut e = self.e_up(reg);
            if self.m.org(e) != self.m.org(e_prev) {
                if !self.r[reg as usize].fix_upper_edge {
                    // Remove the last left-going edge. Even though there are
                    // no further edges in the dictionary with this origin,
                    // there may be further such edges in the mesh (if we are
                    // adding left edges to a vertex that has already been
                    // processed), so finish_region rather than delete_region.
                    // The face below this edge carries on to the right
                    self.carry = (self.r[reg_prev as usize].log, self.r[reg_prev as usize].inside);
                    self.finish_region(reg_prev);
                    break;
                }
                // The edge below was a temporary edge introduced by
                // connect_right_vertex: now is the time to fix it
                let a = sym(self.m.onext(e_prev));
                e = self.m.connect(a, sym(e));
                self.fix_upper_edge(reg, e);
            }

            // Relink edges so that e_prev.onext == e
            if self.m.onext(e_prev) != e {
                self.m.unlink_from_ring(e);
                self.m.link_into_ring(e_prev, e);
            }
            // Both edges of this region end here, and so does its face
            let v = self.m.org(e_prev);
            self.log_close(reg_prev, v, self.m.st(v));
            self.finish_region(reg_prev); // may change reg.e_up
            e_prev = self.e_up(reg);
            reg_prev = reg;
        }
        e_prev
    }

    /// Insert right-going edges into the dictionary and update winding
    /// numbers and mesh connectivity. All the edges share an origin. They
    /// are inserted CCW starting at e_first; the last one inserted is
    /// e_last.oprev. If the origin has left-going edges already processed,
    /// e_top_left must be the edge such that an upward vertical ray from
    /// the origin lies between e_top_left.oprev and e_top_left; otherwise
    /// NIL.
    fn add_right_edges<H: Handler<D>>(&mut self, reg_up: u32, e_first: u32, e_last: u32, mut e_top_left: u32, clean_up: bool, h: &mut H) {
        let origin = self.m.org(e_first);
        let p_origin = self.m.st(origin);

        // Insert the new right-going edges in the dictionary
        let mut e = e_first;
        loop {
            self.add_region_below(reg_up, sym(e));
            e = self.m.onext(e);
            if e == e_last {
                break;
            }
        }

        // Walk *all* right-going edges from the origin in dictionary order,
        // updating the winding number of each region and relinking the mesh
        // edges to match the dictionary ordering
        if e_top_left == NIL {
            e_top_left = self.m.onext(sym(self.e_up(self.below(reg_up))));
        }
        let mut reg_prev = reg_up;
        let mut e_prev = e_top_left;
        let mut first_time = true;
        loop {
            let reg = self.below(reg_prev);
            let e = sym(self.e_up(reg));
            if self.m.org(e) != self.m.org(e_prev) {
                break;
            }

            if self.m.onext(e) != e_prev {
                // Unlink e from its current position, and relink below e_prev
                self.m.unlink_from_ring(e);
                let b = self.m.lnext(sym(e_prev));
                self.m.link_into_ring(b, e);
            }
            // Compute the winding number and inside flag for the new regions
            let n = self.r[reg_prev as usize].winding_number - self.m.e[e as usize].winding;
            self.r[reg as usize].winding_number = n;
            self.r[reg as usize].inside = self.rule.is_inside(n);
            // A face between two of the edges starts here. (The lowest
            // region is put right after the loop.)
            if self.logging && self.r[reg as usize].inside {
                self.r[reg as usize].log = self.log_start(origin, p_origin);
            }

            // Check for two outgoing edges with the same slope -- process
            // these before any intersection tests
            self.r[reg_prev as usize].dirty = true;
            if !first_time && self.check_for_right_splice(reg_prev, h) {
                self.absorb_edge(e, e_prev);
                self.delete_region(reg_prev);
                self.m.delete(e_prev);
            }
            first_time = false;
            reg_prev = reg;
            e_prev = e;
        }
        self.r[reg_prev as usize].dirty = true;

        if self.logging {
            let (carried, carried_inside) = std::mem::replace(&mut self.carry, (NIL, false));
            if first_time || self.r[reg_prev as usize].inside != carried_inside {
                stop_logging!(self);
            } else {
                // The lowest region continues the face from below the
                // left-going edges, and the region above continues its own
                self.r[reg_prev as usize].log = carried;
                self.log_vertex(reg_prev, origin, p_origin, true);
                self.log_vertex(reg_up, origin, p_origin, false);
            }
        }

        if clean_up {
            // Check for intersections between newly adjacent edges
            self.walk_dirty_regions(reg_prev, h);
        }
    }

    /// Ask the handler for the data of a merged or new vertex `isect`.
    fn call_combine<H: Handler<D>>(&mut self, isect: u32, sources: [u32; 4], weights: [f64; 4], needed: bool, h: &mut H) {
        let coords = self.m.xyz[isect as usize];
        let combined = {
            let d = &self.m.data;
            let get = |i: u32| if i == NIL { None } else { d[i as usize].as_ref() };
            h.combine(coords, [get(sources[0]), get(sources[1]), get(sources[2]), get(sources[3])], weights)
        };
        match combined {
            Some(x) => self.m.data[isect as usize] = Some(x),
            // A merged vertex keeps the data it already has
            None if !needed => {}
            None => {
                self.m.data[isect as usize] = None;
                self.errors.push(Error::NeedCombineCallback);
                self.no_emit = true;
            }
        }
    }

    /// Two vertices with identical coordinates are combined into one.
    /// e1.org is kept, e2.org is discarded.
    fn splice_merge_vertices<H: Handler<D>>(&mut self, e1: u32, e2: u32, h: &mut H) {
        let (o1, o2) = (self.m.org(e1), self.m.org(e2));
        self.call_combine(o1, [o1, o2, NIL, NIL], [0.5, 0.5, 0.0, 0.0], false, h);
        self.m.splice(e1, e2);
    }

    /// Add to isect's coordinates the share contributed by the edge
    /// (org, dst), and return that edge's two weights. Each of the two
    /// edges that produced the intersection gets 50% of the weight, split
    /// between its ends by distance.
    fn vertex_weights(&mut self, isect: u32, org: u32, dst: u32) -> (f64, f64) {
        let (i, o, d) = (self.m.v[isect as usize], self.m.v[org as usize], self.m.v[dst as usize]);
        let t1 = (o.s - i.s).abs() + (o.t - i.t).abs();
        let t2 = (d.s - i.s).abs() + (d.t - i.t).abs();
        let w0 = (0.5 * t2) / (t1 + t2);
        let w1 = (0.5 * t1) / (t1 + t2);
        let (po, pd) = (self.m.xyz[org as usize], self.m.xyz[dst as usize]);
        let pi = &mut self.m.xyz[isect as usize];
        pi[0] += w0 * po[0] + w1 * pd[0];
        pi[1] += w0 * po[1] + w1 * pd[1];
        pi[2] += w0 * po[2] + w1 * pd[2];
        (w0, w1)
    }

    /// A new intersection vertex needs coordinates and caller data.
    fn get_intersect_data<H: Handler<D>>(&mut self, isect: u32, org_up: u32, dst_up: u32, org_lo: u32, dst_lo: u32, h: &mut H) {
        self.m.xyz[isect as usize] = [0.0; 3];
        let (w0, w1) = self.vertex_weights(isect, org_up, dst_up);
        let (w2, w3) = self.vertex_weights(isect, org_lo, dst_lo);
        self.call_combine(isect, [org_up, dst_up, org_lo, dst_lo], [w0, w1, w2, w3], true, h);
    }

    /// Check the upper and lower edge of reg_up, to make sure that
    /// e_up.org is above e_lo, or e_lo.org is below e_up (depending on
    /// which origin is leftmost).
    ///
    /// The main purpose is to splice right-going edges with the same dest
    /// vertex and nearly identical slopes. The splicing also recovers from
    /// numerical errors: an earlier test may have decided e_up.org is
    /// barely above e_lo, and a later split of e_lo can change that. Where
    /// check_for_intersect cannot be used, this fixes the ordering by
    /// splicing the offending vertex into the other edge: a combinatorial
    /// solution to a numerical problem.
    fn check_for_right_splice<H: Handler<D>>(&mut self, reg_up: u32, h: &mut H) -> bool {
        let reg_lo = self.below(reg_up);
        let e_up = self.e_up(reg_up);
        let e_lo = self.e_up(reg_lo);
        let (uo, lo) = (self.m.org(e_up), self.m.org(e_lo));

        if self.m.vert_leq(uo, lo) {
            if self.m.edge_sign(self.m.dst(e_lo), uo, lo) > 0.0 {
                return false;
            }

            // e_up.org appears to be below e_lo
            stop_logging!(self);
            if !self.m.vert_eq(uo, lo) {
                // Splice e_up.org into e_lo
                self.m.split_edge(sym(e_lo));
                let a = self.m.lnext(sym(e_lo));
                self.m.splice(e_up, a);
                self.r[reg_up as usize].dirty = true;
                self.r[reg_lo as usize].dirty = true;
            } else if uo != lo {
                // Merge the two vertices, discarding e_up.org
                self.pq.delete(&mut self.m.v, uo);
                let a = self.m.lnext(sym(e_lo));
                self.splice_merge_vertices(a, e_up, h);
            }
        } else {
            if self.m.edge_sign(self.m.dst(e_up), lo, uo) < 0.0 {
                return false;
            }

            // e_lo.org appears to be above e_up, so splice e_lo.org into e_up
            stop_logging!(self);
            let above = self.above(reg_up);
            self.r[above as usize].dirty = true;
            self.r[reg_up as usize].dirty = true;
            self.m.split_edge(sym(e_up));
            let a = self.m.lnext(sym(e_lo));
            self.m.splice(a, e_up);
        }
        true
    }

    /// Check the upper and lower edge of reg_up, to make sure that
    /// e_up.dst is above e_lo, or e_lo.dst is below e_up (depending on
    /// which destination is rightmost). Splitting an edge can change the
    /// result of an earlier test, so the offending vertex is spliced into
    /// the other edge to keep the dictionary ordered.
    fn check_for_left_splice(&mut self, reg_up: u32) -> bool {
        let reg_lo = self.below(reg_up);
        let e_up = self.e_up(reg_up);
        let e_lo = self.e_up(reg_lo);
        let (ud, ld) = (self.m.dst(e_up), self.m.dst(e_lo));

        if self.m.vert_leq(ud, ld) {
            if self.m.edge_sign(ud, ld, self.m.org(e_up)) < 0.0 {
                return false;
            }

            // e_lo.dst is above e_up, so splice e_lo.dst into e_up
            stop_logging!(self);
            let above = self.above(reg_up);
            self.r[above as usize].dirty = true;
            self.r[reg_up as usize].dirty = true;
            let e = self.m.split_edge(e_up);
            self.m.splice(sym(e_lo), e);
            // The splice closes off the part of the region left of the new
            // vertex
            self.m.set_mark(e, self.r[reg_up as usize].winding_number);
        } else {
            if self.m.edge_sign(ld, ud, self.m.org(e_lo)) > 0.0 {
                return false;
            }

            // e_up.dst is below e_lo, so splice e_up.dst into e_lo
            stop_logging!(self);
            self.r[reg_up as usize].dirty = true;
            self.r[reg_lo as usize].dirty = true;
            let e = self.m.split_edge(e_lo);
            let a = self.m.lnext(e_up);
            self.m.splice(a, sym(e_lo));
            self.m.set_mark(sym(e), self.r[reg_up as usize].winding_number);
        }
        true
    }

    /// Check the upper and lower edges of the region for an intersection,
    /// and if there is one add it to the data structures.
    ///
    /// Returns true if adding the intersection resulted in a recursive call
    /// to add_right_edges; in that case all dirty regions have been
    /// checked, and reg_up may have been deleted.
    fn check_for_intersect<H: Handler<D>>(&mut self, mut reg_up: u32, h: &mut H) -> bool {
        let mut reg_lo = self.below(reg_up);
        let mut e_up = self.e_up(reg_up);
        let mut e_lo = self.e_up(reg_lo);
        let org_up = self.m.org(e_up);
        let org_lo = self.m.org(e_lo);
        let dst_up = self.m.dst(e_up);
        let dst_lo = self.m.dst(e_lo);

        if org_up == org_lo {
            return false; // right endpoints are the same
        }

        let t_min_up = self.m.st(org_up).1.min(self.m.st(dst_up).1);
        let t_max_lo = self.m.st(org_lo).1.max(self.m.st(dst_lo).1);
        if t_min_up > t_max_lo {
            return false; // t ranges do not overlap
        }

        if self.m.vert_leq(org_up, org_lo) {
            if self.m.edge_sign(dst_lo, org_up, org_lo) > 0.0 {
                return false;
            }
        } else if self.m.edge_sign(dst_up, org_lo, org_up) < 0.0 {
            return false;
        }

        // At this point the edges intersect, at least marginally
        let mut isect = self.m.intersect(dst_up, org_up, dst_lo, org_lo);
        let ev = self.event;
        let p_ev = self.m.st(ev);
        if leq2(isect, p_ev) {
            // The intersection point lies slightly to the left of the sweep
            // line, so move it until it's slightly to the right. The
            // easiest and safest thing to do is replace it by the event
            isect = p_ev;
        }
        // Similarly, if the computed intersection lies to the right of the
        // rightmost origin (which should rarely happen), it can cause
        // unbelievable inefficiency on sufficiently degenerate inputs
        let p_min = self.m.st(if self.m.vert_leq(org_up, org_lo) { org_up } else { org_lo });
        if leq2(p_min, isect) {
            isect = p_min;
        }

        if self.m.st(org_up) == isect || self.m.st(org_lo) == isect {
            // Easy case -- intersection at one of the right endpoints
            self.check_for_right_splice(reg_up, h);
            return false;
        }

        let up_sign = sign3(self.m.st(dst_up), p_ev, isect);
        let lo_sign = sign3(self.m.st(dst_lo), p_ev, isect);

        if (!self.m.vert_eq(dst_up, ev) && up_sign >= 0.0) || (!self.m.vert_eq(dst_lo, ev) && lo_sign <= 0.0) {
            stop_logging!(self);
            // Very unusual -- the new upper or lower edge would pass on the
            // wrong side of the sweep event, or through it. This can happen
            // due to very small numerical errors in the intersection
            if dst_lo == ev {
                // Splice dst_lo into e_up, and process the new region(s)
                self.m.split_edge(sym(e_up));
                self.m.splice(sym(e_lo), e_up);
                reg_up = self.top_left_region(reg_up);
                e_up = self.e_up(self.below(reg_up));
                let first = self.below(reg_up);
                self.finish_left_regions(first, reg_lo);
                let a = self.m.lnext(sym(e_up));
                self.add_right_edges(reg_up, a, e_up, e_up, true, h);
                return true;
            }
            if dst_up == ev {
                // Splice dst_up into e_lo, and process the new region(s)
                self.m.split_edge(sym(e_lo));
                let a = self.m.lnext(e_up);
                let b = self.m.lnext(sym(e_lo));
                self.m.splice(a, b);
                reg_lo = reg_up;
                reg_up = self.top_right_region(reg_up);
                let e = self.m.onext(sym(self.e_up(self.below(reg_up))));
                self.r[reg_lo as usize].e_up = self.m.lnext(sym(e_lo));
                e_lo = self.finish_left_regions(reg_lo, NIL);
                let first = self.m.onext(e_lo);
                let last = self.m.onext(sym(e_up));
                self.add_right_edges(reg_up, first, last, e, true, h);
                return true;
            }
            // Special case: called from connect_right_vertex. If either
            // edge passes on the wrong side of the event, split it (and
            // wait for connect_right_vertex to splice it appropriately)
            if up_sign >= 0.0 {
                let above = self.above(reg_up);
                self.r[above as usize].dirty = true;
                self.r[reg_up as usize].dirty = true;
                self.m.split_edge(sym(e_up));
                let o = self.m.org(e_up);
                self.m.v[o as usize].s = p_ev.0;
                self.m.v[o as usize].t = p_ev.1;
            }
            if lo_sign <= 0.0 {
                self.r[reg_up as usize].dirty = true;
                self.r[reg_lo as usize].dirty = true;
                self.m.split_edge(sym(e_lo));
                let o = self.m.org(e_lo);
                self.m.v[o as usize].s = p_ev.0;
                self.m.v[o as usize].t = p_ev.1;
            }
            // leave the rest for connect_right_vertex
            return false;
        }

        // General case -- split both edges, splice into the new vertex.
        // (Nothing already swept changes, so face records carry on: the
        // new vertex is an ordinary event when the sweep reaches it.)
        let nv = if self.m.onext(e_up) == e_up || self.m.onext(e_lo) == e_lo {
            // An edge with nothing else at its right end: take the long
            // way round
            self.m.split_edge(sym(e_up));
            self.m.split_edge(sym(e_lo));
            let a = self.m.lnext(sym(e_lo));
            self.m.splice(a, e_up);
            self.m.org(e_up)
        } else {
            self.m.cross(e_up, e_lo)
        };
        self.m.v[nv as usize].s = isect.0;
        self.m.v[nv as usize].t = isect.1;
        let handle = self.pq.insert(&self.m.v, nv);
        self.m.v[nv as usize].pq_handle = handle;
        self.get_intersect_data(nv, org_up, dst_up, org_lo, dst_lo, h);
        let above = self.above(reg_up);
        self.r[above as usize].dirty = true;
        self.r[reg_up as usize].dirty = true;
        self.r[reg_lo as usize].dirty = true;
        false
    }

    /// When the upper or lower edge of a region changes, the region is
    /// marked dirty. This walks through all the dirty regions and restores
    /// the dictionary invariants; new dirty regions can be created as it
    /// makes changes.
    fn walk_dirty_regions<H: Handler<D>>(&mut self, mut reg_up: u32, h: &mut H) {
        let mut reg_lo = self.below(reg_up);

        loop {
            // Find the lowest dirty region (we walk from the bottom up)
            while self.r[reg_lo as usize].dirty {
                reg_up = reg_lo;
                reg_lo = self.below(reg_lo);
            }
            if !self.r[reg_up as usize].dirty {
                reg_lo = reg_up;
                reg_up = self.above(reg_up);
                if !self.r[reg_up as usize].dirty {
                    // We've walked all the dirty regions
                    return;
                }
            }
            self.r[reg_up as usize].dirty = false;
            let mut e_up = self.e_up(reg_up);
            let mut e_lo = self.e_up(reg_lo);

            // Most pairs need nothing done. Decide that from the four
            // endpoints, loaded once, before going through the individual
            // checks below, which each look them up again
            if e_lo != NIL && self.shortcuts_on() {
                let up = Edge { org: self.m.org(e_up), dst: self.m.dst(e_up), fixable: self.r[reg_up as usize].fix_upper_edge };
                let lo = Edge { org: self.m.org(e_lo), dst: self.m.dst(e_lo), fixable: self.r[reg_lo as usize].fix_upper_edge };
                if pair_is_settled(self.event, &up, self.m.st(up.org), self.m.st(up.dst), &lo, self.m.st(lo.org), self.m.st(lo.dst)) {
                    continue;
                }
            }

            if self.m.dst(e_up) != self.m.dst(e_lo) {
                // Check that the edge ordering is obeyed at the dst vertices
                if self.check_for_left_splice(reg_up) {
                    // If the upper or lower edge was marked fix_upper_edge,
                    // then we no longer need it (these edges are needed
                    // only for vertices which otherwise have no right-going
                    // edges)
                    if self.r[reg_lo as usize].fix_upper_edge {
                        self.delete_region(reg_lo);
                        self.m.delete(e_lo);
                        reg_lo = self.below(reg_up);
                        e_lo = self.e_up(reg_lo);
                    } else if self.r[reg_up as usize].fix_upper_edge {
                        self.delete_region(reg_up);
                        self.m.delete(e_up);
                        reg_up = self.above(reg_lo);
                        e_up = self.e_up(reg_up);
                    }
                }
            }
            if self.m.org(e_up) != self.m.org(e_lo) {
                if self.m.dst(e_up) != self.m.dst(e_lo)
                    && !self.r[reg_up as usize].fix_upper_edge
                    && !self.r[reg_lo as usize].fix_upper_edge
                    && (self.m.dst(e_up) == self.event || self.m.dst(e_lo) == self.event)
                {
                    // When all else fails in check_for_intersect, it uses
                    // the event as the intersection location. To make this
                    // possible, it requires that the event lie between the
                    // upper and lower edges, and that neither of these is
                    // marked fix_upper_edge (since in the worst case it
                    // might splice one of these edges into the event, and
                    // violate the invariant that fixable edges are the only
                    // right-going edge from their vertex)
                    if self.check_for_intersect(reg_up, h) {
                        // walk_dirty_regions was called recursively; done
                        return;
                    }
                } else {
                    // Even though we can't use check_for_intersect, the org
                    // vertices may violate the dictionary edge ordering --
                    // check and correct this
                    self.check_for_right_splice(reg_up, h);
                }
            }
            if self.m.org(e_up) == self.m.org(e_lo) && self.m.dst(e_up) == self.m.dst(e_lo) {
                // A degenerate loop consisting of only two edges -- delete it
                stop_logging!(self);
                self.absorb_edge(sym(e_lo), sym(e_up));
                self.delete_region(reg_up);
                self.m.delete(e_up);
                reg_up = self.above(reg_lo);
            }
        }
    }

    /// Connect a "right" vertex (one where all edges go left) to the
    /// unprocessed portion of the mesh. Since there are no right-going
    /// edges, two regions (one above the event, one below) are being
    /// merged into one; reg_up is the upper of the two.
    ///
    /// A right-going edge is added for two reasons: if the merged regions
    /// are inside, an edge is needed to keep the result monotone; and some
    /// record of the event must stay in the dictionary so that it can be
    /// merged with features not seen yet.
    ///
    /// The new edge must not cross other edges, or intersections would be
    /// created where the input had none. The eventual goal is to connect
    /// the event to the leftmost unprocessed vertex of the combined
    /// region, which is not known yet. So the event is connected to the
    /// closest vertex of either chain and the region is marked
    /// fix_upper_edge, meaning: delete this edge and reconnect it to the
    /// next processed vertex on the boundary of the combined region.
    fn connect_right_vertex<H: Handler<D>>(&mut self, mut reg_up: u32, mut e_bottom_left: u32, h: &mut H) {
        let mut e_top_left = self.m.onext(e_bottom_left);
        let reg_lo = self.below(reg_up);
        let e_up = self.e_up(reg_up);
        let e_lo = self.e_up(reg_lo);
        let mut degenerate = false;

        if self.m.dst(e_up) != self.m.dst(e_lo) {
            self.check_for_intersect(reg_up, h);
        }

        // Possible new degeneracies: upper or lower edge of reg_up may pass
        // through the event, or may coincide with a new intersection vertex
        if self.m.vert_eq(self.m.org(e_up), self.event) {
            stop_logging!(self);
            let a = self.m.lnext(sym(e_top_left));
            self.m.splice(a, e_up);
            reg_up = self.top_left_region(reg_up);
            e_top_left = self.e_up(self.below(reg_up));
            let first = self.below(reg_up);
            self.finish_left_regions(first, reg_lo);
            degenerate = true;
        }
        if self.m.vert_eq(self.m.org(e_lo), self.event) {
            stop_logging!(self);
            let a = self.m.lnext(sym(e_lo));
            self.m.splice(e_bottom_left, a);
            e_bottom_left = self.finish_left_regions(reg_lo, NIL);
            degenerate = true;
        }
        if degenerate {
            let first = self.m.onext(e_bottom_left);
            self.add_right_edges(reg_up, first, e_top_left, e_top_left, true, h);
            return;
        }

        // Non-degenerate situation -- need to add a temporary, fixable edge.
        // Connect to the closer of e_lo.org, e_up.org
        let target = if self.m.vert_leq(self.m.org(e_lo), self.m.org(e_up)) { self.m.lnext(sym(e_lo)) } else { e_up };
        let from = sym(self.m.onext(e_bottom_left));
        let e_new = self.m.connect(from, target);

        // Prevent cleanup, otherwise e_new might disappear before we've
        // even had a chance to mark it as a temporary edge
        let last = self.m.onext(e_new);
        self.add_right_edges(reg_up, e_new, last, last, false, h);
        let reg = self.region_of(sym(e_new));
        self.r[reg as usize].fix_upper_edge = true;
        self.walk_dirty_regions(reg_up, h);
    }

    /// The event vertex lies exactly on an already-processed edge or
    /// vertex. Adding it means splicing it into the processed part of the
    /// mesh.
    fn connect_left_degenerate<H: Handler<D>>(&mut self, reg_up: u32, v_event: u32, h: &mut H) {
        stop_logging!(self);
        let e = self.e_up(reg_up);
        let an_edge = self.m.v[v_event as usize].an_edge;

        if self.m.vert_eq(self.m.org(e), v_event) {
            // e.org is an unprocessed vertex - just combine them, and wait
            // for e.org to be pulled from the queue
            self.splice_merge_vertices(e, an_edge, h);
            return;
        }

        if !self.m.vert_eq(self.m.dst(e), v_event) {
            // General case -- splice the event into edge e which passes
            // through it
            self.m.split_edge(sym(e));
            if self.r[reg_up as usize].fix_upper_edge {
                // This edge was fixable -- delete the unused portion of the
                // original edge
                let unused = self.m.onext(e);
                self.m.delete(unused);
                self.r[reg_up as usize].fix_upper_edge = false;
            }
            self.m.splice(an_edge, e);
            self.sweep_event(v_event, h); // recurse
            return;
        }

        // The event coincides with e.dst, which has already been processed.
        // Splice in the additional right-going edges
        let reg_up = self.top_right_region(reg_up);
        let reg = self.below(reg_up);
        let mut e_top_right = sym(self.e_up(reg));
        let mut e_top_left = self.m.onext(e_top_right);
        let e_last = e_top_left;
        if self.r[reg as usize].fix_upper_edge {
            // Here e.dst has only a single fixable edge going right. We can
            // delete it since now we have some real right-going edges
            self.delete_region(reg);
            self.m.delete(e_top_right);
            e_top_right = self.m.lnext(sym(e_top_left));
        }
        self.m.splice(an_edge, e_top_right);
        if !self.m.edge_goes_left(e_top_left) {
            // e.dst had no left-going edges -- indicate this to add_right_edges
            e_top_left = NIL;
        }
        let first = self.m.onext(e_top_right);
        self.add_right_edges(reg_up, first, e_last, e_top_left, true, h);
    }

    /// Connect a "left" vertex (one where both edges go right) to the
    /// processed portion of the mesh. Let R be the active region containing
    /// the event, with upper and lower chains U and L. Either R is split in
    /// two by connecting the event to the rightmost vertex of U or L left
    /// of the sweep line, or, if the event is close enough to U or L, it is
    /// merged into that chain.
    fn connect_left_vertex<H: Handler<D>>(&mut self, v_event: u32, h: &mut H) {
        let an_edge = self.m.v[v_event as usize].an_edge;

        // Get the active region containing the event
        let reg_up = self.dict_search(sym(an_edge));
        if self.e_up(reg_up) == NIL {
            return;
        }
        let reg_lo = self.below(reg_up);
        if self.e_up(reg_lo) == NIL {
            return;
        }
        let e_up = self.e_up(reg_up);
        let e_lo = self.e_up(reg_lo);

        // Try merging with U or L first
        if self.m.edge_sign(self.m.dst(e_up), v_event, self.m.org(e_up)) == 0.0 {
            self.connect_left_degenerate(reg_up, v_event, h);
            return;
        }

        // Connect the event to the rightmost processed vertex of either
        // chain. e.dst is the vertex that we will connect to
        let reg = if self.m.vert_leq(self.m.dst(e_lo), self.m.dst(e_up)) { reg_up } else { reg_lo };

        if self.r[reg_up as usize].inside || self.r[reg as usize].fix_upper_edge {
            let e_new = if reg == reg_up {
                let b = self.m.lnext(e_up);
                self.m.connect(sym(an_edge), b)
            } else {
                let a = sym(self.m.onext(sym(e_lo)));
                sym(self.m.connect(a, an_edge))
            };
            if self.r[reg as usize].fix_upper_edge {
                self.fix_upper_edge(reg, e_new);
            } else {
                let n = self.add_region_below(reg_up, e_new);
                self.compute_winding(n);
                // The new edge cuts the face in two. The part between the
                // edge and the chain it reaches starts at the edge's far
                // end and gets a new record; the rest keeps the old one
                if self.logging && self.r[reg_up as usize].inside {
                    let far = self.m.dst(e_new);
                    let start = self.log_start(far, self.m.st(far));
                    if !self.r[n as usize].inside {
                        stop_logging!(self);
                    } else if reg == reg_up {
                        self.r[n as usize].log = self.r[reg_up as usize].log;
                        self.r[reg_up as usize].log = start;
                    } else {
                        self.r[n as usize].log = start;
                    }
                }
            }
            self.sweep_event(v_event, h);
        } else {
            // The new vertex is in a region which does not belong to the
            // polygon. We don't need to connect it to the rest of the mesh
            if !self.start_contour(reg_up, reg_lo, v_event) {
                self.add_right_edges(reg_up, an_edge, an_edge, NIL, true, h);
            }
        }
    }

    /// Shortcut for the start of a contour in an outside region: a vertex
    /// with exactly two edges, both leaving to the right, between the
    /// edges of reg_up and reg_lo.
    ///
    /// add_right_edges would insert a region for each edge by search, sort
    /// the two by slope, and then recheck all three new pairs of
    /// neighbours. Here the same tests are evaluated first, on endpoints
    /// loaded once, and if they show that both edges sort directly between
    /// the two existing ones and that no pair needs anything done, the two
    /// regions are linked in directly. Returns false, having changed
    /// nothing, otherwise.
    fn start_contour(&mut self, reg_up: u32, reg_lo: u32, v_event: u32) -> bool {
        let a = self.m.v[v_event as usize].an_edge;
        let b = self.m.onext(a);
        if b == a || self.m.onext(b) != a || !self.shortcuts_on() {
            return false;
        }
        let (ru, rl) = (self.r[reg_up as usize], self.r[reg_lo as usize]);
        if ru.dirty || rl.dirty || self.r[ru.next as usize].dirty {
            return false;
        }

        let up = Edge { org: self.m.org(ru.e_up), dst: self.m.dst(ru.e_up), fixable: ru.fix_upper_edge };
        let lo = Edge { org: self.m.org(rl.e_up), dst: self.m.dst(rl.e_up), fixable: rl.fix_upper_edge };
        if lo.dst == v_event {
            return false;
        }
        let (far_a, far_b) = (self.m.dst(a), self.m.dst(b));
        let ev = self.m.st(v_event);
        let (pa, pb) = (self.m.st(far_a), self.m.st(far_b));
        let (lo_org, lo_dst, up_org, up_dst) = (self.m.st(lo.org), self.m.st(lo.dst), self.m.st(up.org), self.m.st(up.dst));

        // edge_leq(lo, new edge): the event must be on or above lo, or the
        // new regions would be inserted further down
        if !on_or_above(ev, lo_dst, lo_org) {
            return false;
        }

        // edge_leq between the two new edges, which share the event as
        // their left end: order them by slope
        let a_below_b = if leq2(pa, pb) {
            sign3(ev, pa, pb) <= 0.0
        } else {
            sign3(ev, pb, pa) >= 0.0
        };
        let (top, bot, far_top, far_bot, p_top, p_bot) = if a_below_b { (b, a, far_b, far_a, pb, pa) } else { (a, b, far_a, far_b, pa, pb) };
        let e_top = Edge { org: far_top, dst: v_event, fixable: false };
        let e_bot = Edge { org: far_bot, dst: v_event, fixable: false };

        // The three pairs of neighbours, bottom to top. The middle one is
        // also the same-slope test add_right_edges makes on the way
        if !pair_is_settled(v_event, &e_bot, p_bot, ev, &lo, lo_org, lo_dst)
            || !pair_is_settled(v_event, &e_top, p_top, ev, &e_bot, p_bot, ev)
            || !pair_is_settled(v_event, &up, up_org, up_dst, &e_top, p_top, ev)
        {
            return false;
        }

        let n_top = ru.winding_number - self.m.e[top as usize].winding;
        let n_bot = n_top - self.m.e[bot as usize].winding;
        let r_bot = self.r.len() as u32;
        let r_top = r_bot + 1;
        self.r.push(Region { next: r_top, prev: reg_lo, e_up: sym(bot), winding_number: n_bot, inside: self.rule.is_inside(n_bot), sentinel: false, dirty: false, fix_upper_edge: false, log: NIL });
        self.r.push(Region { next: reg_up, prev: r_bot, e_up: sym(top), winding_number: n_top, inside: self.rule.is_inside(n_top), sentinel: false, dirty: false, fix_upper_edge: false, log: NIL });
        self.r[reg_lo as usize].next = r_bot;
        self.r[reg_up as usize].prev = r_top;
        self.m.e[sym(bot) as usize].region = r_bot;
        self.m.e[sym(top) as usize].region = r_top;
        if self.logging {
            if self.rule.is_inside(n_bot) {
                // The region under the lower edge should still be outside
                stop_logging!(self);
            } else if self.rule.is_inside(n_top) {
                self.r[r_top as usize].log = self.log_start(v_event, ev);
            }
        }
        true
    }

    /// Shortcut for the most common event: a vertex with exactly two
    /// edges, one arriving from the left (already in the dictionary) and
    /// one leaving to the right.
    ///
    /// The general code would finish the arriving edge's region, remove it
    /// from the dictionary, create a new region for the leaving edge and
    /// insert it by search, then recheck the new edge against the edges
    /// above and below. Provided the new edge sorts into the same place,
    /// the result is the old region with a new upper edge, so that is done
    /// directly; and the rechecks usually find nothing to do, which is
    /// established here from endpoints loaded once.
    ///
    /// `e_in` and `e_out` are the vertex's two edges, both with the vertex
    /// as origin; `reg` is the region whose upper edge is `e_in`. Returns
    /// false, having changed nothing, when one of the general code's
    /// special cases applies.
    fn sweep_regular_vertex<H: Handler<D>>(&mut self, v_event: u32, e_in: u32, e_out: u32, reg: u32, h: &mut H) -> bool {
        // A temporary edge directly above or below has to be reconnected
        // to this vertex, which the general code does
        let above = self.above(reg);
        let below = self.below(reg);
        let (ra, rb) = (self.r[above as usize], self.r[below as usize]);
        if ra.fix_upper_edge || rb.fix_upper_edge || rb.e_up == NIL || ra.e_up == NIL {
            return false;
        }

        // The new upper edge of the region, and the edges below and above
        let key = sym(e_out);
        let next = self.m.org(key);
        let lo = Edge { org: self.m.org(rb.e_up), dst: self.m.dst(rb.e_up), fixable: false };
        let up = Edge { org: self.m.org(ra.e_up), dst: self.m.dst(ra.e_up), fixable: false };
        let new = Edge { org: next, dst: v_event, fixable: false };
        if lo.dst == v_event {
            return false;
        }

        // The general code inserts the new edge by walking down from the
        // region above until it finds an edge the new one is not below.
        // That is edge_leq(lo, new), which for an edge leaving the event
        // asks whether the event is on or above lo
        let ev = self.m.st(v_event);
        let (lo_org, lo_dst, up_org, up_dst, nx) = (self.m.st(lo.org), self.m.st(lo.dst), self.m.st(up.org), self.m.st(up.dst), self.m.st(next));
        if !on_or_above(ev, lo_dst, lo_org) {
            return false;
        }

        // Close the region under the arriving edge and reopen it under the
        // leaving one
        let old_winding = self.r[reg as usize].winding_number;
        self.m.set_mark(e_in, old_winding);
        self.m.e[e_in as usize].region = NIL;
        self.m.e[key as usize].region = reg;

        let n = ra.winding_number - self.m.e[e_out as usize].winding;
        let inside = self.rule.is_inside(n);
        let was_dirty = self.r[reg as usize].dirty;
        let r = &mut self.r[reg as usize];
        r.e_up = key;
        r.winding_number = n;
        r.inside = inside;
        r.fix_upper_edge = false;
        if self.logging {
            if n != old_winding {
                stop_logging!(self);
            } else {
                // On the upper chain of the face below the edge, and the
                // lower chain of the face above it
                self.log_vertex(reg, v_event, ev, true);
                self.log_vertex(above, v_event, ev, false);
            }
        }

        // The region and the one above it now have a new edge between
        // them, so both pairs of neighbours have to be rechecked. Usually
        // neither needs anything done. (No region is expected to be dirty
        // on entry; if one is, the general walk deals with it.)
        let none_dirty = !was_dirty && !ra.dirty && !rb.dirty && !self.r[ra.next as usize].dirty;
        if none_dirty
            && pair_is_settled(v_event, &new, nx, ev, &lo, lo_org, lo_dst)
            && pair_is_settled(v_event, &up, up_org, up_dst, &new, nx, ev)
        {
            return true;
        }
        self.r[reg as usize].dirty = true;
        self.r[above as usize].dirty = true;
        self.walk_dirty_regions(reg, h);
        true
    }

    /// Shortcut for the end of a contour: a vertex with exactly two edges,
    /// both arriving from the left and next to each other in the
    /// dictionary.
    ///
    /// The general code finishes the two regions under those edges, checks
    /// the edges above and below (now neighbours) for an intersection,
    /// and then connects the vertex to the nearer of their right ends with
    /// a temporary edge so that it stays represented in the dictionary.
    /// The same is done here with the endpoints loaded once.
    ///
    /// `a` and `b` are the vertex's two edges and `ra`, `rb` the regions
    /// they are the upper edges of. Returns false, having changed nothing,
    /// when one of the general code's special cases applies.
    fn sweep_contour_end<H: Handler<D>>(&mut self, v_event: u32, a: u32, b: u32, ra: u32, rb: u32, h: &mut H) -> bool {
        let (e_top, e_bot, r_top, r_bot) = if self.below(ra) == rb {
            (a, b, ra, rb)
        } else if self.below(rb) == ra {
            (b, a, rb, ra)
        } else {
            return false;
        };

        let above = self.above(r_top);
        let below = self.below(r_bot);
        let (ru, rl) = (self.r[above as usize], self.r[below as usize]);
        if ru.fix_upper_edge || rl.fix_upper_edge || ru.e_up == NIL || rl.e_up == NIL {
            return false;
        }
        if ru.dirty || rl.dirty || self.r[r_top as usize].dirty || self.r[r_bot as usize].dirty || self.r[ru.next as usize].dirty {
            return false;
        }

        let up = Edge { org: self.m.org(ru.e_up), dst: self.m.dst(ru.e_up), fixable: false };
        let lo = Edge { org: self.m.org(rl.e_up), dst: self.m.dst(rl.e_up), fixable: false };
        if lo.dst == v_event {
            return false;
        }
        let ev = self.m.st(v_event);
        let (up_org, up_dst, lo_org, lo_dst) = (self.m.st(up.org), self.m.st(up.dst), self.m.st(lo.org), self.m.st(lo.dst));

        // check_for_intersect on the edges above and below must find
        // nothing: same right end, or t ranges apart, or one right end
        // clearly on its own side of the other edge
        let up_org_first = leq2(up_org, lo_org);
        let t_ranges_apart = up_org.1.min(up_dst.1) > lo_org.1.max(lo_dst.1);
        if up.dst != lo.dst && up.org != lo.org && !t_ranges_apart {
            let clear = if up_org_first {
                sign3(lo_dst, up_org, lo_org) > 0.0
            } else {
                sign3(up_dst, lo_org, up_org) < 0.0
            };
            if !clear {
                return false;
            }
        }
        // Neither of those edges may end exactly at the event
        if up_org == ev || lo_org == ev {
            return false;
        }
        // The temporary edge must sort directly above the lower edge:
        // edge_leq(lo, new), which asks whether the event is on or above lo
        if !on_or_above(ev, lo_dst, lo_org) {
            return false;
        }

        // Finish the two regions, upper first
        let (n_top, n_bot) = (self.r[r_top as usize].winding_number, self.r[r_bot as usize].winding_number);
        self.m.set_mark(e_top, n_top);
        self.m.set_mark(e_bot, n_bot);
        self.m.e[e_top as usize].region = NIL;
        self.m.e[e_bot as usize].region = NIL;

        // Connect to the closer of the two right ends
        let target = if leq2(lo_org, up_org) { self.m.lnext(sym(rl.e_up)) } else { ru.e_up };
        let e_new = self.m.connect(sym(e_top), target);
        let key = sym(e_new);
        let far = self.m.org(key);

        // One region under the temporary edge replaces the two
        let n = ru.winding_number - self.m.e[e_new as usize].winding;
        let reg = self.r.len() as u32;
        self.r.push(Region { next: above, prev: below, e_up: key, winding_number: n, inside: self.rule.is_inside(n), sentinel: false, dirty: false, fix_upper_edge: true, log: NIL });
        self.r[above as usize].prev = reg;
        self.r[below as usize].next = reg;
        self.m.e[key as usize].region = reg;
        if self.logging {
            // The face between the two edges ends here. The one below
            // them carries on under the temporary edge
            self.log_close(r_top, v_event, ev);
            let under = self.r[r_bot as usize];
            if under.inside != self.r[reg as usize].inside {
                stop_logging!(self);
            } else {
                self.r[reg as usize].log = under.log;
                self.log_vertex(reg, v_event, ev, true);
            }
            self.log_vertex(above, v_event, ev, false);
        }

        let new = Edge { org: far, dst: v_event, fixable: true };
        let p_far = self.m.st(far);
        if pair_is_settled(v_event, &new, p_far, ev, &lo, lo_org, lo_dst) && pair_is_settled(v_event, &up, up_org, up_dst, &new, p_far, ev) {
            return true;
        }
        self.r[above as usize].dirty = true;
        self.r[reg as usize].dirty = true;
        self.walk_dirty_regions(above, h);
        true
    }

    /// Does everything necessary when the sweep line crosses a vertex.
    fn sweep_event<H: Handler<D>>(&mut self, v_event: u32, h: &mut H) {
        self.event = v_event;
        self.carry = (NIL, false);

        // A vertex with exactly two edges is almost always one of three
        // simple kinds, each with a shortcut. (The third, where neither
        // edge is in the dictionary yet, is taken further down, in
        // connect_left_vertex, once the region containing it is known.)
        let a = self.m.v[v_event as usize].an_edge;
        let b = self.m.onext(a);
        if b != a && self.m.onext(b) == a && self.shortcuts_on() {
            let (ra, rb) = (self.region_of(a), self.region_of(b));
            let done = match (ra != NIL, rb != NIL) {
                (true, false) => self.sweep_regular_vertex(v_event, a, b, ra, h),
                (false, true) => self.sweep_regular_vertex(v_event, b, a, rb, h),
                (true, true) => self.sweep_contour_end(v_event, a, b, ra, rb, h),
                (false, false) => false,
            };
            if done {
                return;
            }
        }

        // Check if this vertex is the right endpoint of an edge that is
        // already in the dictionary. In that case we don't need to waste
        // time searching for the location to insert new edges
        let start = self.m.v[v_event as usize].an_edge;
        let mut e = start;
        while self.region_of(e) == NIL {
            e = self.m.onext(e);
            if e == start {
                // All edges go right -- not incident to any processed edges
                self.connect_left_vertex(v_event, h);
                return;
            }
        }

        // Processing consists of two phases: first we "finish" all the
        // active regions where both the upper and lower edges terminate at
        // the event (ie. the event is closing off these regions). We record
        // their winding numbers and delete the edges from the dictionary.
        // This takes care of all the left-going edges from the event
        let reg_up = self.top_left_region(self.region_of(e));
        let reg = self.below(reg_up);
        let e_top_left = self.e_up(reg);
        let e_bottom_left = self.finish_left_regions(reg, NIL);

        // Next we process all the right-going edges from the event. This
        // involves adding the edges to the dictionary, and creating the
        // associated active regions
        if self.m.onext(e_bottom_left) == e_top_left {
            // No right-going edges -- add a temporary "fixable" edge
            self.connect_right_vertex(reg_up, e_bottom_left, h);
        } else {
            let first = self.m.onext(e_bottom_left);
            self.add_right_edges(reg_up, first, e_top_left, e_top_left, true, h);
        }
    }

    /// Two sentinel edges, above and below all others, avoid special cases
    /// at the top and bottom of the dictionary.
    fn add_sentinel(&mut self, smin: f64, smax: f64, t: f64) {
        let e = self.m.make_edge();
        let (o, d) = (self.m.org(e), self.m.dst(e));
        self.m.v[o as usize].s = smax;
        self.m.v[o as usize].t = t;
        self.m.v[d as usize].s = smin;
        self.m.v[d as usize].t = t;
        self.event = d; // initialize it

        let reg = self.r.len() as u32;
        self.r.push(Region { next: NIL, prev: NIL, e_up: e, winding_number: 0, inside: false, sentinel: true, dirty: false, fix_upper_edge: false, log: NIL });
        self.dict_insert_before(R_HEAD, reg);
    }

    fn init_edge_dict(&mut self) {
        self.r.clear();
        self.r.reserve(32);
        self.r.push(Region { next: R_HEAD, prev: R_HEAD, e_up: NIL, winding_number: 0, inside: false, sentinel: false, dirty: false, fix_upper_edge: false, log: NIL });

        let w = self.bmax[0] - self.bmin[0];
        let hgt = self.bmax[1] - self.bmin[1];

        let smin = self.bmin[0] - w;
        let smax = self.bmax[0] + w;
        let tmin = self.bmin[1] - hgt;
        let tmax = self.bmax[1] + hgt;

        self.add_sentinel(smin, smax, tmin);
        self.add_sentinel(smin, smax, tmax);
    }

    fn done_edge_dict(&mut self) {
        loop {
            let reg = self.r[R_HEAD as usize].next;
            let e = self.e_up(reg);
            if e == NIL {
                break;
            }
            self.delete_region(reg);
            if self.r[reg as usize].sentinel {
                // The sentinel edge is not connected to anything
                self.m.delete(e);
            }
        }
    }

    /// Remove zero-length edges, and contours with fewer than 3 vertices.
    fn remove_degenerate_edges<H: Handler<D>>(&mut self, h: &mut H) {
        let mut e = self.m.link[E_HEAD as usize];
        while e != E_HEAD {
            let mut e_next = self.m.link[e as usize];
            let mut e_lnext = self.m.lnext(e);

            if self.m.vert_eq(self.m.org(e), self.m.dst(e)) && self.m.lnext(self.m.lnext(e)) != e {
                // Zero-length edge, contour has at least 3 edges
                self.splice_merge_vertices(e_lnext, e, h); // deletes e.org
                self.m.delete(e); // e is a self-loop
                e = e_lnext;
                e_lnext = self.m.lnext(e);
            }
            if self.m.lnext(e_lnext) == e {
                // Degenerate contour (one or two edges)
                if e_lnext != e {
                    if e_lnext == e_next || e_lnext == sym(e_next) {
                        e_next = self.m.link[e_next as usize];
                    }
                    self.m.delete(e_lnext);
                }
                if e == e_next || e == sym(e_next) {
                    e_next = self.m.link[e_next as usize];
                }
                self.m.delete(e);
            }
            e = e_next;
        }
    }

    /// Insert all vertices into the priority queue which determines the
    /// order in which vertices cross the sweep line. `keys_ready` says
    /// the caller has already given the queue their keys.
    fn init_priority_q(&mut self, keys_ready: bool) {
        if !keys_ready {
            self.pq.reset();
            let mut v = self.m.v[V_HEAD as usize].next;
            while v != V_HEAD {
                let p = &mut self.m.v[v as usize];
                self.pq.add_initial(p, v);
                v = p.next;
            }
        }
        self.pq.init(&self.m.v);
    }

    /// Delete any degenerate loops with only two edges. walk_dirty_regions
    /// catches almost all of these, but not the ones produced by splice
    /// operations on already-processed edges (in finish_left_regions and
    /// check_for_left_splice), where deleting the edge at the time would be
    /// dangerous because a caller may still hold it.
    fn remove_degenerate_loops(&mut self) {
        let mut pair = self.m.link[E_HEAD as usize];
        while pair != E_HEAD {
            let next = self.m.link[pair as usize];
            for e in [pair, sym(pair)] {
                if self.m.lnext(self.m.lnext(e)) == e {
                    // e.onext is the other edge of the loop, seen from the
                    // far side: the loop lies between it and e
                    let o = self.m.onext(e);
                    self.absorb_edge(sym(o), sym(e));
                    self.m.delete(e);
                    break;
                }
            }
            pair = next;
        }
    }

    /// Compute the planar arrangement specified by the contours and record
    /// the winding number of each region on its edges. Each interior
    /// region is guaranteed to be monotone. The mesh is left without faces;
    /// see `build_faces` and `render::render_loops`.
    ///
    /// `clean_input` says the caller has already established that no
    /// contour has fewer than three vertices or two equal consecutive ones,
    /// `keys_ready` that it has filled in the queue's keys (see
    /// `PriorityQ::keys_mut`).
    pub fn compute_interior<H: Handler<D>>(&mut self, clean_input: bool, keys_ready: bool, h: &mut H) {
        // Each vertex defines an event for the sweep line. Events are
        // processed in lexicographic order of (s, t)
        if !clean_input {
            self.remove_degenerate_edges(h);
        }
        self.init_priority_q(keys_ready);
        self.init_edge_dict();

        // Faces are not maintained during the sweep; see the mesh module
        self.m.faceless = true;

        self.log.clear();
        self.closed.clear();
        self.logging = self.want_log;
        #[cfg(test)]
        {
            self.logging &= self.use_log;
        }

        while let Some((s, t, v)) = self.pq.pop(&self.m.v) {
            // The queue keeps its own copy of each position
            #[cfg(test)]
            assert!(self.m.st(v) == (s, t));
            // Its handle means nothing once it is out of the queue
            self.m.v[v as usize].pq_handle = NOT_QUEUED;

            // Merge together all vertices at exactly the same location.
            // This is more efficient than processing them one at a time,
            // simplifies the code (see connect_left_degenerate), and is
            // also important for correct handling of certain degenerate
            // cases: two identical edges A and B from different contours,
            // crossed by a third edge C, would otherwise get slightly
            // different intersection points
            while let Some(v_next) = self.pq.pop_if_at(&self.m.v, s, t) {
                stop_logging!(self);
                self.m.v[v_next as usize].pq_handle = NOT_QUEUED;
                let (a, b) = (self.m.v[v as usize].an_edge, self.m.v[v_next as usize].an_edge);
                self.splice_merge_vertices(a, b, h);
            }
            self.sweep_event(v, h);
        }

        // Every inside face should have ended by now
        let mut reg = self.r[R_HEAD as usize].next;
        while reg != R_HEAD {
            self.logging &= self.r[reg as usize].log == NIL;
            reg = self.r[reg as usize].next;
        }

        let first = self.r[R_HEAD as usize].next;
        self.event = self.m.org(self.e_up(first));

        self.done_edge_dict();
    }

    /// Build the faces of the swept mesh and mark each one inside or
    /// outside. After this the mesh maintains its faces again.
    pub fn build_faces(&mut self) {
        let rule = self.rule;
        if self.m.rebuild_faces(|n| rule.is_inside(n)) {
            self.remove_degenerate_loops();
            self.m.rebuild_faces(|n| rule.is_inside(n));
        }
        self.m.faceless = false;
    }
}
