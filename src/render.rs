//! Output: turning the swept mesh into triangles or boundary loops.

use crate::mesh::{sym, Mesh, Pt, DEAD, E_HEAD, F_HEAD, NIL, NO_MARK};
use crate::{Handler, Primitive};

/// Buffers reused across faces and polygons.
#[derive(Default)]
pub struct Scratch {
    verts: Vec<u32>,
    /// Vertices of every inside loop, one loop after another.
    loop_verts: Vec<u32>,
    /// End of each loop in `loop_verts`.
    loop_ends: Vec<u32>,
    /// Positions of one loop's vertices, in loop order.
    pts: Vec<Pt>,
    /// The same vertices ordered right to left.
    merged: Vec<Corner>,
    /// Indices into `merged`.
    stack: Vec<u32>,
}

/// A vertex of a monotone loop, with everything the triangulation reads.
/// (Aligned so that its size is a power of two; see the check below it.)
#[derive(Clone, Copy)]
#[repr(align(32))]
pub struct Corner {
    pub s: f64,
    pub t: f64,
    pub vertex: u32,
    /// In a face record kept by the sweep: the entry before this one, or
    /// NIL. Not used otherwise.
    pub prev: u32,
    /// In the sequence handed to the triangulation: the sink's token for
    /// this vertex (see `Sink::token`). Not used in a face record.
    pub token: u32,
    /// On the upper chain (the two end vertices count as upper).
    pub upper: bool,
}

const _: () = assert!(std::mem::size_of::<Corner>() == 32);

/// Twice the signed area of the triangle abc.
#[inline(always)]
fn corner_cross(a: &Corner, b: &Corner, c: &Corner) -> f64 {
    a.s * (b.t - c.t) + b.s * (c.t - a.t) + c.s * (a.t - b.t)
}

/// Receives the triangles of the inside regions.
///
/// A vertex is usually a corner of several triangles, so its caller data
/// is looked up once, when its face is laid out, and exchanged for a
/// token: whatever 32-bit value lets the sink emit the vertex later.
/// `triangle` then gets three tokens. A triangle with a corner that has
/// no caller data is dropped whole. (That does not happen in a run that
/// gets as far as output: every vertex the sweep keeps has data from the
/// caller or from `Handler::combine`.)
///
/// User handlers are reached through `ViaHandler`, whose token is the
/// vertex itself and which turns a triangle into three `Handler::vertex`
/// calls. `Tessellator::triangulate` supplies its own sink, whose token
/// is the output index, so a triangle is three indices appended.
pub trait Sink<D> {
    fn begin(&mut self);
    fn token(&mut self, vertex: u32, data: Option<&D>) -> u32;
    /// `data` is the caller data of every vertex, by vertex.
    fn triangle(&mut self, data: &[Option<D>], a: u32, b: u32, c: u32);
    fn end(&mut self);
}

pub struct ViaHandler<'a, H>(pub &'a mut H);

impl<D, H: Handler<D>> Sink<D> for ViaHandler<'_, H> {
    fn begin(&mut self) {
        self.0.begin(Primitive::Triangles);
    }
    #[inline(always)]
    fn token(&mut self, vertex: u32, _data: Option<&D>) -> u32 {
        vertex
    }
    #[inline(always)]
    fn triangle(&mut self, data: &[Option<D>], a: u32, b: u32, c: u32) {
        if let (Some(a), Some(b), Some(c)) = (&data[a as usize], &data[b as usize], &data[c as usize]) {
            self.0.vertex(a);
            self.0.vertex(b);
            self.0.vertex(c);
        }
    }
    fn end(&mut self) {
        self.0.end();
    }
}

#[inline(always)]
fn emit<D, H: Handler<D>>(m: &Mesh<D>, h: &mut H, v: u32) {
    if let Some(d) = m.data[v as usize].as_ref() {
        h.vertex(d);
    }
}

#[inline(always)]
fn cross<D>(m: &Mesh<D>, a: u32, b: u32, c: u32) -> f64 {
    let (a, b, c) = (&m.v[a as usize], &m.v[b as usize], &m.v[c as usize]);
    a.s * (b.t - c.t) + b.s * (c.t - a.t) + c.s * (a.t - b.t)
}

/// Emit a triangle counter-clockwise, given its corners' tokens and its
/// signed area.
#[inline(always)]
fn emit_tri_cross<D, S: Sink<D>>(m: &Mesh<D>, h: &mut S, a: u32, b: u32, c: u32, cross: f64) {
    let (b, c) = if cross >= 0.0 { (b, c) } else { (c, b) };
    h.triangle(&m.data, a, b, c);
}

/// Emit the triangle of three vertices.
#[inline(always)]
fn emit_tri<D, S: Sink<D>>(m: &Mesh<D>, h: &mut S, a: u32, b: u32, c: u32) {
    let x = cross(m, a, b, c);
    let mut token = |v: u32| h.token(v, m.data[v as usize].as_ref());
    let (a, b, c) = (token(a), token(b), token(c));
    emit_tri_cross(m, h, a, b, c, x);
}

/// Triangulate every inside (monotone) face with the standard stack
/// algorithm and emit the triangles directly. The mesh is not modified.
pub fn render_monotone_direct<D, S: Sink<D>>(m: &Mesh<D>, sc: &mut Scratch, h: &mut S) {
    let mut began = false;
    let mut f = m.f[F_HEAD as usize].next;
    while f != F_HEAD {
        if m.f[f as usize].inside {
            if !began {
                h.begin();
                began = true;
            }
            emit_monotone_face(m, sc, f, h);
        }
        f = m.f[f as usize].next;
    }
    if began {
        h.end();
    }
}

/// Triangulate the inside loops and emit the triangles, straight from the
/// mesh a faceless sweep left behind, without building faces. This is the
/// output path when the sweep's face records are not usable (see
/// `render_logs`).
///
/// Each loop is walked once: its vertices are collected and its winding
/// number is read from the latest mark on its edges. Nothing is emitted
/// until every loop has been classified. Returns false, having emitted
/// nothing, if some loop carries no mark: its winding number then has to
/// come from a neighbouring loop, which `Mesh::rebuild_faces` works out.
///
/// A loop of two edges encloses nothing and is skipped. Collapsing it, as
/// the face-based path does, leaves the vertices and the marks of the
/// loops around it unchanged.
pub fn render_loops<D, S: Sink<D>>(m: &mut Mesh<D>, sc: &mut Scratch, inside: impl Fn(i32) -> bool, h: &mut S) -> bool {
    // Half-edges are ticked off as their loop is walked
    let stamp = m.new_stamp();
    // Held locally while the loops are collected, so that the compiler
    // can see nothing else writes to them
    let mut loop_verts = std::mem::take(&mut sc.loop_verts);
    let mut loop_ends = std::mem::take(&mut sc.loop_ends);
    loop_verts.clear();
    loop_ends.clear();
    loop_verts.reserve(m.e.len());

    // Every half-edge in turn, by index: following the edge list would
    // make each step wait for the one before. The first pair is the list
    // head
    let mut complete = true;
    for start in 2..m.e.len() as u32 {
        let he = &m.e[start as usize];
        if he.lface == stamp || he.mark == DEAD {
            continue;
        }
        let first = loop_verts.len();
        let mut winding = NO_MARK;
        let mut latest = 0;
        let mut e = start;
        loop {
            let he = &mut m.e[e as usize];
            he.lface = stamp;
            loop_verts.push(he.org);
            if he.mark != NO_MARK && he.mark_seq > latest {
                winding = he.mark;
                latest = he.mark_seq;
            }
            e = he.lnext;
            if e == start {
                break;
            }
        }
        let n = loop_verts.len() - first;
        if n < 3 {
            loop_verts.truncate(first);
        } else if winding == NO_MARK {
            complete = false;
            break;
        } else if inside(winding) {
            loop_ends.push(loop_verts.len() as u32);
        } else {
            loop_verts.truncate(first);
        }
    }

    if complete && !loop_ends.is_empty() {
        h.begin();
        let mut first = 0;
        for &end in &loop_ends {
            emit_monotone(m, sc, &loop_verts[first..end as usize], h);
            first = end as usize;
        }
        h.end();
    }
    sc.loop_verts = loop_verts;
    sc.loop_ends = loop_ends;
    complete
}

fn emit_monotone_face<D, S: Sink<D>>(m: &Mesh<D>, sc: &mut Scratch, face: u32, h: &mut S) {
    // Collect boundary vertices
    let mut verts = std::mem::take(&mut sc.verts);
    verts.clear();
    let start = m.f[face as usize].an_edge;
    let mut e = start;
    loop {
        verts.push(m.org(e));
        e = m.lnext(e);
        if e == start {
            break;
        }
    }
    emit_monotone(m, sc, &verts, h);
    sc.verts = verts;
}

/// Triangulate one monotone loop, given its vertices in order, with the
/// standard stack algorithm.
fn emit_monotone<D, S: Sink<D>>(m: &Mesh<D>, sc: &mut Scratch, verts: &[u32], h: &mut S) {
    let n = verts.len();
    if n < 3 {
        return;
    }
    if n == 3 {
        emit_tri(m, h, verts[0], verts[1], verts[2]);
        return;
    }

    // Positions, gathered once so the passes below read them in order
    sc.pts.clear();
    sc.pts.extend(verts.iter().map(|&v| m.st(v)));
    let pts = &sc.pts[..n];

    // Find the rightmost and leftmost vertices
    let mut right_idx = 0;
    let mut left_idx = 0;
    let mut rv = pts[0];
    let mut lv = rv;
    for (i, &v) in pts.iter().enumerate().skip(1) {
        if v.0 > rv.0 || (v.0 == rv.0 && v.1 > rv.1) {
            right_idx = i;
            rv = v;
        }
        if v.0 < lv.0 || (v.0 == lv.0 && v.1 <= lv.1) {
            left_idx = i;
            lv = v;
        }
    }
    if right_idx == left_idx {
        return;
    }

    // Merge the two chains into one right-to-left sequence. The upper
    // chain runs forward from the rightmost vertex, the lower backward
    sc.merged.clear();
    sc.merged.resize(n, Corner { s: 0.0, t: 0.0, vertex: 0, prev: NIL, token: NIL, upper: false });
    let merged = &mut sc.merged[..n];
    let mut corner = |i: usize, upper: bool| Corner { s: pts[i].0, t: pts[i].1, vertex: verts[i], prev: NIL, token: h.token(verts[i], m.data[verts[i] as usize].as_ref()), upper };
    let after = |i: usize| if i + 1 == n { 0 } else { i + 1 };
    let before = |i: usize| if i == 0 { n - 1 } else { i - 1 };

    merged[0] = corner(right_idx, true);
    merged[n - 1] = corner(left_idx, true);
    let mut ui = after(right_idx);
    let mut li = before(right_idx);
    // Every vertex but the two ends is taken exactly once
    for slot in &mut merged[1..n - 1] {
        let take_upper = if ui == left_idx {
            false
        } else if li == left_idx {
            true
        } else {
            let (u, l) = (pts[ui], pts[li]);
            u.0 > l.0 || (u.0 == l.0 && u.1 > l.1)
        };
        *slot = corner(if take_upper { ui } else { li }, take_upper);
        (ui, li) = if take_upper { (after(ui), li) } else { (ui, before(li)) };
    }
    triangulate_merged(m, &sc.merged[..n], &mut sc.stack, h);
}

/// Triangulate a monotone loop, given its vertices ordered right to left,
/// with the standard stack algorithm.
fn triangulate_merged<D, S: Sink<D>>(m: &Mesh<D>, merged: &[Corner], stack: &mut Vec<u32>, h: &mut S) {
    let n = merged.len();
    if n < 3 {
        return;
    }

    // The stack is never deeper than the sequence is long
    stack.clear();
    stack.resize(n, 0);
    let stack = &mut stack[..];
    stack[1] = 1;
    let mut depth = 2;

    for j in 2..n - 1 {
        let cj = &merged[j];
        if cj.upper != merged[stack[depth - 1] as usize].upper {
            // Different chain: pop everything, emitting a fan
            while depth > 1 {
                let (v, below) = (&merged[stack[depth - 1] as usize], &merged[stack[depth - 2] as usize]);
                depth -= 1;
                emit_tri_cross(m, h, cj.token, v.token, below.token, corner_cross(cj, v, below));
            }
            stack[0] = j as u32 - 1;
        } else {
            // Same chain: pop while the diagonal is inside the polygon
            while depth > 1 {
                let (last, below) = (&merged[stack[depth - 1] as usize], &merged[stack[depth - 2] as usize]);
                let x = corner_cross(cj, last, below);
                let valid = if cj.upper { x <= 0.0 } else { x >= 0.0 };
                if !valid {
                    break;
                }
                emit_tri_cross(m, h, cj.token, last.token, below.token, x);
                depth -= 1;
            }
        }
        stack[depth] = j as u32;
        depth += 1;
    }

    // The last (leftmost) vertex connects to whatever remains on the stack
    let cj = &merged[n - 1];
    while depth > 1 {
        let (v, below) = (&merged[stack[depth - 1] as usize], &merged[stack[depth - 2] as usize]);
        depth -= 1;
        emit_tri_cross(m, h, cj.token, v.token, below.token, corner_cross(cj, v, below));
    }
}

/// Triangulate the inside faces from the records the sweep kept of them
/// (see `sweep::Core::log`): `closed` holds the last entry of each
/// finished face, and following `prev` from it gives the face's vertices
/// from right to left, which is the order the triangulation works in.
pub fn render_logs<D, S: Sink<D>>(m: &Mesh<D>, sc: &mut Scratch, log: &[Corner], closed: &[u32], h: &mut S) {
    if closed.is_empty() {
        return;
    }
    h.begin();
    for &last in closed {
        sc.merged.clear();
        let mut i = last;
        while i != NIL {
            let corner = log[i as usize];
            // A record lists its face's vertices strictly right to left.
            // One out of place means the sweep missed a vertex or noted
            // one twice
            debug_assert!(sc.merged.last().is_none_or(|p: &Corner| p.s > corner.s || (p.s == corner.s && p.t > corner.t)), "a face record is out of order");
            i = corner.prev;
            sc.merged.push(Corner { token: h.token(corner.vertex, m.data[corner.vertex as usize].as_ref()), ..corner });
        }
        triangulate_merged(m, &sc.merged, &mut sc.stack, h);
    }
    h.end();
}

/// Reset edge windings so that only the boundary between inside and
/// outside carries a winding, deleting all other edges if asked.
pub fn set_winding_number<D>(m: &mut Mesh<D>, value: i32, keep_only_boundary: bool) {
    let mut e = m.link[E_HEAD as usize];
    while e != E_HEAD {
        let e_next = m.link[e as usize];
        let in_left = m.f[m.lface(e) as usize].inside;
        let in_right = m.f[m.lface(sym(e)) as usize].inside;
        if in_right != in_left {
            // Boundary edge (one side interior, one exterior)
            m.e[e as usize].winding = if in_left { value } else { -value };
        } else if !keep_only_boundary {
            m.e[e as usize].winding = 0;
        } else {
            m.delete(e);
        }
        e = e_next;
    }
}

/// Emit each inside face as a line loop.
pub fn render_boundary<D, H: Handler<D>>(m: &Mesh<D>, h: &mut H) {
    let mut f = m.f[F_HEAD as usize].next;
    while f != F_HEAD {
        if m.f[f as usize].inside {
            h.begin(Primitive::LineLoop);
            let start = m.f[f as usize].an_edge;
            let mut e = start;
            loop {
                emit(m, h, m.org(e));
                e = m.lnext(e);
                if e == start {
                    break;
                }
            }
            h.end();
        }
        f = m.f[f as usize].next;
    }
}

/// Split one monotone face into triangles by adding edges to the mesh
/// (Preparata and Shamos). Two chains, upper and lower, are processed right
/// to left; after each vertex the untessellated part has one chain that is
/// a single edge and one that is concave.
fn tessellate_mono_region<D>(m: &mut Mesh<D>, face: u32) {
    let mut up = m.f[face as usize].an_edge;
    if m.lnext(up) == up || m.lnext(m.lnext(up)) == up {
        return;
    }

    while m.vert_leq(m.dst(up), m.org(up)) {
        up = sym(m.onext(up));
    }
    while m.vert_leq(m.org(up), m.dst(up)) {
        up = m.lnext(up);
    }

    let mut lo = sym(m.onext(up));

    while m.lnext(up) != lo {
        if m.vert_leq(m.dst(up), m.org(lo)) {
            // up.dst is on the left -- safe to fan triangles from lo.org
            while m.lnext(lo) != up && (m.edge_goes_left(m.lnext(lo)) || m.edge_sign(m.org(lo), m.dst(lo), m.dst(m.lnext(lo))) <= 0.0) {
                let l = m.lnext(lo);
                lo = sym(m.connect(l, lo));
            }
            lo = sym(m.onext(lo));
        } else {
            // lo.org is on the left -- fan triangles from up.dst
            while m.lnext(lo) != up && (m.edge_goes_right(sym(m.onext(up))) || m.edge_sign(m.dst(up), m.org(up), m.org(sym(m.onext(up)))) >= 0.0) {
                let p = sym(m.onext(up));
                up = sym(m.connect(up, p));
            }
            up = m.lnext(up);
        }
    }

    // lo.org == up.dst == the leftmost vertex; fan the remainder
    if m.lnext(lo) == up {
        return;
    }
    while m.lnext(m.lnext(lo)) != up {
        let l = m.lnext(lo);
        lo = sym(m.connect(l, lo));
    }
}

/// Triangulate every inside face in the mesh itself.
pub fn tessellate_interior<D>(m: &mut Mesh<D>) {
    let mut f = m.f[F_HEAD as usize].next;
    while f != F_HEAD {
        let next = m.f[f as usize].next;
        if m.f[f as usize].inside {
            tessellate_mono_region(m, f);
        }
        f = next;
    }
}

/// Emit the triangles of a mesh already triangulated by
/// `tessellate_interior`, reporting which edges lie on the boundary.
pub fn render_mesh<D, H: Handler<D>>(m: &Mesh<D>, h: &mut H) {
    let mut began = false;
    let mut edge_state: i32 = -1;

    let mut f = m.f[F_HEAD as usize].prev;
    while f != F_HEAD {
        if m.f[f as usize].inside {
            if !began {
                h.begin(Primitive::Triangles);
                began = true;
            }
            let start = m.f[f as usize].an_edge;
            let mut e = start;
            loop {
                let right = m.lface(sym(e));
                let new_state = if right == NIL || !m.f[right as usize].inside { 1 } else { 0 };
                if edge_state != new_state {
                    edge_state = new_state;
                    h.edge_flag(edge_state != 0);
                }
                emit(m, h, m.org(e));
                e = m.lnext(e);
                if e == start {
                    break;
                }
            }
        }
        f = m.f[f as usize].prev;
    }
    if began {
        h.end();
    }
}
