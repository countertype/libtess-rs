//! Priority queue of vertices, ordered lexicographically by (s, t).
//!
//! The vertices known before the sweep starts are sorted once into an
//! array; vertices created during the sweep (intersections) go into a
//! binary heap. Both hold each vertex's position next to its index, which
//! is sound because a queued vertex never moves.
//!
//! `Vertex::pq_handle` says where a vertex is: `NOT_QUEUED`, `SORTED`,
//! `DELETED` (removed from the sorted array before its turn), or a
//! positive heap handle. The sweep sets it back to `NOT_QUEUED` when it
//! takes a vertex out.

use crate::mesh::{Vertex, NIL};

/// A heap entry: the vertex's position, kept here so that comparisons do
/// not have to go and look at the vertex, and its handle.
#[derive(Clone, Copy)]
struct Node {
    s: f64,
    t: f64,
    handle: i32,
}

#[inline(always)]
fn node_leq(a: &Node, b: &Node) -> bool {
    a.s < b.s || (a.s == b.s && a.t <= b.t)
}

/// Binary heap with stable handles, so entries can be deleted by handle.
struct Heap {
    /// The heap itself (1-based).
    nodes: Vec<Node>,
    /// Handle -> vertex, or NIL when the handle is free.
    handle_keys: Vec<u32>,
    /// Handle -> heap position; doubles as the free-list link.
    handle_nodes: Vec<i32>,
    free_list: i32,
    size: usize,
}

impl Heap {
    fn new() -> Self {
        Heap { nodes: Vec::new(), handle_keys: Vec::new(), handle_nodes: Vec::new(), free_list: 0, size: 0 }
    }

    fn reset(&mut self) {
        // Left empty, so that a sweep with no intersections allocates
        // nothing here; `insert` sets the arrays up
        self.nodes.clear();
        self.handle_keys.clear();
        self.handle_nodes.clear();
        self.free_list = 0;
        self.size = 0;
    }

    fn float_down(&mut self, mut curr: usize) {
        let moving = self.nodes[curr];
        loop {
            let mut child = curr << 1;
            if child > self.size {
                break;
            }
            let mut c = self.nodes[child];
            if child < self.size {
                let right = self.nodes[child + 1];
                if node_leq(&right, &c) {
                    child += 1;
                    c = right;
                }
            }
            if node_leq(&moving, &c) {
                break;
            }
            self.nodes[curr] = c;
            self.handle_nodes[c.handle as usize] = curr as i32;
            curr = child;
        }
        self.nodes[curr] = moving;
        self.handle_nodes[moving.handle as usize] = curr as i32;
    }

    fn float_up(&mut self, mut curr: usize) {
        let moving = self.nodes[curr];
        loop {
            let parent = curr >> 1;
            if parent == 0 {
                break;
            }
            let p = self.nodes[parent];
            if node_leq(&p, &moving) {
                break;
            }
            self.nodes[curr] = p;
            self.handle_nodes[p.handle as usize] = curr as i32;
            curr = parent;
        }
        self.nodes[curr] = moving;
        self.handle_nodes[moving.handle as usize] = curr as i32;
    }

    /// True if the heap has an entry at or before (s, t).
    #[inline]
    fn min_leq(&self, s: f64, t: f64) -> bool {
        self.size > 0 && node_leq(&self.nodes[1], &Node { s, t, handle: 0 })
    }

    fn insert(&mut self, v: &[Vertex], key: u32) -> i32 {
        if self.nodes.is_empty() {
            // Slot 0 of each array is unused
            self.nodes.push(Node { s: 0.0, t: 0.0, handle: 0 });
            self.handle_keys.push(NIL);
            self.handle_nodes.push(0);
        }
        self.size += 1;
        let curr = self.size;

        if self.handle_keys.len() <= curr {
            self.handle_keys.resize(curr + 1, NIL);
            self.handle_nodes.resize(curr + 1, 0);
        }
        // With no handle on the free list, 1..size are all in use
        let free = if self.free_list == 0 {
            curr as i32
        } else {
            let f = self.free_list;
            self.free_list = self.handle_nodes[f as usize];
            f
        };

        let p = &v[key as usize];
        let node = Node { s: p.s, t: p.t, handle: free };
        if self.nodes.len() <= curr {
            self.nodes.push(node);
        } else {
            self.nodes[curr] = node;
        }
        self.handle_nodes[free as usize] = curr as i32;
        self.handle_keys[free as usize] = key;

        self.float_up(curr);
        free
    }

    /// Remove the smallest entry and return its position and vertex.
    fn pop(&mut self) -> Option<Key> {
        if self.size == 0 {
            return None;
        }
        let Node { s, t, handle: h_min } = self.nodes[1];
        let min = self.handle_keys[h_min as usize];

        self.nodes[1] = self.nodes[self.size];
        self.handle_nodes[self.nodes[1].handle as usize] = 1;

        self.handle_keys[h_min as usize] = NIL;
        self.handle_nodes[h_min as usize] = self.free_list;
        self.free_list = h_min;

        self.size -= 1;
        if self.size > 0 {
            self.float_down(1);
        }
        Some((s, t, min))
    }

    /// True if the smallest entry is at exactly (s, t).
    #[inline]
    fn min_is_at(&self, s: f64, t: f64) -> bool {
        self.size > 0 && self.nodes[1].s == s && self.nodes[1].t == t
    }

    fn delete(&mut self, h_curr: i32) {
        let curr = self.handle_nodes[h_curr as usize] as usize;
        self.nodes[curr] = self.nodes[self.size];
        self.handle_nodes[self.nodes[curr].handle as usize] = curr as i32;

        self.size -= 1;
        if curr <= self.size {
            if curr <= 1 || node_leq(&self.nodes[curr >> 1], &self.nodes[curr]) {
                self.float_down(curr);
            } else {
                self.float_up(curr);
            }
        }
        self.handle_keys[h_curr as usize] = NIL;
        self.handle_nodes[h_curr as usize] = self.free_list;
        self.free_list = h_curr;
    }
}

/// A vertex's position and index: (s, t, vertex). Zeros are stored as
/// +0.0 (`key` sees to that), so that `f64::total_cmp` orders keys the way
/// `<` and `==` order the coordinates.
pub type Key = (f64, f64, u32);

#[inline(always)]
pub fn key(s: f64, t: f64, vertex: u32) -> Key {
    // -0.0 + 0.0 is +0.0
    (s + 0.0, t + 0.0, vertex)
}

/// Stable sort of `keys` into `out`, descending by (s, t).
///
/// The keys are positions along the sweep axis, so they are first
/// distributed, in order, into as many buckets as there are keys according
/// to where they fall between the smallest and the largest. When the
/// vertices are spread out that leaves almost nothing to do, and the whole
/// sort takes time proportional to the number of keys however the contours
/// interleave. Keys that share a bucket (vertices at the same or nearly the
/// same position) are then sorted among themselves, which costs the usual
/// n log n within that bucket.
///
/// `s_min` and `s_max` are the smallest and largest s in `keys`.
fn sort_descending(keys: &[Key], s_min: f64, s_max: f64, out: &mut Vec<Key>, starts: &mut Vec<u32>, buckets: &mut Vec<u32>) {
    let n = keys.len();
    // Every slot is written below, so old contents need no clearing
    out.truncate(n);
    out.resize(n, (0.0, 0.0, 0));
    if n == 0 {
        return;
    }
    let range = s_max - s_min;
    // With no usable range everything goes in one bucket
    let scale = if range > 0.0 && range.is_finite() { (n - 1) as f64 / range } else { 0.0 };
    // Larger s sorts first, so it maps to the lower bucket. The mapping
    // never puts a larger s in a later bucket than a smaller one, which is
    // all the buckets need
    let bucket = |k: &Key| (((s_max - k.0) * scale) as usize).min(n - 1);

    // Counting sort by bucket: stable, so equal keys keep their order
    starts.clear();
    starts.resize(n + 1, 0);
    buckets.clear();
    buckets.extend(keys.iter().map(|k| bucket(k) as u32));
    for &b in buckets.iter() {
        starts[b as usize + 1] += 1;
    }
    // Running total kept in a register: adding each entry to the one
    // before it in place would make every step wait for the last store
    let mut total = 0;
    for count in starts.iter_mut() {
        total += *count;
        *count = total;
    }
    for (k, &b) in keys.iter().zip(buckets.iter()) {
        let slot = &mut starts[b as usize];
        out[*slot as usize] = *k;
        *slot += 1;
    }

    // starts[b] is now the end of bucket b
    let descending = |x: &Key, y: &Key| y.0.total_cmp(&x.0).then(y.1.total_cmp(&x.1));
    let mut first = 0;
    for &end in &starts[..n] {
        let end = end as usize;
        match end - first {
            0 | 1 => {}
            2 => {
                if descending(&out[first], &out[first + 1]).is_gt() {
                    out.swap(first, first + 1);
                }
            }
            _ => out[first..end].sort_by(descending),
        }
        first = end;
    }
}

/// `Vertex::pq_handle` of a vertex that is in neither the sorted array nor
/// the heap: one created by an edge split and not (or not yet) queued, or
/// one the sweep has already taken out.
pub const NOT_QUEUED: i32 = 0;
/// `Vertex::pq_handle` of a vertex that is in the sorted array.
pub const SORTED: i32 = -1;
/// `Vertex::pq_handle` of a vertex deleted from the sorted array, or
/// removed from the mesh altogether.
pub const DELETED: i32 = i32::MIN;

pub struct PriorityQ {
    heap: Heap,
    /// The vertices present before the sweep, in the order they were
    /// added.
    keys: Vec<Key>,
    /// The same, sorted descending so the minimum is at the end. A deleted
    /// vertex stays in place and is recognised by its handle.
    sorted: Vec<Key>,
    /// Entries of `sorted` not yet extracted.
    size: usize,
    sort_starts: Vec<u32>,
    sort_buckets: Vec<u32>,
    /// Smallest and largest s in `keys`.
    s_min: f64,
    s_max: f64,
}

impl PriorityQ {
    pub fn new() -> Self {
        PriorityQ { heap: Heap::new(), keys: Vec::new(), sorted: Vec::new(), size: 0, sort_starts: Vec::new(), sort_buckets: Vec::new(), s_min: f64::INFINITY, s_max: f64::NEG_INFINITY }
    }

    /// Empty the queue and start collecting the initial vertices.
    pub fn reset(&mut self) {
        self.heap.reset();
        self.keys.clear();
        self.s_min = f64::INFINITY;
        self.s_max = f64::NEG_INFINITY;
        self.size = 0;
    }

    /// Add a vertex that exists before the sweep starts. `vertex` is the
    /// index of `p`.
    #[inline]
    pub fn add_initial(&mut self, p: &mut Vertex, vertex: u32) {
        p.pq_handle = SORTED;
        self.s_min = self.s_min.min(p.s);
        self.s_max = self.s_max.max(p.s);
        self.keys.push(key(p.s, p.t, vertex));
    }

    /// For a caller that adds the initial vertices itself: it pushes their
    /// keys (made with `key`) here, gives each vertex the handle `SORTED`,
    /// and reports the range of s with `set_range`.
    pub fn keys_mut(&mut self) -> &mut Vec<Key> {
        &mut self.keys
    }

    pub fn set_range(&mut self, s_min: f64, s_max: f64) {
        self.s_min = s_min;
        self.s_max = s_max;
    }

    /// Call once after the initial vertices are added. A vertex removed
    /// from the mesh since it was added is passed over.
    pub fn init(&mut self, v: &[Vertex]) {
        // Stable sort, descending by s then t: vertices with equal
        // coordinates stay in the order they were added. That order decides
        // which of several coincident vertices survives when they are merged
        sort_descending(&self.keys, self.s_min, self.s_max, &mut self.sorted, &mut self.sort_starts, &mut self.sort_buckets);
        self.size = self.sorted.len();
        self.skip_deleted(v);
    }

    /// Add a vertex created during the sweep. Returns its handle.
    pub fn insert(&mut self, v: &[Vertex], vertex: u32) -> i32 {
        self.heap.insert(v, vertex)
    }

    /// Remove the smallest vertex and return its position and index.
    #[inline]
    pub fn pop(&mut self, v: &[Vertex]) -> Option<Key> {
        if self.size == 0 {
            return self.heap.pop();
        }
        let top = self.sorted[self.size - 1];
        if self.heap.min_leq(top.0, top.1) {
            return self.heap.pop();
        }
        self.size -= 1;
        self.skip_deleted(v);
        Some(top)
    }

    /// Remove the smallest vertex if it is at exactly (s, t), and return
    /// its index.
    #[inline]
    pub fn pop_if_at(&mut self, v: &[Vertex], s: f64, t: f64) -> Option<u32> {
        let in_heap = match self.size {
            0 => true,
            size => self.heap.min_leq(self.sorted[size - 1].0, self.sorted[size - 1].1),
        };
        if in_heap {
            if !self.heap.min_is_at(s, t) {
                return None;
            }
            return self.heap.pop().map(|k| k.2);
        }
        let top = self.sorted[self.size - 1];
        if top.0 != s || top.1 != t {
            return None;
        }
        self.size -= 1;
        self.skip_deleted(v);
        Some(top.2)
    }

    /// Remove a vertex that has not been extracted yet.
    pub fn delete(&mut self, v: &mut [Vertex], vertex: u32) {
        let handle = v[vertex as usize].pq_handle;
        if handle == NOT_QUEUED {
            // Nothing to remove. (Passing this to the heap would corrupt it:
            // 0 is not a handle the heap ever gives out.)
            return;
        }
        if handle > 0 {
            self.heap.delete(handle);
            v[vertex as usize].pq_handle = NOT_QUEUED;
            return;
        }
        v[vertex as usize].pq_handle = DELETED;
        // The top of the sorted array must never be a deleted entry: `pop`
        // and `pop_if_at` read it without checking
        self.skip_deleted(v);
    }

    #[inline]
    fn skip_deleted(&mut self, v: &[Vertex]) {
        while self.size > 0 && v[self.sorted[self.size - 1].2 as usize].pq_handle == DELETED {
            self.size -= 1;
        }
    }
}
