# libtess

Polygon tessellation in Rust: a fast implementation of libtess, the SGI GLU tessellator by Eric Veach

libtess turns any set of closed contours into triangles or boundary loops, including the inputs simpler triangulators reject or get wrong:

- contours that cross themselves or each other (self-intersections)
- holes and islands nested to any depth
- coincident vertices, repeated points and collinear runs
- five winding rules for deciding what is inside

The library has no dependencies and no `unsafe` code

## Example

```rust
use libtess::{Tessellator, WindingRule};

// A square with a square hole: one contour for each. The hole runs the
// other way round, so it is a hole under the non-zero rule too
let contours = [
    vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
    vec![[1.0, 1.0], [1.0, 3.0], [3.0, 3.0], [3.0, 1.0]],
];
let (mut points, mut indices) = (Vec::new(), Vec::new());

let mut tess = Tessellator::new();
tess.set_winding_rule(WindingRule::NonZero); // the default is Odd
tess.triangulate(&contours, &mut points, &mut indices).unwrap();

// indices now holds 8 triangles, three indices each, into points
assert_eq!(indices.len(), 24);
```

`points` receives the input points in order, then one point for each place where edges cross. Calling `triangulate` again with the same tessellator and vectors reuses their memory

## Removing overlaps

`outline` takes the same input and gives the boundary of the filled region as loops, with overlapping contours merged and crossings resolved. Triangulating those loops gives triangles that use only the boundary's corners:

```rust
use libtess::{Outline, Tessellator, WindingRule};

// Two overlapping squares
let contours = [
    vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
    vec![[2.0, 2.0], [6.0, 2.0], [6.0, 6.0], [2.0, 6.0]],
];
let (mut points, mut indices, mut outline) = (Vec::new(), Vec::new(), Outline::default());

let mut tess = Tessellator::new();
tess.set_winding_rule(WindingRule::NonZero);
tess.outline(&contours, &mut points, &mut outline).unwrap();

// One loop of eight corners
let loops: Vec<Vec<[f64; 2]>> = outline
    .loops()
    .map(|l| l.iter().map(|&i| points[i as usize]).collect())
    .collect();
assert_eq!((loops.len(), loops[0].len()), (1, 8));

// 6 triangles; triangulating the two squares directly gives 10
tess.triangulate(&loops, &mut points, &mut indices).unwrap();
assert_eq!(indices.len(), 6 * 3);
```

Outer loops run counter-clockwise and holes clockwise

## Your own vertex data

`triangulate` is built on a lower-level interface, which is the one to use for vertices that carry more than a position, for 3D input, or for boundary output. Each vertex is given with a value of your choosing, and the tessellator hands those values back through a `Handler`:

```rust
use libtess::{Handler, Tessellator};

/// Collects triangles as indices into `points`
struct Mesh {
    points: Vec<[f64; 2]>,
    indices: Vec<u32>,
}

impl Handler<u32> for Mesh {
    fn vertex(&mut self, index: &u32) {
        self.indices.push(*index);
    }

    // Called where edges cross or vertices coincide, to name the new vertex
    fn combine(&mut self, coords: [f64; 3], _sources: [Option<&u32>; 4], _weights: [f64; 4]) -> Option<u32> {
        self.points.push([coords[0], coords[1]]);
        Some(self.points.len() as u32 - 1)
    }
}

let contour = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
let mut mesh = Mesh { points: contour.to_vec(), indices: Vec::new() };

let mut tess = Tessellator::new();
tess.set_normal(0.0, 0.0, 1.0); // 2D input: skips working out the plane
tess.begin_polygon();
tess.begin_contour();
for (i, p) in contour.iter().enumerate() {
    tess.vertex([p[0], p[1], 0.0], i as u32);
}
tess.end_contour();
tess.end_polygon(&mut mesh);

assert_eq!(mesh.indices.len(), 6);
```

| Method | Called |
|---|---|
| `vertex` | For each output vertex. Every three form one counter-clockwise triangle |
| `combine` | When the tessellator needs a vertex that was not in the input: where two edges cross (four sources, with weights) or where vertices coincide (two sources). Return the value for it |
| `begin`, `end` | Around each group of output: once for triangles, once per loop in boundary mode |
| `edge_flag` | With `set_edge_flags(true)`: says which triangle edges lie on the polygon's boundary |
| `error` | For calls out of order, coordinates out of range, NaN, or a crossing that `combine` declined |

Implement `vertex` and `combine`; the rest are optional. `combine` supplies the value for a vertex the tessellator creates where edges cross. If it returns `None` there, the polygon reports an error and produces no triangles

Other settings: `set_winding_rule` (odd, non-zero, positive, negative, absolute value at least two), `set_boundary_only` (outline of the filled region as loops), and `set_normal` (the plane of 3D input; leave it unset to have it estimated)

## Differences from GLU

- Callbacks are the methods of one handler passed to `end_polygon`. Errors from earlier calls are delivered then, before the output
- `begin_polygon` while a polygon is open drops the open one and reports an error. GLU tessellates it first
- NaN coordinates are an error and the polygon produces nothing
- `combine` has to be implemented. In GLU the callback is optional
- Edge flags are switched on with a setting, not by registering a callback
- Triangles come out in a different order. The order is not something to rely on: it depends on details of the input and may change between versions

## Speed

Measured against three other libraries, on the same inputs in the same process, taking medians. Every library makes a new tessellator for each call. The figures are how many times longer the other library takes, so above 1 means libtess is faster

- **libtess2**: the original C library, called directly (built with 32-bit floats, its default)
- **tess2-rust**: a Rust port of libtess2
- **earcut**: the Rust `earcut` crate, an ear-clipping triangulator

| Input | libtess2 (C) | tess2-rust | earcut |
|---|---|---|---|
| Glyph with a hole, 60 vertices | 3.6x | 5.0x | 1.2x |
| Outline, 104 vertices | 3.1x | 4.9x | 0.9x |
| Glyph, 381 vertices, 4 contours | 3.6x | 5.8x | 1.5x |
| Map tile, 475 vertices, 78 contours | 2.1x | 4.2x | not possible |
| Star, 7,000 vertices | 4.5x | 5.6x | 11x |
| Grid of 900 contours, 10,800 vertices | 9.0x | 11.9x | 0.3x |
| Self-intersecting scribble, 150 vertices | 2.3x | 5.7x | not possible |

Earcut does a narrower job, which is why its column reads differently:

- It takes one outer ring and its holes per call, with nothing crossing or overlapping. The map tile's outlines overlap and the scribble crosses itself, so it cannot do those
- Contours have to be sorted into rings and holes for it first. That was done beforehand and its time is not counted. The 381-vertex glyph is two such polygons, and the grid is 900, each a separate call
- It is quick on small polygons and slows down faster than linearly as they grow
- On many small separate polygons it is well ahead. With every object reused, 900 twelve-vertex polygons take earcut 0.11 ms, libtess 0.50 ms called once for each, and libtess 0.59 ms given all of them in one call. If the shapes are known to be separate, one call each is the better way to use libtess

In the table, libtess makes a new tessellator for every call. Reusing one is quicker: its time drops by up to a further 1.3x on these inputs, so each figure above grows by that much

## Limits

- Coordinates beyond 1e150 in magnitude are clamped, with an error
- Shapes so small that products of coordinate differences underflow (around 1e-160 and below) may produce no output
- A polygon is limited to about two thousand million edges, counting those added where edges cross. Beyond that the tessellator panics
- Time grows with the number of edges crossing the sweep line at once: each new contour searches them linearly. With 900 contours side by side it is about a tenth of the time

## Licence

SGI Free Software License B, version 2.0. See [LICENSE](LICENSE)

Derived from the OpenGL Sample Implementation, version 1.2.1 (Silicon Graphics, 1991-2000). Port maintained by [@jpt](https://github.com/jpt)
