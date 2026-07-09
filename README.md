# Particle Islands

Simulation-island decomposition for particle systems. One header, one
technique, no dependencies.

Given `n` points and an interaction radius, `decompose()` partitions
them into **islands**: groups transitively connected at that radius
(two points share an island iff a chain of points, each pair within
`radius`, links them). This is the rigid-body-engine "simulation
island" concept (Box2D / Bullet island management) applied to
particles.

What you do with the islands is your policy, not this library's —
typical uses in SPH/FLIP solvers:

- **Per-island neighbor grids / solves**: a dense uniform grid over one
  island is always compact (islands are radius-connected), so a few
  scattered stray particles can no longer explode a global grid's cell
  count.
- **Sleeping**: put a whole island to rest when every member is still.
- **Spray culling**: islands below a handful of members have no
  meaningful pressure — integrate them ballistically.

## API

```
#include "particle_islands.hpp"

particle_islands::Islands isl =
    particle_islands::decompose(xyz /* n×3 floats */, n, radius);

isl.label[i];    // island id of point i, dense ids in [0, isl.count)
isl.count;       // number of islands
isl.size[k];     // members of island k
isl.aabbMin[k];  // tight bounds of island k (xyz)
isl.aabbMax[k];
```

Island ids are assigned by first appearance in input order —
**deterministic**: the same input always produces the same labels.

## Implementation & complexity

Points are radix-sorted into a compact uniform grid (cell edge =
radius), with positions reordered into SoA arrays so every cell is a
contiguous, vectorization-friendly slice. Candidate cell pairs come
from a 13-offset half stencil resolved by monotone merge cursors over
the sorted cell keys — no per-cell hashing or binary search. An
intra-cell pre-pass plus a merged-cell shortcut (pair tests between
cells already known to share one component are provably no-ops) elide
almost all distance tests inside dense blobs. Union-find with path
halving merges the surviving pairs. Expected `O(n·k)` time for mean
neighbor count `k`, `O(n)` memory. CPU-only, C++17, single
translation-unit friendly (everything `inline`).

Limits: coordinates must lie within ±2²⁰ grid cells of the origin per
axis (asserted in debug builds); NaN/Inf positions are undefined —
scrub inputs first.

## Benchmark

Portable (standard library only, `std::chrono` timing — Linux, macOS,
Windows, any architecture):

```
c++ -std=c++17 -O2 -DNDEBUG -o bench bench/bench_islands.cpp && ./bench
```

MSVC: `cl /std:c++17 /O2 /DNDEBUG /EHsc bench\bench_islands.cpp`.
Sizes can be passed as arguments (`./bench 100000 1000000`). Three
deterministic distributions per size: `droplets` (dense SPH-like
blobs), `mixed` (85% blobs + 15% spray), `spray` (sparse uniform, ~1
point per cell). On an Apple M2 Pro (clang 15, `-O2`) throughput is
roughly 13–22 M points/s across cases at n = 10k–500k.

## Tests

```
c++ -std=c++17 -O2 -o test tests/test_islands.cpp && ./test
```

Covers empty/degenerate input, blob merge/split, exact-radius edges,
negative-coordinate cells, determinism, and a randomized cross-check
against a brute-force O(n²) reference.

I've corrected the grammar. If you'd like, I can also make it more formal, more casual, shorter, friendlier, or more natural.