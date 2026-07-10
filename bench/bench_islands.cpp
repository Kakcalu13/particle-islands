// Throughput benchmark for particle_islands::decompose. Portable
// C++17 (Linux / macOS / Windows, any architecture): standard library
// only, timing via std::chrono::steady_clock.
//
//   c++ -std=c++17 -O2 -DNDEBUG -o bench bench/bench_islands.cpp
//   cl /std:c++17 /O2 /DNDEBUG /EHsc bench\bench_islands.cpp   (MSVC)
//
// Timing uses the reusable-Workspace overload (steady-state, zero
// per-call allocations) — the calling pattern of a per-frame solver.
//
// Three distributions at each size, chosen to stress different paths:
//   droplets — dense SPH-like blobs, ~8 points per grid cell
//              (pair-test and merged-cell-shortcut heavy)
//   mixed    — 85% droplets + 15% scattered spray
//   spray    — sparse uniform, ~1 point per cell (cell-count heavy)
// Point sets are seeded deterministically; pass sizes as arguments to
// override the defaults, e.g.  ./bench 100000 1000000
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../particle_islands.hpp"

static const float R = 0.1f;

// Dense blobs: jittered grids at 0.5*R spacing around random centers.
static std::vector<float> makeDroplets(int n, std::mt19937& rng) {
    std::vector<float> p;
    p.reserve(static_cast<size_t>(n) * 3);
    std::uniform_real_distribution<float> C(-20.0f, 20.0f);
    std::uniform_real_distribution<float> J(-0.02f * R, 0.02f * R);
    const int edge = 16;   // ~4k points per blob
    while (static_cast<int>(p.size() / 3) < n) {
        const float cx = C(rng), cy = C(rng), cz = C(rng);
        for (int x = 0; x < edge && static_cast<int>(p.size() / 3) < n; ++x)
            for (int y = 0; y < edge && static_cast<int>(p.size() / 3) < n; ++y)
                for (int z = 0; z < edge && static_cast<int>(p.size() / 3) < n; ++z) {
                    p.push_back(cx + x * 0.5f * R + J(rng));
                    p.push_back(cy + y * 0.5f * R + J(rng));
                    p.push_back(cz + z * 0.5f * R + J(rng));
                }
    }
    return p;
}

static std::vector<float> makeMixed(int n, std::mt19937& rng) {
    std::vector<float> p = makeDroplets((n * 85) / 100, rng);
    std::uniform_real_distribution<float> U(-25.0f, 25.0f);
    while (static_cast<int>(p.size() / 3) < n) {
        p.push_back(U(rng)); p.push_back(U(rng)); p.push_back(U(rng));
    }
    return p;
}

static std::vector<float> makeSpray(int n, std::mt19937& rng) {
    const float box = 5.0f * R * std::cbrt(static_cast<float>(n));
    std::uniform_real_distribution<float> U(-box, box);
    std::vector<float> p(static_cast<size_t>(n) * 3);
    for (auto& v : p) v = U(rng);
    return p;
}

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int a = 1; a < argc; ++a) {
        const int n = std::atoi(argv[a]);
        if (n > 0) sizes.push_back(n);
    }
    if (sizes.empty()) sizes = { 10000, 50000, 200000, 500000 };

#if defined(__clang__)
    std::printf("compiler: clang %d.%d", __clang_major__, __clang_minor__);
#elif defined(__GNUC__)
    std::printf("compiler: gcc %d.%d", __GNUC__, __GNUC_MINOR__);
#elif defined(_MSC_VER)
    std::printf("compiler: msvc %d", _MSC_VER);
#else
    std::printf("compiler: unknown");
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    std::puts(", arch: arm64");
#elif defined(__x86_64__) || defined(_M_X64)
    std::puts(", arch: x86_64");
#else
    std::puts(", arch: other");
#endif

    std::printf("%-10s %9s %8s | %10s %8s\n",
                "case", "n", "islands", "ms", "Mpts/s");
    particle_islands::Islands   isl;
    particle_islands::Workspace ws;
    for (const int n : sizes) {
        struct Case { const char* name; std::vector<float> pts; };
        std::mt19937 r1(42), r2(43), r3(44);
        const Case cases[3] = {
            { "droplets", makeDroplets(n, r1) },
            { "mixed",    makeMixed(n, r2) },
            { "spray",    makeSpray(n, r3) },
        };
        for (const auto& c : cases) {
            const size_t np = c.pts.size() / 3;
            const int reps = n > 100000 ? 3 : 5;
            double best = 1e30;
            for (int rep = 0; rep < reps; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                particle_islands::decompose(c.pts.data(), np, R, isl, ws);
                const auto t1 = std::chrono::steady_clock::now();
                const double ms =
                    std::chrono::duration<double, std::milli>(t1 - t0)
                        .count();
                if (ms < best) best = ms;
            }
            std::printf("%-10s %9zu %8d | %10.2f %8.1f\n",
                        c.name, np, isl.count, best,
                        static_cast<double>(np) / 1e3 / best);
        }
    }
    return 0;
}
