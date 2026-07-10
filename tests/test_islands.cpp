// Correctness tests for particle_islands::decompose. The heavyweight
// check is the randomized cross-validation against a brute-force O(n²)
// union-find reference.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../particle_islands.hpp"

using particle_islands::Islands;
using particle_islands::decompose;

static int gFailures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__,          \
                         __LINE__, #cond);                              \
            ++gFailures;                                                \
        }                                                               \
    } while (0)

// Brute-force reference: O(n²) union-find, no grid.
static std::vector<int> reference(const std::vector<float>& p, float r) {
    const std::size_t n = p.size() / 3;
    std::vector<int> parent(n);
    for (std::size_t i = 0; i < n; ++i) parent[i] = static_cast<int>(i);
    auto root = [&](int i) {
        while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
        return i;
    };
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j) {
            const float dx = p[i*3]-p[j*3], dy = p[i*3+1]-p[j*3+1],
                        dz = p[i*3+2]-p[j*3+2];
            if (dx*dx + dy*dy + dz*dz <= r*r) {
                const int ri = root(static_cast<int>(i));
                const int rj = root(static_cast<int>(j));
                if (ri != rj) parent[rj] = ri;
            }
        }
    // input-ordered dense labels, same convention as the library
    std::vector<int> label(n, -1), rootLabel(n, -1);
    int count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const int r0 = root(static_cast<int>(i));
        if (rootLabel[r0] < 0) rootLabel[r0] = count++;
        label[i] = rootLabel[r0];
    }
    return label;
}

// A cubic blob of points spaced 0.5·r around a center.
static void addBlob(std::vector<float>& p, float cx, float cy, float cz,
                    int edge, float spacing) {
    for (int x = 0; x < edge; ++x)
        for (int y = 0; y < edge; ++y)
            for (int z = 0; z < edge; ++z) {
                p.push_back(cx + x * spacing);
                p.push_back(cy + y * spacing);
                p.push_back(cz + z * spacing);
            }
}

int main() {
    const float r = 0.1f;

    {   // empty + degenerate radius
        Islands e = decompose(nullptr, 0, r);
        CHECK(e.count == 0 && e.label.empty());
        const float one[3] = {0, 0, 0};
        CHECK(decompose(one, 1, 0.0f).count == 0);
        CHECK(decompose(one, 1, r).count == 1);
    }

    {   // two far blobs -> 2 islands; a bridge merges them -> 1
        std::vector<float> p;
        addBlob(p, 0, 0, 0, 3, 0.5f * r);
        addBlob(p, 5, 0, 0, 3, 0.5f * r);
        Islands two = decompose(p.data(), p.size() / 3, r);
        CHECK(two.count == 2);
        CHECK(two.size[0] == 27 && two.size[1] == 27);
        // bridge: a line of points every 0.5·r from blob A to blob B
        for (float x = 0.1f; x < 5.0f; x += 0.5f * r) {
            p.push_back(x); p.push_back(0); p.push_back(0);
        }
        Islands one = decompose(p.data(), p.size() / 3, r);
        CHECK(one.count == 1);
    }

    {   // blob + 3 distant strays -> 4 islands, sizes 27,1,1,1
        std::vector<float> p;
        addBlob(p, 0, 0, 0, 3, 0.5f * r);
        const float strays[9] = { 10,0,0,  0,10,0,  -3,-3,-3 };
        p.insert(p.end(), strays, strays + 9);
        Islands isl = decompose(p.data(), p.size() / 3, r);
        CHECK(isl.count == 4);
        CHECK(isl.size[0] == 27);
        CHECK(isl.size[1] == 1 && isl.size[2] == 1 && isl.size[3] == 1);
        // AABB of the blob: spans (edge-1)*spacing on each axis
        const float span = 2 * 0.5f * r;
        for (int a = 0; a < 3; ++a) {
            CHECK(std::fabs(isl.aabbMin[0][a] - 0.0f) < 1e-6f);
            CHECK(std::fabs(isl.aabbMax[0][a] - span) < 1e-6f);
        }
    }

    {   // exact-radius pair connects; epsilon beyond does not
        const float pair1[6] = { 0,0,0,  r,0,0 };
        CHECK(decompose(pair1, 2, r).count == 1);
        const float pair2[6] = { 0,0,0,  r * 1.0001f,0,0 };
        CHECK(decompose(pair2, 2, r).count == 2);
    }

    {   // negative-coordinate cells (bias/packing path)
        std::vector<float> p;
        addBlob(p, -7.3f, -2.1f, -9.9f, 3, 0.5f * r);
        Islands isl = decompose(p.data(), p.size() / 3, r);
        CHECK(isl.count == 1 && isl.size[0] == 27);
    }

    {   // randomized cross-check vs brute force, several densities
        std::mt19937 rng(12345);
        for (int trial = 0; trial < 20; ++trial) {
            const int n = 50 + static_cast<int>(rng() % 400);
            const float box = (trial % 2 == 0) ? 1.0f : 4.0f;
            std::uniform_real_distribution<float> U(-box, box);
            std::vector<float> p(static_cast<std::size_t>(n) * 3);
            for (auto& v : p) v = U(rng);
            Islands isl = decompose(p.data(), n, r);
            const std::vector<int> ref = reference(p, r);
            CHECK(!ref.empty());
            for (int i = 0; i < n; ++i)
                CHECK(isl.label[i] == ref[i]);
        }
    }

    {   // workspace overload: identical results, and safe reuse of the
        // same Workspace + Islands across different inputs
        particle_islands::Workspace ws;
        Islands isl;
        std::vector<float> a;
        addBlob(a, 0, 0, 0, 3, 0.5f * r);
        const float strays[6] = { 10,0,0,  -4,2,-7 };
        a.insert(a.end(), strays, strays + 6);
        decompose(a.data(), a.size() / 3, r, isl, ws);
        Islands ref = decompose(a.data(), a.size() / 3, r);
        CHECK(isl.label == ref.label && isl.count == ref.count);
        CHECK(isl.size == ref.size);
        CHECK(isl.aabbMin == ref.aabbMin && isl.aabbMax == ref.aabbMax);
        std::vector<float> b;
        addBlob(b, 1, 2, 3, 4, 0.5f * r);
        addBlob(b, -6, 0, 5, 2, 0.5f * r);
        decompose(b.data(), b.size() / 3, r, isl, ws);
        ref = decompose(b.data(), b.size() / 3, r);
        CHECK(isl.label == ref.label && isl.count == ref.count);
        CHECK(isl.size == ref.size);
        CHECK(isl.aabbMin == ref.aabbMin && isl.aabbMax == ref.aabbMax);
        decompose(static_cast<const float*>(nullptr), 0, r, isl, ws);
        // ^ reuse on empty clears out
        CHECK(isl.count == 0 && isl.label.empty() && isl.size.empty());
    }

    {   // span input == packed concatenation (incl. an empty span)
        std::mt19937 rng(999);
        std::uniform_real_distribution<float> U(-2, 2);
        std::vector<float> s1(300), s2(150), s3(600);
        for (auto& v : s1) v = U(rng);
        for (auto& v : s2) v = U(rng);
        for (auto& v : s3) v = U(rng);
        std::vector<float> packed;
        packed.insert(packed.end(), s1.begin(), s1.end());
        packed.insert(packed.end(), s2.begin(), s2.end());
        packed.insert(packed.end(), s3.begin(), s3.end());
        const particle_islands::Span spans[4] = {
            { s1.data(), s1.size() / 3 },
            { s2.data(), s2.size() / 3 },
            { nullptr, 0 },
            { s3.data(), s3.size() / 3 },
        };
        particle_islands::Workspace ws;
        Islands isl;
        decompose(spans, 4, r, isl, ws);
        const Islands ref = decompose(packed.data(), packed.size() / 3, r);
        CHECK(isl.label == ref.label && isl.count == ref.count);
        CHECK(isl.size == ref.size);
        CHECK(isl.aabbMin == ref.aabbMin && isl.aabbMax == ref.aabbMax);
    }

    {   // determinism: identical input -> identical labels
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> U(-2, 2);
        std::vector<float> p(900);
        for (auto& v : p) v = U(rng);
        Islands a = decompose(p.data(), 300, r);
        Islands b = decompose(p.data(), 300, r);
        CHECK(a.label == b.label && a.count == b.count);
    }

    if (gFailures == 0) std::puts("PASS (all checks)");
    else                std::printf("%d FAILURES\n", gFailures);
    return gFailures == 0 ? 0 : 1;
}
