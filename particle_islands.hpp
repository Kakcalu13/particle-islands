#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <vector>

namespace particle_islands {

struct Islands {
    std::vector<int32_t> label;
    int32_t              count = 0;
    std::vector<int32_t>              size;
    std::vector<std::array<float, 3>> aabbMin;
    std::vector<std::array<float, 3>> aabbMax;
};

namespace detail {

inline std::uint64_t cellKey(std::int64_t cx, std::int64_t cy,
                             std::int64_t cz) {
    constexpr std::int64_t kBias = 1 << 20;
    [[maybe_unused]] constexpr std::int64_t kLimit = 1 << 21;
    cx += kBias; cy += kBias; cz += kBias;
    assert(cx >= 0 && cx < kLimit && cy >= 0 && cy < kLimit &&
           cz >= 0 && cz < kLimit && "point beyond supported range");
    return (static_cast<std::uint64_t>(cx) << 42)
         | (static_cast<std::uint64_t>(cy) << 21)
         |  static_cast<std::uint64_t>(cz);
}

inline std::int32_t findRoot(std::vector<std::int32_t>& parent,
                             std::int32_t i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

inline void radixSortKeys(std::vector<std::uint64_t>& keys,
                          std::vector<std::uint32_t>& idx) {
    const std::size_t n = keys.size();
    std::vector<std::uint64_t> tmpK(n);
    std::vector<std::uint32_t> tmpI(n);
    std::vector<std::uint32_t> count(1u << 16);
    for (int shift = 0; shift < 64; shift += 16) {
        std::fill(count.begin(), count.end(), 0u);
        for (std::size_t i = 0; i < n; ++i)
            ++count[(keys[i] >> shift) & 0xFFFFu];
        if (count[(keys[0] >> shift) & 0xFFFFu] == n) continue;
        std::uint32_t sum = 0;
        for (auto& c : count) { const std::uint32_t v = c; c = sum; sum += v; }
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t p = count[(keys[i] >> shift) & 0xFFFFu]++;
            tmpK[p] = keys[i];
            tmpI[p] = idx[i];
        }
        keys.swap(tmpK);
        idx.swap(tmpI);
    }
}

constexpr std::int8_t kForward[13][3] = {
    {1,-1,-1}, {1,-1,0}, {1,-1,1},
    {1, 0,-1}, {1, 0,0}, {1, 0,1},
    {1, 1,-1}, {1, 1,0}, {1, 1,1},
    {0, 1,-1}, {0, 1,0}, {0, 1,1},
    {0, 0, 1},
};

}

inline Islands decompose(const float* xyz, std::size_t n, float radius) {
    Islands out;
    if (n == 0 || !(radius > 0.0f)) return out;
    const std::size_t N = n;
    const float inv = 1.0f / radius;
    const float r2  = radius * radius;

    std::vector<std::uint64_t> keys(N);
    std::vector<std::uint32_t> idx(N);
    for (std::size_t i = 0; i < N; ++i) {
        std::int64_t c[3];
        for (int a = 0; a < 3; ++a)
            c[a] = static_cast<std::int64_t>(
                std::floor(xyz[i * 3 + a] * inv));
        keys[i] = detail::cellKey(c[0], c[1], c[2]);
        idx[i]  = static_cast<std::uint32_t>(i);
    }
    detail::radixSortKeys(keys, idx);

    std::vector<std::uint64_t> cellKeys;
    std::vector<std::int32_t>  cellStart;
    std::vector<float>         px(N), py(N), pz(N);
    std::vector<std::int32_t>  slotOf(N);
    for (std::size_t s = 0; s < N; ++s) {
        if (s == 0 || keys[s] != keys[s - 1]) {
            cellKeys.push_back(keys[s]);
            cellStart.push_back(static_cast<std::int32_t>(s));
        }
        const std::uint32_t i = idx[s];
        px[s] = xyz[i * 3 + 0];
        py[s] = xyz[i * 3 + 1];
        pz[s] = xyz[i * 3 + 2];
        slotOf[i] = static_cast<std::int32_t>(s);
    }
    cellStart.push_back(static_cast<std::int32_t>(N));
    const std::size_t C = cellKeys.size();

    std::vector<std::int32_t> parent(N);
    for (std::size_t s = 0; s < N; ++s)
        parent[s] = static_cast<std::int32_t>(s);
    constexpr std::int32_t kChunk = 128;
    float d2[kChunk];
    auto sweepAgainst = [&](std::int32_t s, std::int32_t rs,
                            std::int32_t t0, std::int32_t t1) {
        const float sx = px[s], sy = py[s], sz = pz[s];
        for (std::int32_t base = t0; base < t1; base += kChunk) {
            const std::int32_t m =
                base + kChunk < t1 ? kChunk : t1 - base;
            for (std::int32_t k = 0; k < m; ++k) {
                const float ax = sx - px[base + k];
                const float ay = sy - py[base + k];
                const float az = sz - pz[base + k];
                d2[k] = ax * ax + ay * ay + az * az;
            }
            for (std::int32_t k = 0; k < m; ++k) {
                if (d2[k] > r2) continue;
                const std::int32_t rt =
                    detail::findRoot(parent, base + k);
                if (rt != rs) parent[rt] = rs;
            }
        }
    };
    std::vector<std::uint8_t> uniformFlag(C, 0);
    auto cellUniform = [&](std::size_t c) -> bool {
        if (uniformFlag[c]) return true;
        const std::int32_t r0 =
            detail::findRoot(parent, cellStart[c]);
        for (std::int32_t s = cellStart[c] + 1; s < cellStart[c + 1]; ++s)
            if (detail::findRoot(parent, s) != r0) return false;
        uniformFlag[c] = 1;
        return true;
    };
    std::int64_t delta[13];
    for (int o = 0; o < 13; ++o)
        delta[o] = detail::kForward[o][0] * (std::int64_t(1) << 42)
                 + detail::kForward[o][1] * (std::int64_t(1) << 21)
                 + detail::kForward[o][2];
    std::size_t cur[13] = {};
    for (std::size_t c = 0; c < C; ++c) {
        const std::int32_t s0 = cellStart[c], e0 = cellStart[c + 1];
        for (std::int32_t s = s0; s < e0; ++s)
            sweepAgainst(s, detail::findRoot(parent, s), s + 1, e0);
    }
    for (std::size_t c = 0; c < C; ++c) {
        const std::int32_t s0 = cellStart[c], e0 = cellStart[c + 1];
        const bool uniA = cellUniform(c);
        for (int o = 0; o < 13; ++o) {
            const std::uint64_t nk = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(cellKeys[c]) + delta[o]);
            std::size_t& u = cur[o];
            while (u < C && cellKeys[u] < nk) ++u;
            if (u == C || cellKeys[u] != nk) continue;
            const std::int32_t s1 = cellStart[u], e1 = cellStart[u + 1];
            const bool uniB = cellUniform(u);
            if (uniA && uniB &&
                detail::findRoot(parent, s0) ==
                detail::findRoot(parent, s1)) continue;
            for (std::int32_t s = s0; s < e0; ++s) {
                const std::int32_t rs = detail::findRoot(parent, s);
                if (uniB && detail::findRoot(parent, s1) == rs) continue;
                sweepAgainst(s, rs, s1, e1);
            }
        }
    }

    out.label.assign(N, -1);
    std::vector<std::int32_t> rootLabel(N, -1);
    for (std::size_t i = 0; i < N; ++i) {
        const std::int32_t r = detail::findRoot(parent, slotOf[i]);
        std::int32_t lbl = rootLabel[r];
        if (lbl < 0) {
            lbl = out.count++;
            rootLabel[r] = lbl;
            out.size.push_back(0);
            out.aabbMin.push_back({ xyz[i*3], xyz[i*3+1], xyz[i*3+2] });
            out.aabbMax.push_back({ xyz[i*3], xyz[i*3+1], xyz[i*3+2] });
        }
        out.label[i] = lbl;
        ++out.size[lbl];
        for (int a = 0; a < 3; ++a) {
            out.aabbMin[lbl][a] = std::fmin(out.aabbMin[lbl][a], xyz[i*3+a]);
            out.aabbMax[lbl][a] = std::fmax(out.aabbMax[lbl][a], xyz[i*3+a]);
        }
    }
    return out;
}

}
