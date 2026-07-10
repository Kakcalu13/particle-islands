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

struct Span {
    const float* xyz;
    std::size_t  n;
};

struct Workspace {
    std::vector<std::uint64_t> keys, tmpKeys, cellKeys;
    std::vector<std::uint32_t> idx, tmpIdx, digitCount, spanPrefix;
    std::vector<std::int32_t>  cellStart, slotOf, parent, rootLabel;
    std::vector<float>         px, py, pz;
    std::vector<std::uint8_t>  uniformFlag;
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
                          std::vector<std::uint32_t>& idx,
                          std::vector<std::uint64_t>& tmpK,
                          std::vector<std::uint32_t>& tmpI,
                          std::vector<std::uint32_t>& count) {
    const std::size_t n = keys.size();
    tmpK.resize(n);
    tmpI.resize(n);
    count.resize(1u << 16);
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

inline void decompose(const Span* spans, std::size_t nSpans, float radius,
                      Islands& out, Workspace& ws) {
    out.label.clear();
    out.count = 0;
    out.size.clear();
    out.aabbMin.clear();
    out.aabbMax.clear();
    std::size_t N = 0;
    for (std::size_t k = 0; k < nSpans; ++k) N += spans[k].n;
    if (N == 0 || !(radius > 0.0f)) return;
    const float inv = 1.0f / radius;
    const float r2  = radius * radius;

    ws.spanPrefix.resize(nSpans + 1);
    ws.spanPrefix[0] = 0;
    for (std::size_t k = 0; k < nSpans; ++k)
        ws.spanPrefix[k + 1] = ws.spanPrefix[k]
                             + static_cast<std::uint32_t>(spans[k].n);

    ws.keys.resize(N);
    ws.idx.resize(N);
    {
        std::size_t base = 0;
        for (std::size_t k = 0; k < nSpans; ++k) {
            const float* xyz = spans[k].xyz;
            for (std::size_t j = 0; j < spans[k].n; ++j) {
                std::int64_t c[3];
                for (int a = 0; a < 3; ++a)
                    c[a] = static_cast<std::int64_t>(
                        std::floor(xyz[j * 3 + a] * inv));
                ws.keys[base + j] = detail::cellKey(c[0], c[1], c[2]);
                ws.idx[base + j]  = static_cast<std::uint32_t>(base + j);
            }
            base += spans[k].n;
        }
    }
    detail::radixSortKeys(ws.keys, ws.idx, ws.tmpKeys, ws.tmpIdx,
                          ws.digitCount);

    ws.cellKeys.clear();
    ws.cellStart.clear();
    ws.px.resize(N);
    ws.py.resize(N);
    ws.pz.resize(N);
    ws.slotOf.resize(N);
    for (std::size_t s = 0; s < N; ++s) {
        if (s == 0 || ws.keys[s] != ws.keys[s - 1]) {
            ws.cellKeys.push_back(ws.keys[s]);
            ws.cellStart.push_back(static_cast<std::int32_t>(s));
        }
        const std::uint32_t i = ws.idx[s];
        const std::size_t k = static_cast<std::size_t>(
            std::upper_bound(ws.spanPrefix.begin(), ws.spanPrefix.end(), i)
            - ws.spanPrefix.begin()) - 1;
        const float* p = spans[k].xyz
            + static_cast<std::size_t>(i - ws.spanPrefix[k]) * 3;
        ws.px[s] = p[0];
        ws.py[s] = p[1];
        ws.pz[s] = p[2];
        ws.slotOf[i] = static_cast<std::int32_t>(s);
    }
    ws.cellStart.push_back(static_cast<std::int32_t>(N));
    const std::size_t C = ws.cellKeys.size();

    ws.parent.resize(N);
    for (std::size_t s = 0; s < N; ++s)
        ws.parent[s] = static_cast<std::int32_t>(s);
    constexpr std::int32_t kChunk = 128;
    float d2[kChunk];
    auto sweepAgainst = [&](std::int32_t s, std::int32_t rs,
                            std::int32_t t0, std::int32_t t1) {
        const float sx = ws.px[s], sy = ws.py[s], sz = ws.pz[s];
        for (std::int32_t base = t0; base < t1; base += kChunk) {
            const std::int32_t m =
                base + kChunk < t1 ? kChunk : t1 - base;
            for (std::int32_t k = 0; k < m; ++k) {
                const float ax = sx - ws.px[base + k];
                const float ay = sy - ws.py[base + k];
                const float az = sz - ws.pz[base + k];
                d2[k] = ax * ax + ay * ay + az * az;
            }
            for (std::int32_t k = 0; k < m; ++k) {
                if (d2[k] > r2) continue;
                const std::int32_t rt =
                    detail::findRoot(ws.parent, base + k);
                if (rt != rs) ws.parent[rt] = rs;
            }
        }
    };
    ws.uniformFlag.assign(C, 0);
    auto cellUniform = [&](std::size_t c) -> bool {
        if (ws.uniformFlag[c]) return true;
        const std::int32_t r0 =
            detail::findRoot(ws.parent, ws.cellStart[c]);
        for (std::int32_t s = ws.cellStart[c] + 1;
             s < ws.cellStart[c + 1]; ++s)
            if (detail::findRoot(ws.parent, s) != r0) return false;
        ws.uniformFlag[c] = 1;
        return true;
    };
    std::int64_t delta[13];
    for (int o = 0; o < 13; ++o)
        delta[o] = detail::kForward[o][0] * (std::int64_t(1) << 42)
                 + detail::kForward[o][1] * (std::int64_t(1) << 21)
                 + detail::kForward[o][2];
    std::size_t cur[13] = {};
    for (std::size_t c = 0; c < C; ++c) {
        const std::int32_t s0 = ws.cellStart[c], e0 = ws.cellStart[c + 1];
        for (std::int32_t s = s0; s < e0; ++s)
            sweepAgainst(s, detail::findRoot(ws.parent, s), s + 1, e0);
    }
    for (std::size_t c = 0; c < C; ++c) {
        const std::int32_t s0 = ws.cellStart[c], e0 = ws.cellStart[c + 1];
        const bool uniA = cellUniform(c);
        for (int o = 0; o < 13; ++o) {
            const std::uint64_t nk = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(ws.cellKeys[c]) + delta[o]);
            std::size_t& u = cur[o];
            while (u < C && ws.cellKeys[u] < nk) ++u;
            if (u == C || ws.cellKeys[u] != nk) continue;
            const std::int32_t s1 = ws.cellStart[u], e1 = ws.cellStart[u + 1];
            const bool uniB = cellUniform(u);
            if (uniA && uniB &&
                detail::findRoot(ws.parent, s0) ==
                detail::findRoot(ws.parent, s1)) continue;
            for (std::int32_t s = s0; s < e0; ++s) {
                const std::int32_t rs = detail::findRoot(ws.parent, s);
                if (uniB && detail::findRoot(ws.parent, s1) == rs) continue;
                sweepAgainst(s, rs, s1, e1);
            }
        }
    }

    out.label.assign(N, -1);
    ws.rootLabel.assign(N, -1);
    std::size_t span = 0;
    for (std::size_t i = 0; i < N; ++i) {
        while (i >= ws.spanPrefix[span + 1]) ++span;
        const float* p = spans[span].xyz
            + (i - ws.spanPrefix[span]) * 3;
        const std::int32_t r =
            detail::findRoot(ws.parent, ws.slotOf[i]);
        std::int32_t lbl = ws.rootLabel[r];
        if (lbl < 0) {
            lbl = out.count++;
            ws.rootLabel[r] = lbl;
            out.size.push_back(0);
            out.aabbMin.push_back({ p[0], p[1], p[2] });
            out.aabbMax.push_back({ p[0], p[1], p[2] });
        }
        out.label[i] = lbl;
        ++out.size[lbl];
        for (int a = 0; a < 3; ++a) {
            out.aabbMin[lbl][a] = std::fmin(out.aabbMin[lbl][a], p[a]);
            out.aabbMax[lbl][a] = std::fmax(out.aabbMax[lbl][a], p[a]);
        }
    }
}

inline void decompose(const float* xyz, std::size_t n, float radius,
                      Islands& out, Workspace& ws) {
    const Span span{ xyz, n };
    decompose(&span, 1, radius, out, ws);
}

inline Islands decompose(const float* xyz, std::size_t n, float radius) {
    Islands out;
    Workspace ws;
    decompose(xyz, n, radius, out, ws);
    return out;
}

}
