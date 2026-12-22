"""Mô phỏng chính xác syndrome-verified neural pre-decoding trên DEM nhỏ.

Tái dựng tường minh từ abstract arXiv:2612.34430 (chỉ đọc abstract):
một pre-decoder rẻ đề xuất ứng viên lỗi từ đồ thị con K-hop quanh các
detector đã kích hoạt trong detector error model (DEM); quy tắc
commit-or-defer chỉ chốt ứng viên khi dư syndrome trên toàn DEM bằng 0
(có thể kèm ngưỡng), còn lại chuyển cho bộ giải mã cổ điển (backend).

Ở đây "mạng nơ-ron" được thay bằng các proposer xác định kiểm chứng được
(greedy phủ detector, tối ưu trọng số trong đồ thị con, làm tròn hậu
nghiệm biên chính xác) trên một DEM vòng nhỏ tự chế. Mọi tỉ lệ commit /
lỗi logic đều là xác suất chính xác dạng Fraction, tính bằng DP trên
(syndrome, lớp logic) thay vì lấy mẫu Monte Carlo.
"""
from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction


class DEM:
    """Detector error model: cơ chế lỗi lật tập detector + cờ logic."""

    def __init__(self, m, mechanisms):
        # mechanisms: list of (name, detectors tuple, logical 0/1, factor Fraction)
        self.m = m
        self.mechanisms = list(mechanisms)
        self.n = len(self.mechanisms)
        self.det_mask = []
        for _, dets, _, _ in self.mechanisms:
            mask = 0
            for d in dets:
                mask ^= 1 << d
            self.det_mask.append(mask)
        # bảng syndrome / logic / popcount cho mọi tập lỗi (n <= 20)
        size = 1 << self.n
        self.syn = [0] * size
        self.logi = [0] * size
        self.pop = [0] * size
        for mask in range(1, size):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            prev = mask ^ lsb
            self.syn[mask] = self.syn[prev] ^ self.det_mask[i]
            self.logi[mask] = self.logi[prev] ^ self.mechanisms[i][2]
            self.pop[mask] = self.pop[prev] + 1
        # kề detector qua cơ chế chung
        self.adj = [set() for _ in range(m)]
        for _, dets, _, _ in self.mechanisms:
            for a in dets:
                for b in dets:
                    self.adj[a].add(b)

    def syndrome(self, mask):
        return self.syn[mask]

    def logical(self, mask):
        return self.logi[mask]

    def probs(self, p_base):
        return [min(Fraction(9, 10), p_base * f) for _, _, _, f in self.mechanisms]

    def weights(self, p_base, uniform=False):
        if uniform:
            return [1.0] * self.n
        return [math.log((1 - float(p)) / float(p)) for p in self.probs(p_base)]

    def posterior(self, p_base):
        """dict (syndrome, logical) -> xác suất Fraction chính xác, bằng DP."""
        post = {(0, 0): Fraction(1)}
        for i, p in enumerate(self.probs(p_base)):
            nd = {}
            for (s, l), pr in post.items():
                nd[(s, l)] = nd.get((s, l), Fraction(0)) + pr * (1 - p)
                key = (s ^ self.det_mask[i], l ^ self.mechanisms[i][2])
                nd[key] = nd.get(key, Fraction(0)) + pr * p
            post = nd
        return post

    def optimal_logical(self, post):
        """Giải mã hậu nghiệm tối ưu: lớp logic xác suất lớn hơn theo syndrome."""
        out = {}
        for s in range(1 << self.m):
            a = post.get((s, 0), Fraction(0))
            b = post.get((s, 1), Fraction(0))
            out[s] = 1 if b > a else 0
        return out

    def mask_weights(self, weights):
        w = [0.0] * (1 << self.n)
        for mask in range(1, 1 << self.n):
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            w[mask] = w[mask ^ lsb] + weights[i]
        return w

    def masks_by_syndrome(self, weights):
        """Mọi tập lỗi nhóm theo syndrome, sắp theo (trọng số, logic, mask)."""
        w = self.mask_weights(weights)
        groups = [[] for _ in range(1 << self.m)]
        for mask in range(1 << self.n):
            groups[self.syn[mask]].append(mask)
        for g in groups:
            g.sort(key=lambda mask: (w[mask], self.logi[mask], mask))
        return groups, w

    def khop_detectors(self, fired, k):
        if k is None:
            return set(range(self.m))
        cur = set(fired)
        frontier = set(fired)
        for _ in range(k):
            nxt = set()
            for d in frontier:
                nxt |= self.adj[d]
            frontier = nxt - cur
            cur |= nxt
        return cur

    def local_candidates(self, syndrome, k):
        fired = [d for d in range(self.m) if syndrome >> d & 1]
        allowed = self.khop_detectors(fired, k)
        return [i for i in range(self.n)
                if set(self.mechanisms[i][1]) <= allowed]

    # ---- các proposer (thay cho mạng nơ-ron) ----

    def propose_greedy(self, syndrome, weights, k=1):
        """Tham lam phủ detector còn dư: rẻ nhất trên mỗi detector phủ được."""
        if syndrome == 0:
            return 0
        cand = self.local_candidates(syndrome, k)
        mask = 0
        used = set()
        while True:
            resid = syndrome ^ self.syn[mask]
            if resid == 0:
                break
            uncovered = {d for d in range(self.m) if resid >> d & 1}
            best = None
            for i in cand:
                if i in used:
                    continue
                cover = len(set(self.mechanisms[i][1]) & uncovered)
                if cover == 0:
                    continue
                gain = 2 * cover - len(self.mechanisms[i][1])
                score = (weights[i] / cover, -gain, weights[i], i)
                if best is None or score < best[0]:
                    best = (score, i)
            if best is None:
                break
            i = best[1]
            used.add(i)
            mask |= 1 << i
            if len(used) >= self.n:
                break
        return mask

    def propose_exact_local(self, syndrome, weights, k=1, groups=None):
        """Tập lỗi trọng số nhỏ nhất khớp syndrome, chỉ dùng cơ chế trong K-hop."""
        if syndrome == 0:
            return 0
        cand_set = set(self.local_candidates(syndrome, k))
        cand_mask = 0
        for i in cand_set:
            cand_mask |= 1 << i
        if groups is None:
            groups, _ = self.masks_by_syndrome(weights)
        for mask in groups[syndrome]:
            if mask & ~cand_mask == 0:
                return mask
        return None

    def marginals(self, syndrome, p_base):
        """Hậu nghiệm biên chính xác P(cơ chế i bật | syndrome), dạng float."""
        ps = [float(p) for p in self.probs(p_base)]
        # DP đếm trọng số theo syndrome, tách theo từng cơ chế bằng cách
        # chạy DP xuôi và ngược trên danh sách cơ chế.
        n = self.n
        fwd = [{0: 1.0}]
        for i in range(n):
            cur = {}
            for s, v in fwd[-1].items():
                cur[s] = cur.get(s, 0.0) + v * (1 - ps[i])
                key = s ^ self.det_mask[i]
                cur[key] = cur.get(key, 0.0) + v * ps[i]
            fwd.append(cur)
        bwd = [None] * (n + 1)
        bwd[n] = {0: 1.0}
        for i in range(n - 1, -1, -1):
            cur = {}
            for s, v in bwd[i + 1].items():
                cur[s] = cur.get(s, 0.0) + v * (1 - ps[i])
                key = s ^ self.det_mask[i]
                cur[key] = cur.get(key, 0.0) + v * ps[i]
            bwd[i] = cur
        total = fwd[n].get(syndrome, 0.0)
        if total == 0:
            return [0.0] * n
        out = []
        for i in range(n):
            acc = 0.0
            for s, v in fwd[i].items():
                need = syndrome ^ s ^ self.det_mask[i]
                acc += v * ps[i] * bwd[i + 1].get(need, 0.0)
            out.append(acc / total)
        return out

    def propose_marginal(self, syndrome, p_base, k=1, theta=0.5):
        """Làm tròn hậu nghiệm biên trong đồ thị con K-hop (mạng lý tưởng hoá)."""
        if syndrome == 0:
            return 0
        cand = set(self.local_candidates(syndrome, k))
        marg = self.marginals(syndrome, p_base)
        mask = 0
        for i in cand:
            if marg[i] > theta:
                mask |= 1 << i
        return mask

    def repair(self, mask, syndrome, weights, k=1):
        """Sửa cục bộ: lật tối đa 2 cơ chế trong K-hop để dư syndrome về 0,
        chọn ứng viên trọng số nhỏ nhất. Trả mask gốc nếu không sửa được."""
        if self.syn[mask] == syndrome:
            return mask
        cand = self.local_candidates(syndrome, k)
        w = self.mask_weights(weights)
        best = None
        options = [None] + cand
        for a in options:
            for b in options:
                if a is not None and b is not None and b <= a:
                    continue
                mm = mask
                if a is not None:
                    mm ^= 1 << a
                if b is not None:
                    mm ^= 1 << b
                if self.syn[mm] == syndrome:
                    key = (w[mm], self.pop[mm ^ mask], mm)
                    if best is None or key < best[0]:
                        best = (key, mm)
        return best[1] if best else mask


def ring_dem(m=8, chords=True, hypers=True, chord_factor=Fraction(3, 2),
             hyper_factor=Fraction(2)):
    """DEM vòng: cạnh (i,i+1), dây cung (i,i+2) i chẵn, siêu cạnh (i,i+1,i+3) i chẵn.
    Cờ logic = cơ chế bắc qua vết cắt giữa detector m-1 và 0."""
    mechs = []
    for i in range(m):
        mechs.append((f"e{i}", (i, (i + 1) % m), 1 if i == m - 1 else 0,
                      Fraction(1)))
    if chords:
        for i in range(0, m, 2):
            mechs.append((f"c{i}", (i, (i + 2) % m),
                          1 if i == m - 2 else 0, chord_factor))
    if hypers:
        for i in range(0, m, 2):
            mechs.append((f"h{i}", (i, (i + 1) % m, (i + 3) % m),
                          1 if i == m - 2 else 0, hyper_factor))
    return DEM(m, mechs)


def evaluate(dem, p_base, proposer="greedy", k=1, tau=None, verify=True,
             uniform=False, repair=False, theta=0.5, backend="optimal",
             assumed_p=None):
    """Đánh giá chính xác một cấu hình commit-or-defer.

    Trả dict Fraction: commit, defer, ler (lỗi logic tổng), ler_opt,
    ler_mw (backend trọng số nhỏ nhất), commit_err, defer_err, resid_zero.
    tau: chỉ commit khi trọng số ứng viên <= tau (ngưỡng tin cậy).
    backend: 'optimal' (hậu nghiệm) hoặc 'minweight' cho phần defer.
    """
    weights = dem.weights(assumed_p or p_base, uniform=uniform)
    post = dem.posterior(p_base)
    opt = dem.optimal_logical(post)
    groups, wmask = dem.masks_by_syndrome(weights)
    mw_logical = {s: (dem.logi[groups[s][0]] if groups[s] else 0)
                  for s in range(1 << dem.m)}

    def propose(s):
        if proposer == "greedy":
            cand = dem.propose_greedy(s, weights, k=k)
        elif proposer == "exact_local":
            cand = dem.propose_exact_local(s, weights, k=k, groups=groups)
        elif proposer == "marginal":
            cand = dem.propose_marginal(s, assumed_p or p_base, k=k, theta=theta)
        else:
            raise ValueError(proposer)
        if repair and cand is not None:
            cand = dem.repair(cand, s, weights, k=k)
        return cand

    stats = {key: Fraction(0) for key in
             ("commit", "defer", "ler", "ler_opt", "ler_mw",
              "commit_err", "defer_err", "resid_zero")}
    for s in range(1 << dem.m):
        cand = propose(s)
        for logical in (0, 1):
            pr = post.get((s, logical), Fraction(0))
            if not pr:
                continue
            if cand is not None and dem.syn[cand] == s:
                stats["resid_zero"] += pr
            commit = False
            if cand is not None:
                if not verify:
                    commit = True
                elif dem.syn[cand] == s and (tau is None or wmask[cand] <= tau):
                    commit = True
            if commit:
                stats["commit"] += pr
                pred = dem.logi[cand]
                if pred != logical:
                    stats["commit_err"] += pr
            else:
                stats["defer"] += pr
                pred = opt[s] if backend == "optimal" else mw_logical[s]
                if pred != logical:
                    stats["defer_err"] += pr
            if pred != logical:
                stats["ler"] += pr
            if opt[s] != logical:
                stats["ler_opt"] += pr
            if mw_logical[s] != logical:
                stats["ler_mw"] += pr
    return stats


def census(dem):
    """Thống kê cấu trúc DEM: suy biến syndrome, lỗi logic không phát hiện."""
    counts = Counter(dem.syn)
    undetectable = [x for x in range(1 << dem.n)
                    if dem.syn[x] == 0 and dem.logi[x] == 1]
    stabilizer = [x for x in range(1 << dem.n)
                  if dem.syn[x] == 0 and dem.logi[x] == 0 and x]
    return {
        "n_mechanisms": dem.n,
        "n_detectors": dem.m,
        "syndromes_reached": len(counts),
        "max_degeneracy": max(counts.values()),
        "undetectable_logical_count": len(undetectable),
        "undetectable_min_weight": (min(dem.pop[x] for x in undetectable)
                                    if undetectable else None),
        "stabilizer_min_weight": (min(dem.pop[x] for x in stabilizer)
                                  if stabilizer else None),
    }


def avg_local_size(dem, p_base, k):
    """Số cơ chế ứng viên trung bình trong đồ thị con K-hop, trọng số theo
    xác suất syndrome (Fraction chính xác)."""
    post = dem.posterior(p_base)
    total = Fraction(0)
    for s in range(1 << dem.m):
        pr = post.get((s, 0), Fraction(0)) + post.get((s, 1), Fraction(0))
        total += pr * len(dem.local_candidates(s, k))
    return total
