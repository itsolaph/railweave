"""Adaptive MILP 2-ECSS + pinched-crossing + density-bent + 3-row corridor + shrink-wrap railway optimizer."""
import json
import math
import sys
import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

R_COV = 0.994
R_COV2 = R_COV * R_COV
HALF = 30.0


def clamp_pt(p):
    return [float(max(-HALF, min(HALF, p[0]))), float(max(-HALF, min(HALF, p[1])))]


def seg_dists_sq(X, a, b):
    ab = b - a
    l2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if l2 < 1e-14:
        dx = X[:, 0] - a[0]
        dy = X[:, 1] - a[1]
        return dx * dx + dy * dy
    t = ((X[:, 0] - a[0]) * ab[0] + (X[:, 1] - a[1]) * ab[1]) / l2
    t = np.clip(t, 0.0, 1.0)
    dx = X[:, 0] - (a[0] + t * ab[0])
    dy = X[:, 1] - (a[1] + t * ab[1])
    return dx * dx + dy * dy


def seg_proj_all(X, a, b):
    ab = b - a
    l2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if l2 < 1e-14:
        dx = X[:, 0] - a[0]
        dy = X[:, 1] - a[1]
        return dx * dx + dy * dy, np.zeros(len(X)), np.full(len(X), a[0]), np.full(len(X), a[1])
    t = ((X[:, 0] - a[0]) * ab[0] + (X[:, 1] - a[1]) * ab[1]) / l2
    t = np.clip(t, 0.0, 1.0)
    px = a[0] + t * ab[0]
    py = a[1] + t * ab[1]
    dx = X[:, 0] - px
    dy = X[:, 1] - py
    return dx * dx + dy * dy, t, px, py


def seg_intersect_interior(a, b, c, d):
    r = b - a
    s = d - c
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-10:
        return None
    qp = c - a
    t = float((qp[0] * s[1] - qp[1] * s[0]) / denom)
    u = float((qp[0] * r[1] - qp[1] * r[0]) / denom)
    if 0.03 < t < 0.97 and 0.03 < u < 0.97:
        return a + t * r
    return None


def batch_seg_gains(Xu32, Pu32, A_arr, B_arr, r2=R_COV2):
    if len(A_arr) == 0 or len(Xu32) == 0:
        return np.zeros(len(A_arr), dtype=np.float64)
    Ax = A_arr[:, 0:1].astype(np.float32)
    Ay = A_arr[:, 1:2].astype(np.float32)
    ABx = B_arr[:, 0:1].astype(np.float32) - Ax
    ABy = B_arr[:, 1:2].astype(np.float32) - Ay
    L2 = np.maximum(ABx * ABx + ABy * ABy, np.float32(1e-12))
    Xx = Xu32[None, :, 0]
    Xy = Xu32[None, :, 1]
    t = ((Xx - Ax) * ABx + (Xy - Ay) * ABy) / L2
    np.clip(t, np.float32(0.0), np.float32(1.0), out=t)
    dx = Xx - (Ax + t * ABx)
    dy = Xy - (Ay + t * ABy)
    hit = (dx * dx + dy * dy) <= np.float32(r2)
    return (hit.astype(np.float32) @ Pu32).astype(np.float64)


def batch_multi_seg_gains(Xu32, Pu32, seg_groups, r2=R_COV2):
    if not seg_groups or len(Xu32) == 0:
        return np.zeros(len(seg_groups), dtype=np.float64)
    all_A, all_B, g_idx = [], [], []
    for gi, segs in enumerate(seg_groups):
        for a, b in segs:
            all_A.append(a)
            all_B.append(b)
            g_idx.append(gi)
    A_arr = np.asarray(all_A, dtype=np.float32)
    B_arr = np.asarray(all_B, dtype=np.float32)
    Ax = A_arr[:, 0:1]
    Ay = A_arr[:, 1:2]
    ABx = B_arr[:, 0:1] - Ax
    ABy = B_arr[:, 1:2] - Ay
    L2 = np.maximum(ABx * ABx + ABy * ABy, np.float32(1e-12))
    Xx = Xu32[None, :, 0]
    Xy = Xu32[None, :, 1]
    t = ((Xx - Ax) * ABx + (Xy - Ay) * ABy) / L2
    np.clip(t, np.float32(0.0), np.float32(1.0), out=t)
    dx = Xx - (Ax + t * ABx)
    dy = Xy - (Ay + t * ABy)
    hit = (dx * dx + dy * dy) <= np.float32(r2)
    n_g = len(seg_groups)
    g_hit = np.zeros((n_g, len(Xu32)), dtype=bool)
    for si, gi in enumerate(g_idx):
        g_hit[gi] |= hit[si]
    return (g_hit.astype(np.float32) @ Pu32).astype(np.float64)


def fermat_point(a, b, c):
    la = float(np.hypot(*(c - b)))
    lb = float(np.hypot(*(c - a)))
    lc = float(np.hypot(*(b - a)))
    if min(la, lb, lc) < 1e-6:
        return None
    cosA = np.clip((lb * lb + lc * lc - la * la) / (2 * lb * lc), -1.0, 1.0)
    cosB = np.clip((la * la + lc * lc - lb * lb) / (2 * la * lc), -1.0, 1.0)
    cosC = np.clip((la * la + lb * lb - lc * lc) / (2 * la * lb), -1.0, 1.0)
    if min(cosA, cosB, cosC) <= -0.5:
        return None
    pts = np.array([a, b, c], dtype=float)
    p = pts.mean(axis=0)
    for _ in range(18):
        d = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])
        if np.any(d < 1e-7):
            return None
        w = 1.0 / d
        p = (pts * w[:, None]).sum(axis=0) / w.sum()
    return p


def solve_exact_2ecss(P, W_mat):
    """Exact Minimum-Weight 2-Edge-Connected Spanning Subgraph via HiGHS cutting-plane MILP (~0.1s)."""
    K = len(P)
    if K <= 3:
        return [(i, (i + 1) % K) for i in range(K)]
    cand = set()
    if K >= 4:
        try:
            for t in Delaunay(P).simplices:
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
                    cand.add((min(int(a), int(b)), max(int(a), int(b))))
        except Exception:
            pass
    D_euc = cdist(P, P)
    k_nn = min(K - 1, 15)
    for i in range(K):
        for j in np.argsort(D_euc[i], kind="stable")[1:k_nn + 1]:
            cand.add((min(i, int(j)), max(i, int(j))))
        for j in np.argsort(W_mat[i], kind="stable")[1:min(K - 1, 9) + 1]:
            if int(j) != i:
                cand.add((min(i, int(j)), max(i, int(j))))
    edges = sorted(cand)
    E = len(edges)
    costs = np.array([max(0.05, float(W_mat[u, v])) for u, v in edges], dtype=float)

    rows, cols, vals, lb = [], [], [], []
    rcnt = 0
    for u in range(K):
        for ei, (a, b) in enumerate(edges):
            if a == u or b == u:
                rows.append(rcnt)
                cols.append(ei)
                vals.append(1.0)
        lb.append(2.0)
        rcnt += 1

    integrality = np.ones(E, dtype=int)
    bounds = Bounds(np.zeros(E), np.ones(E))

    sel = None
    for _it in range(35):
        A = csc_matrix((vals, (rows, cols)), shape=(rcnt, E))
        res = milp(
            costs,
            integrality=integrality,
            bounds=bounds,
            constraints=LinearConstraint(A, lb, np.full(rcnt, np.inf)),
            options={"time_limit": 2.5},
        )
        if not res.success or res.x is None:
            break
        sel = [edges[i] for i in range(E) if res.x[i] > 0.5]
        G = nx.Graph()
        G.add_nodes_from(range(K))
        G.add_edges_from(sel)
        comps = list(nx.connected_components(G))
        added = 0
        if len(comps) > 1:
            for S in comps:
                for ei, (a, b) in enumerate(edges):
                    if (a in S) != (b in S):
                        rows.append(rcnt)
                        cols.append(ei)
                        vals.append(1.0)
                lb.append(2.0)
                rcnt += 1
                added += 1
        else:
            bridges = list(nx.bridges(G))
            if bridges:
                for u, v in bridges:
                    G2 = G.copy()
                    G2.remove_edge(u, v)
                    S = nx.node_connected_component(G2, u)
                    for ei, (a, b) in enumerate(edges):
                        if (a in S) != (b in S):
                            rows.append(rcnt)
                            cols.append(ei)
                            vals.append(1.0)
                    lb.append(2.0)
                    rcnt += 1
                    added += 1
        if added == 0:
            return sel
    return None


def solve_tsp_2opt(D):
    n = len(D)
    best_tour, best_len = None, 1e18
    step_s = max(1, n // 16)
    for s in range(0, n, step_s):
        vis = [False] * n
        tour = [s]
        vis[s] = True
        for _ in range(n - 1):
            cur = tour[-1]
            nxt = min((j for j in range(n) if not vis[j]), key=lambda j: D[cur, j])
            tour.append(nxt)
            vis[nxt] = True
        for _it in range(250):
            improved = False
            for i in range(n - 1):
                a = tour[i]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    b = tour[i + 1]
                    c, d = tour[j], tour[(j + 1) % n]
                    if D[a, c] + D[b, d] + 1e-9 < D[a, b] + D[c, d]:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        improved = True
            if not improved:
                break
        L = sum(D[tour[i], tour[(i + 1) % n]] for i in range(n))
        if L < best_len:
            best_len, best_tour = L, list(tour)
    return best_tour


class CityContext:
    def __init__(self, peaks, people):
        self.K = len(peaks)
        self.peaks = [[float(p[0]), float(p[1])] for p in peaks]
        arr = np.asarray(people, dtype=float)
        self.X = arr[:, :2].copy()
        self.pop = arr[:, 2].copy()
        self.tot_pop = float(self.pop.sum())
        self.M = len(self.pop)

        P = np.asarray(self.peaks, dtype=float)
        self.P = P
        self.Euc = cdist(P, P)
        self.Euc_safe = np.where(self.Euc > 1e-9, self.Euc, 1.0)
        self.inv_Euc = np.where(self.Euc > 1e-9, 1.0 / self.Euc_safe, 0.0)
        self.triu = np.triu(np.ones((self.K, self.K), dtype=bool), 1)

        d_pp = cdist(self.X, P)
        self.pk_pop = np.array([float(self.pop[d_pp[:, i] <= 2.5].sum()) for i in range(self.K)])
        pk_rad = np.hypot(P[:, 0], P[:, 1])
        m_sub = min(self.K, max(20, int(round(0.65 * self.K))))
        top_pop = np.argsort(-self.pk_pop, kind="stable")[:m_sub]
        top_cen = np.argsort(pk_rad, kind="stable")[:m_sub]
        self.masks = [self.triu]
        for sub in (top_pop, top_cen):
            m = np.zeros((self.K, self.K), dtype=bool)
            m[np.ix_(sub, sub)] = True
            m &= self.triu
            self.masks.append(m)
        self.mask_counts = [int(m.sum()) for m in self.masks]

        r = np.hypot(self.X[:, 0], self.X[:, 1])
        self.p2k = float(self.pop[self.pop >= 2000.0].sum() / self.tot_pop)
        self.p1k = float(self.pop[self.pop >= 1000.0].sum() / self.tot_pop)
        self.p500 = float(self.pop[self.pop >= 500.0].sum() / self.tot_pop)
        self.in15 = float(self.pop[r <= 15.0].sum() / self.tot_pop)
        self.t500 = float(np.sort(self.pop)[::-1][:500].sum() / self.tot_pop)

        # Horizontal grid rows (~0.927 km WorldPop rows -> 3-row sweeping!)
        ys_sorted = np.sort(self.X[:, 1])
        y_rows = []
        if len(ys_sorted) > 0:
            cur_sum, cur_cnt, cur_ref = ys_sorted[0], 1, ys_sorted[0]
            for yv in ys_sorted[1:]:
                if yv - cur_ref <= 0.12:
                    cur_sum += yv
                    cur_cnt += 1
                else:
                    y_rows.append(cur_sum / cur_cnt)
                    cur_sum, cur_cnt, cur_ref = yv, 1, yv
            y_rows.append(cur_sum / cur_cnt)
        self.y_rows = np.array(y_rows, dtype=float)
        self.row_band_cells = [
            np.flatnonzero(np.abs(self.X[:, 1] - yr) <= 0.975) for yr in self.y_rows
        ]
        xmin, xmax = float(self.X[:, 0].min()), float(self.X[:, 0].max())
        self.x_cols = np.arange(math.floor(xmin) + 0.5, math.ceil(xmax) + 0.5, 0.90)
        self.col_band_cells = [
            np.flatnonzero(np.abs(self.X[:, 0] - xc) <= 0.975) for xc in self.x_cols
        ]

        tree = cKDTree(self.X)
        self.cell_nbrs = [np.array(nb, dtype=np.int32) for nb in tree.query_ball_point(self.X, 1.85)]

        # Pairwise segment population along peak edges (for MILP pop-weighted 2-ECSS)
        self.peak_pair_dens = np.zeros((self.K, self.K), dtype=float)
        X32 = self.X.astype(np.float32)
        P32 = self.pop.astype(np.float32)
        pA, pB, pIJ = [], [], []
        for i in range(self.K):
            for j in range(i + 1, self.K):
                if self.Euc[i, j] <= 18.0:
                    pA.append(P[i])
                    pB.append(P[j])
                    pIJ.append((i, j))
        if pIJ:
            gains = batch_seg_gains(X32, P32, np.array(pA), np.array(pB))
            for g, (i, j) in zip(gains, pIJ):
                self.peak_pair_dens[i, j] = self.peak_pair_dens[j, i] = g / max(self.Euc[i, j], 1.0)
            mx = float(self.peak_pair_dens.max())
            if mx > 0:
                self.peak_pair_dens /= mx

        # Precompute exact MILP 2-ECSS (pure & pop-weighted) + fallback TSP
        self.ecss_pure = solve_exact_2ecss(P, self.Euc)
        if self.ecss_pure is None:
            t = solve_tsp_2opt(self.Euc)
            self.ecss_pure = [(t[i], t[(i + 1) % self.K]) for i in range(self.K)]
        W_pop = self.Euc * np.maximum(0.45, 1.0 - 0.50 * self.peak_pair_dens)
        self.ecss_pop = solve_exact_2ecss(P, W_pop) or self.ecss_pure

    def choose_adaptive_targets(self):

        if self.p2k >= 0.75:
            D_target = 1.395
        elif self.p2k >= 0.60:
            D_target = 1.460
        else:
            D_target = 1.495

        p_low = min(0.710, min(0.668 + 0.19 * max(0.0, self.in15 - 0.50), max(0.668, 0.865 * self.p500)))
        p_high = min(0.822, max(0.720, 0.45 * min(self.p2k, 0.85) + 0.36 * self.in15 + 0.250))
        alpha = max(0.0, min(1.0, (self.p2k - 0.66) / 0.14))
        P_target = (1.0 - alpha) * p_low + alpha * p_high
        if self.t500 > 0.88:
            P_target = max(P_target, 0.885)

        return D_target, P_target


class RailwayNet:
    def __init__(self, ctx):
        self.ctx = ctx
        self.K = ctx.K
        self.pts = [list(p) for p in ctx.peaks]
        self.adj = [{} for _ in range(self.K)]
        self.X = ctx.X
        self.pop = ctx.pop
        self.tot_pop = ctx.tot_pop
        self.M = ctx.M

    def clone(self):
        c = RailwayNet(self.ctx)
        c.pts = [list(p) for p in self.pts]
        c.adj = [dict(d) for d in self.adj]
        return c

    def add_node(self, pt):
        idx = len(self.pts)
        self.pts.append(clamp_pt(pt))
        self.adj.append({})
        return idx

    def add_edge(self, u, v):
        if u == v:
            return 0.0
        d = math.dist(self.pts[u], self.pts[v])
        self.adj[u][v] = d
        self.adj[v][u] = d
        return d

    def del_edge(self, u, v):
        self.adj[u].pop(v, None)
        self.adj[v].pop(u, None)

    def split_edge(self, a, b, q):
        self.del_edge(a, b)
        w = self.add_node(q)
        self.add_edge(a, w)
        self.add_edge(w, b)
        return w

    def edges_list(self):
        es = []
        for u, nbrs in enumerate(self.adj):
            for v, d in nbrs.items():
                if u < v:
                    es.append((u, v, d))
        return es

    def total_length(self):
        return sum(d for _, _, d in self.edges_list())

    def core_nodes(self):
        deg = {u: len(nbrs) for u, nbrs in enumerate(self.adj) if len(nbrs) > 0}
        q = [u for u, d in deg.items() if d == 1 and u >= self.K]
        removed = set()
        while q:
            u = q.pop()
            if u in removed:
                continue
            removed.add(u)
            for v in self.adj[u]:
                if v not in removed:
                    deg[v] -= 1
                    if deg[v] == 1 and v >= self.K:
                        q.append(v)
        return set(deg.keys()) - removed

    def is_connected_and_peaks_2ec(self):
        K = self.K
        n = len(self.pts)
        adj = self.adj
        active_cnt = 0
        for u in range(n):
            deg = len(adj[u])
            if u < K and deg < 2:
                return False
            if deg > 0:
                active_cnt += 1
        disc = [-1] * n
        low = [0] * n
        pk_sub = [0] * n
        disc[0] = low[0] = 0
        pk_sub[0] = 1
        timer = 1
        visited_cnt = 1
        stack = [(0, -1, iter(adj[0]))]
        while stack:
            u, par, it = stack[-1]
            v = next(it, None)
            if v is not None:
                if v == par:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    visited_cnt += 1
                    pk_sub[v] = 1 if v < K else 0
                    stack.append((v, u, iter(adj[v])))
                elif disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                stack.pop()
                if par != -1:
                    if low[u] < low[par]:
                        low[par] = low[u]
                    pk_sub[par] += pk_sub[u]
                    if low[u] > disc[par] and 0 < pk_sub[u] < K:
                        return False
        return pk_sub[0] == K and visited_cnt == active_cnt

    def split_all_crossings(self, max_splits=40):
        for _ in range(max_splits):
            edges = self.edges_list()
            pts = np.asarray(self.pts, dtype=float)
            found = None
            for i in range(len(edges)):
                a, b, _ = edges[i]
                pa, pb = pts[a], pts[b]
                xmin1, xmax1 = min(pa[0], pb[0]), max(pa[0], pb[0])
                ymin1, ymax1 = min(pa[1], pb[1]), max(pa[1], pb[1])
                for j in range(i + 1, len(edges)):
                    c, d, _ = edges[j]
                    if a == c or a == d or b == c or b == d:
                        continue
                    pc, pd = pts[c], pts[d]
                    if max(pc[0], pd[0]) < xmin1 or min(pc[0], pd[0]) > xmax1:
                        continue
                    if max(pc[1], pd[1]) < ymin1 or min(pc[1], pd[1]) > ymax1:
                        continue
                    ip = seg_intersect_interior(pa, pb, pc, pd)
                    if ip is not None:
                        found = (a, b, c, d, ip)
                        break
                if found:
                    break
            if not found:
                break
            a, b, c, d, ip = found
            self.del_edge(a, b)
            self.del_edge(c, d)
            w = self.add_node(ip)
            self.add_edge(a, w)
            self.add_edge(w, b)
            self.add_edge(c, w)
            self.add_edge(w, d)

    def peak_dists(self):
        n = len(self.pts)
        rows, cols, data = [], [], []
        for u, nbrs in enumerate(self.adj):
            for v, d in nbrs.items():
                rows.append(u)
                cols.append(v)
                data.append(d)
        mat = csr_matrix((data, (rows, cols)), shape=(n, n))
        return dijkstra(mat, directed=False, indices=np.arange(self.K))

    def eval_detours(self, D_kk):
        if not np.all(np.isfinite(D_kk)):
            return (99.0, 99.0, 99.0)
        ratios = D_kk * self.ctx.inv_Euc
        return tuple(float(ratios[m].sum() / c) for m, c in zip(self.ctx.masks, self.ctx.mask_counts))

    def eff_detour(self, D_kk=None):
        if D_kk is None:
            D_kk = self.peak_dists()[:, :self.K]
        d_all, d_pop, d_cen = self.eval_detours(D_kk)
        return max(d_all, d_pop - 0.012, d_cen - 0.012)

    def peak_bridges_info(self):
        G = nx.Graph()
        G.add_nodes_from(range(len(self.pts)))
        for u, nbrs in enumerate(self.adj):
            for v, d in nbrs.items():
                if u < v:
                    G.add_edge(u, v, km=d)
        bridges = list(nx.bridges(G))
        H = G.copy()
        H.remove_edges_from(bridges)
        part = {}
        for cid, comp in enumerate(nx.connected_components(H)):
            for u in comp:
                part[u] = cid
        T = nx.Graph()
        n_comp = max(part.values()) + 1 if part else 0
        T.add_nodes_from(range(n_comp))
        held = [0] * n_comp
        for p in range(self.K):
            held[part[p]] += 1
        for u, v in bridges:
            T.add_edge(part[u], part[v], km=G[u][v]["km"], orig=(min(u, v), max(u, v)))

        peak_br_edges = set()
        peak_br_km = 0.0
        peak_br_tree_edges = set()
        for c in nx.connected_components(T):
            total = sum(held[i] for i in c)
            if total == 0:
                continue
            root = next(iter(c))
            below = {}
            order = list(nx.dfs_postorder_nodes(T, root))
            par = {ch: pa for pa, ch in nx.dfs_edges(T, root)}
            for u in order:
                below[u] = below.get(u, 0) + held[u]
                if u in par:
                    p = par[u]
                    below[p] = below.get(p, 0) + below[u]
                    if 0 < below[u] < total:
                        e_data = T[u][p]
                        peak_br_km += e_data["km"]
                        peak_br_edges.add(e_data["orig"])
                        peak_br_tree_edges.add((min(u, p), max(u, p)))
        return peak_br_km, peak_br_edges, part, T, held, peak_br_tree_edges

    def compute_min_d2(self):
        min_d2 = np.full(self.M, np.inf, dtype=float)
        P = np.asarray(self.pts, dtype=float)
        for u, v, _ in self.edges_list():
            np.minimum(min_d2, seg_dists_sq(self.X, P[u], P[v]), out=min_d2)
        return min_d2

    def exact_coverage(self):
        min_d2 = self.compute_min_d2()
        return float(self.pop[min_d2 <= R_COV2].sum() / self.tot_pop), min_d2

    def build_backbone(self, D_bb, mode="ecss_pure", pop_bias=0.0):
        if mode == "ecss_pure":
            for a, b in self.ctx.ecss_pure:
                self.add_edge(a, b)
            self._reduce_detour_with_pinch(D_bb, pop_bias=0.25)
            return
        elif mode == "ecss_pop":
            for a, b in self.ctx.ecss_pop:
                self.add_edge(a, b)
            self._reduce_detour_with_pinch(D_bb, pop_bias=0.80)
            return
        elif mode == "ecss_chords":
            for a, b in self.ctx.ecss_pure:
                self.add_edge(a, b)
        elif mode == "pop_mst":
            W = self.ctx.Euc * np.maximum(0.42, 1.0 - pop_bias * self.ctx.peak_pair_dens)
            M = minimum_spanning_tree(W).tocoo()
            for a, b in zip(M.row, M.col):
                self.add_edge(int(a), int(b))
        else:
            M = minimum_spanning_tree(self.ctx.Euc).tocoo()
            for a, b in zip(M.row, M.col):
                self.add_edge(int(a), int(b))

        min_d2 = self.compute_min_d2()
        uncov = min_d2 > R_COV2

        # Phase 1a: Drive effective detour <= D_bb
        for _ in range(120):
            self.split_all_crossings()
            D = self.peak_dists()
            D_kk = D[:, :self.K]
            if self.eff_detour(D_kk) <= D_bb:
                break
            br_km, _, part, T_br, _, pk_br_te = self.peak_bridges_info()
            br_dist = {}
            if br_km > 0:
                T_pk = nx.Graph()
                T_pk.add_nodes_from(T_br.nodes)
                for u, v, d in T_br.edges(data=True):
                    w = d["km"] if (min(u, v), max(u, v)) in pk_br_te else 0.0
                    T_pk.add_edge(u, v, w=w)
                br_dist = dict(nx.all_pairs_dijkstra_path_length(T_pk, weight="w"))

            pts_arr = np.asarray(self.pts, dtype=float)
            n = len(self.pts)
            edges = self.edges_list()
            cands = []
            dist_all = cdist(pts_arr, pts_arr)
            for u in range(n):
                for v in range(u + 1, n):
                    if v in self.adj[u]:
                        continue
                    L = float(dist_all[u, v])
                    if L < 0.15 or L > 25.0:
                        continue
                    cur_d = D[u, v] if (u < self.K and v < self.K) else float(np.max(np.abs(D[:, u] - D[:, v])))
                    if cur_d <= L * 1.15:
                        continue
                    cands.append(((cur_d - L) / max(L, 0.25), "nn", (u, v), L))

            for u in range(self.K):
                pu = pts_arr[u]
                for a, b, Lab in edges:
                    if u == a or u == b or Lab < 0.8:
                        continue
                    pa, pb = pts_arr[a], pts_arr[b]
                    ab = pb - pa
                    t = float(np.dot(pu - pa, ab) / (Lab * Lab))
                    if t < 0.12 or t > 0.88:
                        continue
                    q = pa + t * ab
                    L = float(np.hypot(pu[0] - q[0], pu[1] - q[1]))
                    if L < 0.15 or L > 16.0:
                        continue
                    cur_d = min(D[u, a] + t * Lab, D[u, b] + (1.0 - t) * Lab)
                    if cur_d <= L * 1.15:
                        continue
                    cands.append(((cur_d - L) / max(L, 0.25), "ne", (u, a, b, t, q), L))

            if not cands:
                break
            cands.sort(key=lambda x: -x[0])
            top_cands = cands[:180]

            uncov_idx = np.flatnonzero(uncov)
            Xu32 = self.X[uncov_idx].astype(np.float32)
            Pu32 = self.pop[uncov_idx].astype(np.float32)
            A_c = np.array([pts_arr[pl[0]] for _, _, pl, _ in top_cands], dtype=float)
            B_c = np.array([pts_arr[pl[1]] if k == "nn" else pl[4] for _, k, pl, _ in top_cands], dtype=float)
            dpops = batch_seg_gains(Xu32, Pu32, A_c, B_c) / self.tot_pop

            cur_dets = self.eval_detours(D_kk)
            wts = [1.0 + (3.0 if cd > D_bb else 0.0) for cd in cur_dets]
            cur_obj = sum(w * cd for w, cd in zip(wts, cur_dets))
            pop_w = 0.25 + 0.65 * pop_bias

            best = None
            best_val = -1.0
            for ci, (_, kind, pl, L) in enumerate(top_cands):
                if kind == "nn":
                    u, v = pl
                    du, dv = D[:, u], D[:, v]
                    cu, cv = part[u], part[v]
                else:
                    u, a, b, t, q = pl
                    Lab = self.adj[a][b]
                    du = D[:, u]
                    dv = np.minimum(D[:, a] + t * Lab, D[:, b] + (1.0 - t) * Lab)
                    cu, cv = part[u], part[a]
                D_new = np.minimum(D_kk, np.minimum(du[:, None] + L + dv[None, :], dv[:, None] + L + du[None, :]))
                new_dets = self.eval_detours(D_new)
                delta_det = cur_obj - sum(w * nd for w, nd in zip(wts, new_dets))
                if delta_det <= 1e-6:
                    continue
                saved_br = br_dist.get(cu, {}).get(cv, 0.0) if br_km > 0 else 0.0
                val = (delta_det + 0.002 * saved_br + pop_w * dpops[ci]) / max(L, 0.25)
                if val > best_val:
                    best_val = val
                    best = (kind, pl, A_c[ci], B_c[ci])

            if best is None:
                break
            kind, pl, pa, pb = best
            if kind == "nn":
                self.add_edge(pl[0], pl[1])
            else:
                u, a, b, t, q = pl
                w = self.split_edge(a, b, q)
                self.add_edge(u, w)
            np.minimum(min_d2, seg_dists_sq(self.X, pa, pb), out=min_d2)
            uncov = min_d2 > R_COV2

        # Phase 1b: Close ALL remaining peak bridges
        for _ in range(80):
            if self.is_connected_and_peaks_2ec():
                break
            br_km, _, part, T_br, held, pk_br_te = self.peak_bridges_info()
            if br_km <= 1e-9:
                break
            D = self.peak_dists()
            D_kk = D[:, :self.K]
            cur_eff = self.eff_detour(D_kk)

            T_pk = nx.Graph()
            T_pk.add_nodes_from(T_br.nodes)
            pk_deg = {c: 0 for c in T_br.nodes}
            for u, v, d in T_br.edges(data=True):
                if (min(u, v), max(u, v)) in pk_br_te:
                    T_pk.add_edge(u, v, w=d["km"])
                    pk_deg[u] += 1
                    pk_deg[v] += 1
                else:
                    T_pk.add_edge(u, v, w=0.0)
            br_dist = dict(nx.all_pairs_dijkstra_path_length(T_pk, weight="w"))
            leaf_comps = {c for c, deg in pk_deg.items() if deg == 1 and held[c] > 0}

            pts_arr = np.asarray(self.pts, dtype=float)
            n = len(self.pts)
            edges = self.edges_list()
            dist_all = cdist(pts_arr, pts_arr)

            raw_cands = []
            for u in range(n):
                cu = part[u]
                for v in range(u + 1, n):
                    cv = part[v]
                    if cu == cv or v in self.adj[u]:
                        continue
                    sbr = br_dist[cu].get(cv, 0.0)
                    if sbr <= 1e-9:
                        continue
                    L = float(dist_all[u, v])
                    nl = (1 if cu in leaf_comps else 0) + (1 if cv in leaf_comps else 0)
                    raw_cands.append(((sbr + 3.0 * nl) / max(L, 0.2), "nn", (u, v), L, sbr, nl))

            for u in range(n):
                cu = part[u]
                if cu not in leaf_comps and pk_deg[cu] == 0:
                    continue
                pu = pts_arr[u]
                for a, b, Lab in edges:
                    if u == a or u == b or Lab < 0.5:
                        continue
                    ca, cb = part[a], part[b]
                    sbr = min(br_dist[cu].get(ca, 0.0), br_dist[cu].get(cb, 0.0))
                    if sbr <= 1e-9:
                        continue
                    pa, pb = pts_arr[a], pts_arr[b]
                    ab = pb - pa
                    t = float(np.dot(pu - pa, ab) / (Lab * Lab))
                    if t < 0.08 or t > 0.92:
                        continue
                    q = pa + t * ab
                    L = float(np.hypot(pu[0] - q[0], pu[1] - q[1]))
                    nl = (1 if cu in leaf_comps else 0) + (1 if (ca in leaf_comps and ca == cb) else 0)
                    raw_cands.append(((sbr + 3.0 * nl) / max(L, 0.2), "ne", (u, a, b, t, q), L, sbr, nl))

            if not raw_cands:
                break
            raw_cands.sort(key=lambda x: -x[0])
            top_rc = raw_cands[:150]
            uncov_idx = np.flatnonzero(uncov)
            Xu32 = self.X[uncov_idx].astype(np.float32)
            Pu32 = self.pop[uncov_idx].astype(np.float32)
            A_c = np.array([pts_arr[pl[0]] for _, _, pl, _, _, _ in top_rc], dtype=float)
            B_c = np.array([pts_arr[pl[1]] if k == "nn" else pl[4] for _, k, pl, _, _, _ in top_rc], dtype=float)
            dpops = batch_seg_gains(Xu32, Pu32, A_c, B_c) / self.tot_pop

            best = None
            best_val = -1.0
            for ci, (_, kind, pl, L, sbr, nl) in enumerate(top_rc):
                if kind == "nn":
                    u, v = pl
                    du, dv = D[:, u], D[:, v]
                else:
                    u, a, b, t, q = pl
                    Lab = self.adj[a][b]
                    du = D[:, u]
                    dv = np.minimum(D[:, a] + t * Lab, D[:, b] + (1.0 - t) * Lab)
                D_new = np.minimum(D_kk, np.minimum(du[:, None] + L + dv[None, :], dv[:, None] + L + du[None, :]))
                ddet = max(0.0, cur_eff - self.eff_detour(D_new))
                val = (sbr + 2.5 * nl + 6.0 * ddet + (25.0 + 40.0 * pop_bias) * dpops[ci]) / max(L, 0.2)
                if val > best_val:
                    best_val = val
                    best = (kind, pl, A_c[ci], B_c[ci])

            if best is None:
                break
            kind, pl, pa, pb = best
            if kind == "nn":
                self.add_edge(pl[0], pl[1])
            else:
                u, a, b, t, q = pl
                w = self.split_edge(a, b, q)
                self.add_edge(u, w)
            np.minimum(min_d2, seg_dists_sq(self.X, pa, pb), out=min_d2)
            uncov = min_d2 > R_COV2

        self.split_all_crossings()
        self._backbone_cleanup(D_bb)

    def _reduce_detour_with_pinch(self, D_bb, pop_bias=0.30):
        """Drive 2-EC graph detour <= D_bb using edge-pair pinches, safe node pinches, chords & T-junctions."""
        min_d2 = self.compute_min_d2()
        uncov = min_d2 > R_COV2

        for _ in range(60):
            self.split_all_crossings()
            D = self.peak_dists()
            D_kk = D[:, :self.K]
            if self.eff_detour(D_kk) <= D_bb:
                break
            cur_dets = self.eval_detours(D_kk)
            wts = [1.0 + (3.0 if cd > D_bb else 0.0) for cd in cur_dets]
            cur_obj = sum(w * cd for w, cd in zip(wts, cur_dets))

            edges = self.edges_list()
            pts = np.asarray(self.pts, dtype=float)
            n = len(self.pts)
            best = None
            best_val = -1.0

            # 1. Edge-Pair Pinch (strictly preserves 2-EC!)
            for i in range(len(edges)):
                a, b, Lab = edges[i]
                pa, pb = pts[a], pts[b]
                ma = 0.5 * (pa + pb)
                for j in range(i + 1, len(edges)):
                    c, d, Lcd = edges[j]
                    if a == c or a == d or b == c or b == d:
                        continue
                    pc, pd = pts[c], pts[d]
                    if math.dist(ma, 0.5 * (pc + pd)) > 0.5 * (Lab + Lcd) + 5.0:
                        continue
                    best_p = None
                    for t1 in (0.25, 0.5, 0.75):
                        p1 = pa + t1 * (pb - pa)
                        t2 = float(np.clip(np.dot(p1 - pc, pd - pc) / max(Lcd * Lcd, 1e-9), 0.12, 0.88))
                        p2 = pc + t2 * (pd - pc)
                        t1r = float(np.clip(np.dot(p2 - pa, pb - pa) / max(Lab * Lab, 1e-9), 0.12, 0.88))
                        p1r = pa + t1r * (pb - pa)
                        gap = float(np.hypot(*(p1r - p2)))
                        if best_p is None or gap < best_p[0]:
                            best_p = (gap, 0.5 * (p1r + p2))
                    gap, X = best_p
                    if gap > 5.0:
                        continue
                    dL = max(0.0, (math.dist(pa, X) + math.dist(X, pb) - Lab) + (math.dist(pc, X) + math.dist(X, pd) - Lcd))
                    if dL > 4.5:
                        continue
                    d_ab = np.minimum(D[:, a] + math.dist(pa, X), D[:, b] + math.dist(pb, X))
                    d_cd = np.minimum(D[:, c] + math.dist(pc, X), D[:, d] + math.dist(pd, X))
                    D_new = np.minimum(D_kk, np.minimum(d_ab[:, None] + d_cd[None, :], d_cd[:, None] + d_ab[None, :]))
                    delta = cur_obj - sum(w * nd for w, nd in zip(wts, self.eval_detours(D_new)))
                    if delta > 1e-5:
                        val = delta / max(dL, 0.10)
                        if val > best_val:
                            best_val = val
                            best = ("pinch", (a, b, c, d, X))

            # 2. Safe Node-Edge Pinch (u not adjacent to c or d -> strictly preserves 2-EC!)
            for u in range(n):
                pu = pts[u]
                for c, d, Lcd in edges:
                    if u == c or u == d or u in self.adj[c] or u in self.adj[d] or Lcd < 1.0:
                        continue
                    pc, pd = pts[c], pts[d]
                    dL = max(0.0, math.dist(pc, pu) + math.dist(pu, pd) - Lcd)
                    if dL > 4.0:
                        continue
                    du = D[:, u]
                    d_cd = np.minimum(D[:, c] + math.dist(pc, pu), D[:, d] + math.dist(pd, pu))
                    D_new = np.minimum(D_kk, np.minimum(du[:, None] + d_cd[None, :], d_cd[:, None] + du[None, :]))
                    delta = cur_obj - sum(w * nd for w, nd in zip(wts, self.eval_detours(D_new)))
                    if delta > 1e-5:
                        val = delta / max(dL, 0.10)
                        if val > best_val:
                            best_val = val
                            best = ("node_pinch", (u, c, d))

            # 3. Top Node-Node Chords + T-junctions (with pop_bias tie-break!)
            dist_all = cdist(pts, pts)
            cands = []
            for u in range(n):
                for v in range(u + 1, n):
                    if v in self.adj[u]:
                        continue
                    L = float(dist_all[u, v])
                    if L < 0.15 or L > 22.0:
                        continue
                    cur_d = D[u, v] if (u < self.K and v < self.K) else float(np.max(np.abs(D[:, u] - D[:, v])))
                    if cur_d <= L * 1.15:
                        continue
                    cands.append(((cur_d - L) / max(L, 0.25), "nn", (u, v), L))
            for u in range(self.K):
                pu = pts[u]
                for a, b, Lab in edges:
                    if u == a or u == b or Lab < 0.8:
                        continue
                    pa, pb = pts[a], pts[b]
                    ab = pb - pa
                    t = float(np.dot(pu - pa, ab) / (Lab * Lab))
                    if t < 0.12 or t > 0.88:
                        continue
                    q = pa + t * ab
                    L = float(np.hypot(pu[0] - q[0], pu[1] - q[1]))
                    if L < 0.15 or L > 16.0:
                        continue
                    cur_d = min(D[u, a] + t * Lab, D[u, b] + (1.0 - t) * Lab)
                    if cur_d <= L * 1.15:
                        continue
                    cands.append(((cur_d - L) / max(L, 0.25), "ne", (u, a, b, t, q), L))

            cands.sort(key=lambda x: -x[0])
            top_c = cands[:160]
            if top_c:
                ui = np.flatnonzero(uncov)
                Xu32 = self.X[ui].astype(np.float32)
                Pu32 = self.pop[ui].astype(np.float32)
                A_c = np.array([pts[pl[0]] for _, _, pl, _ in top_c], dtype=float)
                B_c = np.array([pts[pl[1]] if k == "nn" else pl[4] for _, k, pl, _ in top_c], dtype=float)
                dpops = batch_seg_gains(Xu32, Pu32, A_c, B_c) / self.tot_pop
                for ci, (_, kind, pl, L) in enumerate(top_c):
                    if kind == "nn":
                        u, v = pl
                        du, dv = D[:, u], D[:, v]
                    else:
                        u, a, b, t, q = pl
                        Lab = self.adj[a][b]
                        du = D[:, u]
                        dv = np.minimum(D[:, a] + t * Lab, D[:, b] + (1.0 - t) * Lab)
                    D_new = np.minimum(D_kk, np.minimum(du[:, None] + L + dv[None, :], dv[:, None] + L + du[None, :]))
                    delta = cur_obj - sum(w * nd for w, nd in zip(wts, self.eval_detours(D_new)))
                    if delta > 1e-5:
                        val = (delta + pop_bias * dpops[ci]) / max(L, 0.15)
                        if val > best_val:
                            best_val = val
                            best = (kind, pl)

            if best is None:
                break
            kind, pl = best
            if kind == "pinch":
                a, b, c, d, X = pl
                self.del_edge(a, b)
                self.del_edge(c, d)
                w = self.add_node(X)
                self.add_edge(a, w)
                self.add_edge(w, b)
                self.add_edge(c, w)
                self.add_edge(w, d)
                min_d2 = self.compute_min_d2()
            elif kind == "node_pinch":
                u, c, d = pl
                self.del_edge(c, d)
                self.add_edge(c, u)
                self.add_edge(u, d)
                min_d2 = self.compute_min_d2()
            elif kind == "nn":
                self.add_edge(pl[0], pl[1])
                np.minimum(min_d2, seg_dists_sq(self.X, np.array(self.pts[pl[0]]), np.array(self.pts[pl[1]])), out=min_d2)
            else:
                u, a, b, t, q = pl
                w = self.split_edge(a, b, q)
                self.add_edge(u, w)
                np.minimum(min_d2, seg_dists_sq(self.X, np.array(self.pts[u]), np.array(self.pts[w])), out=min_d2)
            uncov = min_d2 > R_COV2

        self.split_all_crossings()
        self._backbone_cleanup(D_bb)

    def _backbone_cleanup(self, D_lim):
        changed = True
        while changed:
            changed = False
            for u, v, d in sorted(self.edges_list(), key=lambda e: -e[2]):
                if v not in self.adj[u]:
                    continue
                if (u < self.K and len(self.adj[u]) <= 2) or (v < self.K and len(self.adj[v]) <= 2):
                    continue
                self.del_edge(u, v)
                if self.is_connected_and_peaks_2ec() and self.eff_detour() <= D_lim:
                    changed = True
                else:
                    self.add_edge(u, v)
            for w in range(self.K, len(self.pts)):
                if len(self.adj[w]) == 2:
                    a, b = list(self.adj[w].keys())
                    if b not in self.adj[a]:
                        self.del_edge(w, a)
                        self.del_edge(w, b)
                        self.add_edge(a, b)
                        if self.is_connected_and_peaks_2ec() and self.eff_detour() <= D_lim:
                            changed = True
                        else:
                            self.del_edge(a, b)
                            self.add_edge(w, a)
                            self.add_edge(w, b)

        # Targeted Long-Edge 1-Swap
        for _pass in range(2):
            improved = False
            edges_now = sorted(self.edges_list(), key=lambda e: -e[2])
            pts_arr = np.asarray(self.pts, dtype=float)
            active_nodes = [u for u in range(len(self.pts)) if len(self.adj[u]) > 0]
            for a, b, dab in edges_now[:45]:
                if b not in self.adj[a] or dab < 2.0:
                    continue
                self.del_edge(a, b)
                best_rep = None
                best_L = dab - 0.08
                need = [u for u in (a, b) if (u < self.K and len(self.adj[u]) < 2)]
                src_nodes = need if need else [a, b]
                cands_rep = []
                for u in src_nodes:
                    pu = pts_arr[u]
                    for v in active_nodes:
                        if v == u or v == a or v == b or v in self.adj[u]:
                            continue
                        L = float(np.hypot(pu[0] - pts_arr[v, 0], pu[1] - pts_arr[v, 1]))
                        if 0.1 < L < best_L:
                            cands_rep.append((L, "nn", (u, v)))
                    for x, y, Lxy in self.edges_list():
                        if u == x or u == y or Lxy < 0.6:
                            continue
                        px_, py_ = pts_arr[x], pts_arr[y]
                        xy = py_ - px_
                        t = float(np.dot(pu - px_, xy) / (Lxy * Lxy))
                        if t < 0.10 or t > 0.90:
                            continue
                        q = px_ + t * xy
                        L = float(np.hypot(pu[0] - q[0], pu[1] - q[1]))
                        if 0.1 < L < best_L:
                            cands_rep.append((L, "ne", (u, x, y, q)))
                cands_rep.sort(key=lambda x: x[0])
                for L, kind, pl in cands_rep[:16]:
                    if kind == "nn":
                        u, v = pl
                        self.add_edge(u, v)
                        if self.is_connected_and_peaks_2ec() and self.eff_detour() <= D_lim:
                            best_rep = ("nn", pl)
                            break
                        self.del_edge(u, v)
                    else:
                        u, x, y, q = pl
                        w = self.split_edge(x, y, q)
                        self.add_edge(u, w)
                        if self.is_connected_and_peaks_2ec() and self.eff_detour() <= D_lim:
                            best_rep = ("ne", pl)
                            pts_arr = np.asarray(self.pts, dtype=float)
                            active_nodes.append(w)
                            break
                        self.del_edge(u, w)
                        self.del_edge(x, w)
                        self.del_edge(y, w)
                        self.add_edge(x, y)
                        self.pts.pop()
                        self.adj.pop()
                if best_rep is not None:
                    improved = True
                else:
                    self.add_edge(a, b)
            if not improved:
                break

        # Fermat Steiner Y-junctions
        for _pass in range(2):
            improved = False
            n_cur = len(self.pts)
            for w in range(n_cur):
                nbrs = list(self.adj[w].keys())
                if len(nbrs) < 3:
                    continue
                pw = np.array(self.pts[w], dtype=float)
                best_pair = None
                best_gain = 0.05
                for i in range(len(nbrs)):
                    for j in range(i + 1, len(nbrs)):
                        a, b = nbrs[i], nbrs[j]
                        pa = np.array(self.pts[a], dtype=float)
                        pb = np.array(self.pts[b], dtype=float)
                        s = fermat_point(pw, pa, pb)
                        if s is None:
                            continue
                        old_len = self.adj[w][a] + self.adj[w][b]
                        new_len = float(np.hypot(*(pw - s)) + np.hypot(*(pa - s)) + np.hypot(*(pb - s)))
                        if old_len - new_len > best_gain:
                            best_gain = old_len - new_len
                            best_pair = (a, b, s)
                if best_pair is not None:
                    a, b, s = best_pair
                    self.del_edge(w, a)
                    self.del_edge(w, b)
                    sid = self.add_node(s)
                    self.add_edge(w, sid)
                    self.add_edge(sid, a)
                    self.add_edge(sid, b)
                    if self.is_connected_and_peaks_2ec() and self.eff_detour() <= D_lim:
                        improved = True
                    else:
                        self.del_edge(w, sid)
                        self.del_edge(sid, a)
                        self.del_edge(sid, b)
                        self.add_edge(w, a)
                        self.add_edge(w, b)
            if not improved:
                break

        # Weiszfeld relax non-peak junctions
        for _pass in range(4):
            for w in range(self.K, len(self.pts)):
                nbrs = list(self.adj[w].keys())
                if len(nbrs) < 3:
                    continue
                old_pt = list(self.pts[w])
                nb_pts = np.array([self.pts[u] for u in nbrs], dtype=float)
                p = np.array(old_pt, dtype=float)
                for _ in range(8):
                    d = np.hypot(nb_pts[:, 0] - p[0], nb_pts[:, 1] - p[1])
                    if np.any(d < 1e-6):
                        break
                    wt = 1.0 / d
                    p = (nb_pts * wt[:, None]).sum(axis=0) / wt.sum()
                old_l = sum(self.adj[w][u] for u in nbrs)
                new_l = float(np.hypot(nb_pts[:, 0] - p[0], nb_pts[:, 1] - p[1]).sum())
                if old_l - new_l < 0.01:
                    continue
                for alpha in (1.0, 0.5, 0.25):
                    cand = clamp_pt((1.0 - alpha) * np.array(old_pt) + alpha * p)
                    self.pts[w] = cand
                    for u in nbrs:
                        self.add_edge(w, u)
                    if self.eff_detour() <= D_lim:
                        break
                else:
                    self.pts[w] = old_pt
                    for u in nbrs:
                        self.add_edge(w, u)

    def bend_backbone_into_density(self, D_target, P_target, max_bends=85, max_reach=4.2):
        """Curve backbone edges through dense uncovered neighborhoods within D_target!"""
        edges = self.edges_list()
        pts = np.asarray(self.pts, dtype=float)
        counts = np.zeros(self.M, dtype=np.int32)
        ecells = {}
        for u, v, _ in edges:
            idx = np.flatnonzero(seg_dists_sq(self.X, pts[u], pts[v]) <= R_COV2)
            ecells[(u, v)] = idx
            counts[idx] += 1
        blocked = set()
        y_rows = self.ctx.y_rows

        for _ in range(max_bends):
            if float(self.pop[counts > 0].sum()) / self.tot_pop >= P_target:
                break
            c_edges = [e for e in self.edges_list() if e[2] >= 1.4 and (min(e[0], e[1]), max(e[0], e[1])) not in blocked]
            if not c_edges:
                break
            pts = np.asarray(self.pts, dtype=float)
            ui = np.flatnonzero(counts == 0)
            if len(ui) == 0:
                break
            Xu = self.X[ui]
            Pu = self.pop[ui]
            Xu32 = Xu.astype(np.float32)
            Pu32 = Pu.astype(np.float32)

            b_groups, b_meta = [], []
            for u, v, Lab in c_edges:
                pu, pv = pts[u], pts[v]
                xmin, xmax = min(pu[0], pv[0]) - max_reach, max(pu[0], pv[0]) + max_reach
                ymin, ymax = min(pu[1], pv[1]) - max_reach, max(pu[1], pv[1]) + max_reach
                sub = np.flatnonzero((Xu[:, 0] >= xmin) & (Xu[:, 0] <= xmax) & (Xu[:, 1] >= ymin) & (Xu[:, 1] <= ymax))
                if len(sub) == 0:
                    continue
                d2, t, px, py = seg_proj_all(Xu[sub], pu, pv)
                m = (d2 <= max_reach * max_reach) & (t >= 0.08) & (t <= 0.92)
                locs = np.flatnonzero(m)
                if len(locs) == 0:
                    continue
                ds = np.sqrt(d2[locs])
                scores1 = Pu[sub[locs]] / np.maximum(ds - R_COV, 0.20)
                pick = set(locs[np.argsort(-scores1)[:2]].tolist())
                pick.add(int(locs[int(np.argmax(Pu[sub[locs]]))]))
                for loc in pick:
                    c = Xu[sub[loc]]
                    d_c = float(math.sqrt(d2[loc]))
                    p_proj = np.array([px[loc], py[loc]])
                    pull_r = R_COV if d_c <= 2.2 else 0.55
                    if d_c <= pull_r + 0.05:
                        continue
                    q_list = [np.array(clamp_pt(c + (pull_r / d_c) * (p_proj - c)), dtype=float)]
                    if abs(pv[1] - pu[1]) <= 3.0 and len(y_rows) > 0:
                        yr = float(y_rows[int(np.argmin(np.abs(y_rows - q_list[0][1])))])
                        if abs(yr - q_list[0][1]) <= 0.45:
                            q_list.append(np.array(clamp_pt([q_list[0][0], yr]), dtype=float))
                    for q in q_list:
                        dL = float(np.hypot(*(pu - q)) + np.hypot(*(pv - q)) - Lab)
                        if dL < 0.01 or dL > 3.2:
                            continue
                        b_groups.append([(pu, q), (q, pv)])
                        b_meta.append((u, v, q, p_proj, Lab, dL))

            if not b_meta:
                break
            gains = batch_multi_seg_gains(Xu32, Pu32, b_groups)
            order = np.argsort(-(gains / np.maximum([m[5] for m in b_meta], 0.05)))

            committed = False
            for ci in order[:28]:
                if gains[ci] <= 0:
                    break
                u, v, q, p_proj, Lab, dL = b_meta[ci]
                if v not in self.adj[u]:
                    continue
                ekey = (min(u, v), max(u, v))
                if ekey in blocked:
                    continue
                old_idx = ecells.get(ekey, np.empty(0, dtype=int))
                uniq_old = old_idx[counts[old_idx] == 1]

                chosen_q = None
                for frac in (1.0, 0.55):
                    qc = q if frac == 1.0 else np.array(clamp_pt((1.0 - frac) * p_proj + frac * q), dtype=float)
                    dLc = dL if frac == 1.0 else float(np.hypot(*(pts[u] - qc)) + np.hypot(*(pts[v] - qc)) - Lab)
                    if dLc < 0.008:
                        continue
                    g_val = float(gains[ci]) if frac == 1.0 else float(
                        Pu[(seg_dists_sq(Xu, pts[u], qc) <= R_COV2) | (seg_dists_sq(Xu, qc, pts[v]) <= R_COV2)].sum()
                    )
                    lost_pop = 0.0
                    if len(uniq_old) > 0:
                        Xuo = self.X[uniq_old]
                        still = (seg_dists_sq(Xuo, pts[u], qc) <= R_COV2) | (seg_dists_sq(Xuo, qc, pts[v]) <= R_COV2)
                        lost_pop = float(self.pop[uniq_old[~still]].sum())
                    net_gain = g_val - lost_pop
                    if net_gain / max(dLc, 0.05) < 0.00095 * self.tot_pop:
                        continue
                    w = self.split_edge(u, v, qc)
                    if self.eff_detour() <= D_target:
                        chosen_q = (w, qc)
                        break
                    self.del_edge(u, w)
                    self.del_edge(w, v)
                    self.add_edge(u, v)
                    self.pts.pop()
                    self.adj.pop()
                    if frac < 1.0:
                        blocked.add(ekey)

                if chosen_q is None:
                    continue
                w, _ = chosen_q
                counts[old_idx] -= 1
                ecells.pop(ekey, None)
                for a1, b1 in ((u, w), (w, v)):
                    k1 = (min(a1, b1), max(a1, b1))
                    nidx = np.flatnonzero(seg_dists_sq(self.X, np.array(self.pts[a1]), np.array(self.pts[b1])) <= R_COV2)
                    ecells[k1] = nidx
                    counts[nidx] += 1
                committed = True
                break
            if not committed:
                break

    def _nearest_graph_point(self, q, A, B, AB, L2):
        q32 = np.asarray(q, dtype=np.float32)
        t = ((q32[0] - A[:, 0]) * AB[:, 0] + (q32[1] - A[:, 1]) * AB[:, 1]) / L2
        t = np.clip(t, np.float32(0.0), np.float32(1.0))
        px = A[:, 0] + t * AB[:, 0]
        py = A[:, 1] + t * AB[:, 1]
        d2 = (q32[0] - px) ** 2 + (q32[1] - py) ** 2
        ei = int(np.argmin(d2))
        return ei, float(t[ei]), np.array([float(px[ei]), float(py[ei])], dtype=float), float(math.sqrt(d2[ei]))

    def grow_coverage(self, D_target, P_target, stub_floor=0.14):
        backbone_edges = {(min(u, v), max(u, v)) for u, v, _ in self.edges_list()}
        blocked_bends = set()

        edges = self.edges_list()

        def full_refresh_nearest():
            nonlocal edges
            edges = self.edges_list()
            pts_arr = np.asarray(self.pts, dtype=float)
            A = np.array([pts_arr[u] for u, _, _ in edges], dtype=np.float32)
            B = np.array([pts_arr[v] for _, v, _ in edges], dtype=np.float32)
            AB = B - A
            L2 = np.maximum(AB[:, 0] ** 2 + AB[:, 1] ** 2, np.float32(1e-12))
            X32 = self.X.astype(np.float32)
            t_mat = ((X32[:, 0:1] - A[None, :, 0]) * AB[None, :, 0] + (X32[:, 1:2] - A[None, :, 1]) * AB[None, :, 1]) / L2[None, :]
            np.clip(t_mat, np.float32(0.0), np.float32(1.0), out=t_mat)
            px = A[None, :, 0] + t_mat * AB[None, :, 0]
            py = A[None, :, 1] + t_mat * AB[None, :, 1]
            d2_mat = (X32[:, 0:1] - px) ** 2 + (X32[:, 1:2] - py) ** 2
            be = np.argmin(d2_mat, axis=1)
            ri = np.arange(self.M)
            bd2 = d2_mat[ri, be].astype(np.float64)
            bt = t_mat[ri, be].astype(np.float64)
            bp = np.column_stack([px[ri, be], py[ri, be]]).astype(np.float64)
            return bd2, be, bt, bp, A, B, AB, L2

        best_d2, best_e, best_t, best_p, A, B, AB, L2 = full_refresh_nearest()
        cov_pop = float(self.pop[best_d2 <= R_COV2].sum())

        def incremental_add_edge(u, v):
            nonlocal edges, A, B, AB, L2
            pa = np.array(self.pts[u], dtype=float)
            pb = np.array(self.pts[v], dtype=float)
            d_uv = float(np.hypot(*(pb - pa)))
            ei = len(edges)
            edges.append((min(u, v), max(u, v), d_uv))
            a32 = pa.astype(np.float32)[None, :]
            b32 = pb.astype(np.float32)[None, :]
            ab32 = b32 - a32
            l232 = np.maximum(ab32[:, 0] ** 2 + ab32[:, 1] ** 2, np.float32(1e-12))
            A = np.vstack([A, a32])
            B = np.vstack([B, b32])
            AB = np.vstack([AB, ab32])
            L2 = np.concatenate([L2, l232])
            d2_new, t_new, px_new, py_new = seg_proj_all(self.X, pa, pb)
            imp = d2_new < best_d2
            if np.any(imp):
                best_d2[imp] = d2_new[imp]
                best_e[imp] = ei
                best_t[imp] = t_new[imp]
                best_p[imp, 0] = px_new[imp]
                best_p[imp, 1] = py_new[imp]

        def incremental_split_edge(old_ei, u, v, p_split):
            w = self.split_edge(u, v, p_split)
            ekey = (min(u, v), max(u, v))
            if ekey in backbone_edges:
                backbone_edges.discard(ekey)
                backbone_edges.add((min(u, w), max(u, w)))
                backbone_edges.add((min(w, v), max(w, v)))
            pu = np.array(self.pts[u], dtype=float)
            pw = np.array(self.pts[w], dtype=float)
            edges[old_ei] = (min(u, w), max(u, w), float(np.hypot(*(pw - pu))))
            A[old_ei] = pu.astype(np.float32)
            B[old_ei] = pw.astype(np.float32)
            AB[old_ei] = B[old_ei] - A[old_ei]
            L2[old_ei] = max(float(AB[old_ei, 0] ** 2 + AB[old_ei, 1] ** 2), 1e-12)
            aff = np.flatnonzero(best_e == old_ei)
            if len(aff) > 0:
                d2_1, t_1, px_1, py_1 = seg_proj_all(self.X[aff], pu, pw)
                best_d2[aff] = d2_1
                best_t[aff] = t_1
                best_p[aff, 0] = px_1
                best_p[aff, 1] = py_1
            incremental_add_edge(w, v)
            return w

        for step in range(900):
            if cov_pop / self.tot_pop >= P_target:
                break
            uncov = best_d2 > R_COV2
            uncov_idx = np.flatnonzero(uncov)
            if len(uncov_idx) == 0:
                break

            pts_arr = np.asarray(self.pts, dtype=float)
            Xu = self.X[uncov_idx]
            Xu32 = Xu.astype(np.float32)
            Pu32 = self.pop[uncov_idx].astype(np.float32)
            u_d = np.sqrt(best_d2[uncov_idx])
            u_e = best_e[uncov_idx]
            u_t = best_t[uncov_idx]
            u_p = best_p[uncov_idx]
            cands = []

            # --- TYPE A: Elastic Bends (NEVER globally lock out outer non-critical edges!) ---
            near_bend = np.flatnonzero((u_d <= 2.55) & (u_t >= 0.12) & (u_t <= 0.88))
            if len(near_bend) > 0:
                nb_pop = self.pop[uncov_idx[near_bend]]
                nb_ex = np.maximum(u_d[near_bend] - R_COV, 0.05)
                order = np.argsort(-(nb_pop / nb_ex))[:18]
                b_groups, b_meta = [], []
                for k_i in order:
                    loc = near_bend[k_i]
                    e_i = int(u_e[loc])
                    u, v, Lab = edges[e_i]
                    if Lab < 1.1 or v not in self.adj[u]:
                        continue
                    ekey = (min(u, v), max(u, v))
                    if ekey in blocked_bends:
                        continue
                    c = Xu[loc]
                    p_proj = u_p[loc]
                    d_c = float(u_d[loc])
                    q = np.array(clamp_pt(c + (R_COV / d_c) * (p_proj - c)), dtype=float)
                    dL = float(np.hypot(*(pts_arr[u] - q)) + np.hypot(*(pts_arr[v] - q)) - Lab)
                    if dL <= 1e-4 or dL > 1.6:
                        continue
                    b_groups.append([(pts_arr[u], q), (q, pts_arr[v])])
                    b_meta.append((u, v, q, dL))
                if b_meta:
                    gains = batch_multi_seg_gains(Xu32, Pu32, b_groups)
                    for g, (u, v, q, dL) in zip(gains, b_meta):
                        if g > 0:
                            cands.append((g / max(dL, 0.04), "bend", (u, v, q), dL))

            # --- TYPE B: Pre-Scored Sub-Interval 3-Row Horizontal & Vertical Corridors ---
            pre_corrs = []

            def collect_axis_corridors(is_horiz, coords_arr, bands_list, max_lines):
                line_scores = []
                for li, band in enumerate(bands_list):
                    if len(band) == 0:
                        continue
                    bu = band[uncov[band]]
                    if len(bu) < 3:
                        continue
                    line_scores.append((float(self.pop[bu].sum()), li, bu))
                line_scores.sort(key=lambda x: -x[0])

                ax = 0 if is_horiz else 1
                perp = 1 - ax
                yA, yB = A[:, perp], B[:, perp]
                xA, xB = A[:, ax], B[:, ax]

                for _, li, bu in line_scores[:max_lines]:
                    line_c = float(coords_arr[li])
                    bd_bu = np.sqrt(best_d2[bu])
                    k_near = int(np.argmin(bd_bu))
                    k_peak = int(np.argmax(self.pop[bu]))

                    cross_all = []
                    cross_anchors = []
                    cross_m = ((yA - line_c) * (yB - line_c) <= 0.0) & (np.abs(yB - yA) > 1e-4)
                    if np.any(cross_m):
                        ci_idx = np.flatnonzero(cross_m)
                        tc = (line_c - yA[ci_idx]) / (yB[ci_idx] - yA[ci_idx])
                        xc_all = (xA[ci_idx] + tc * (xB[ci_idx] - xA[ci_idx])).astype(float)
                        cross_all = xc_all.tolist()
                        x_pk = float(self.X[bu[k_peak], ax])
                        ord_c = np.argsort(np.abs(xc_all - x_pk))[:1]
                        cross_anchors = [float(xc_all[idx_c]) for idx_c in ord_c]

                    anchors = [float(self.X[bu[k_near], ax]), float(self.X[bu[k_peak], ax])] + cross_anchors
                    bu_ax = self.X[bu, ax]
                    bu_perp = self.X[bu, perp]
                    bu_pop = self.pop[bu]

                    seen_spans = set()
                    for anc in anchors:
                        for span in (2.2, 5.2, 9.5):
                            for lo_a, hi_a in ((anc - span, anc), (anc, anc + span), (anc - 0.5 * span, anc + 0.5 * span)):
                                sub_m = (bu_ax >= lo_a) & (bu_ax <= hi_a)
                                if int(sub_m.sum()) < 3:
                                    continue
                                r_idx = bu[sub_m]
                                r_ax = bu_ax[sub_m]
                                r_perp = bu_perp[sub_m]
                                hw = np.sqrt(np.maximum(0.0, R_COV2 - (r_perp - line_c) ** 2))
                                aL = float(np.min(r_ax + hw))
                                aR = float(np.max(r_ax - hw))
                                if aR < aL:
                                    am = 0.5 * (aL + aR)
                                    aL = aR = am
                                key = (li, round(aL, 1), round(aR, 1))
                                if key in seen_spans:
                                    continue
                                seen_spans.add(key)

                                hit_cx = None
                                for cx in cross_all:
                                    if aL <= cx <= aR:
                                        hit_cx = cx
                                        break
                                if hit_cx is not None:
                                    a_att = hit_cx
                                    attach_q = np.array(clamp_pt([a_att, line_c] if is_horiz else [line_c, a_att]), dtype=float)
                                    e_att, t_att, p_att, d_att = self._nearest_graph_point(attach_q, A, B, AB, L2)
                                else:
                                    bk = int(np.argmin(best_d2[r_idx]))
                                    a0 = float(np.clip(best_p[r_idx[bk], ax], aL, aR))
                                    cand_as = [a0]
                                    if abs(aL - a0) > 0.15:
                                        cand_as.append(aL)
                                    if abs(aR - a0) > 0.15:
                                        cand_as.append(aR)
                                    best_att = None
                                    for ac in cand_as:
                                        aq = np.array(clamp_pt([ac, line_c] if is_horiz else [line_c, ac]), dtype=float)
                                        ea, ta, pa, da = self._nearest_graph_point(aq, A, B, AB, L2)
                                        if best_att is None or da < best_att[5]:
                                            best_att = (ac, aq, ea, ta, pa, da)
                                    a_att, attach_q, e_att, t_att, p_att, d_att = best_att
                                pL = np.array(clamp_pt([aL, line_c] if is_horiz else [line_c, aL]), dtype=float)
                                pR = np.array(clamp_pt([aR, line_c] if is_horiz else [line_c, aR]), dtype=float)
                                segs = []
                                L_tot = 0.0
                                if d_att > 0.03:
                                    segs.append((p_att, attach_q))
                                    L_tot += d_att
                                if a_att - aL > 0.03:
                                    segs.append((attach_q, pL))
                                    L_tot += (a_att - aL)
                                if aR - a_att > 0.03:
                                    segs.append((attach_q, pR))
                                    L_tot += (aR - a_att)
                                if L_tot >= 0.05 and segs:
                                    approx_g = float(bu_pop[sub_m].sum())
                                    pre_corrs.append((approx_g / max(L_tot, 0.08), segs, (e_att, t_att, p_att, attach_q, pL, pR, L_tot)))

            collect_axis_corridors(True, self.ctx.y_rows, self.ctx.row_band_cells, 16)
            collect_axis_corridors(False, self.ctx.x_cols, self.ctx.col_band_cells, 8)

            if pre_corrs:
                pre_corrs.sort(key=lambda x: -x[0])
                top_pc = pre_corrs[:26]
                gains = batch_multi_seg_gains(Xu32, Pu32, [x[1] for x in top_pc])
                for g, (_, _, meta) in zip(gains, top_pc):
                    if g > 0:
                        cands.append((g / max(meta[6], 0.08), "corr", meta, meta[6]))

            # --- TYPE C: Disk-Boundary Stubs + Multi-Cell Cluster Hubs ---
            stub_len = np.maximum(u_d - R_COV, 0.03)
            u_pop = self.pop[uncov_idx]
            idx_short = np.argsort(-(u_pop / np.maximum(stub_len, stub_floor)))[:38]
            idx_heavy = np.argsort(-u_pop)[:20]
            seed_locs = np.unique(np.concatenate([idx_short, idx_heavy]))

            s_A, s_B, s_meta = [], [], []
            for loc in seed_locs:
                gi = int(uncov_idx[loc])
                c = Xu[loc]
                p = u_p[loc]
                d_c = float(u_d[loc])
                e_i = int(u_e[loc])
                t_i = float(u_t[loc])
                if d_c <= R_COV:
                    continue
                q1 = np.array(clamp_pt(p + ((d_c - R_COV) / d_c) * (c - p)), dtype=float)
                L1 = float(np.hypot(*(q1 - p)))
                if L1 >= 0.02:
                    s_A.append(p)
                    s_B.append(q1)
                    s_meta.append((e_i, t_i, p, q1, L1))

                nb = self.ctx.cell_nbrs[gi]
                nb_u = nb[uncov[nb]]
                if len(nb_u) >= 2:
                    w = self.pop[nb_u]
                    cen = (self.X[nb_u] * w[:, None]).sum(axis=0) / w.sum()
                    dcen = float(np.hypot(*(cen - p)))
                    if dcen > 0.15:
                        pull = 0.50 if dcen > 0.65 else 0.0
                        q2 = np.array(clamp_pt(p + ((dcen - pull) / dcen) * (cen - p)), dtype=float)
                        L2c = float(np.hypot(*(q2 - p)))
                        if L2c >= 0.02:
                            s_A.append(p)
                            s_B.append(q2)
                            s_meta.append((e_i, t_i, p, q2, L2c))

            if s_meta:
                gains = batch_seg_gains(Xu32, Pu32, np.array(s_A), np.array(s_B))
                for g, (e_i, t_i, p, q, Ls) in zip(gains, s_meta):
                    if g > 0:
                        cands.append((g / max(Ls, stub_floor), "stub", (e_i, t_i, p, q), Ls))

            if not cands:
                break
            cands.sort(key=lambda x: -x[0])

            best_non_bend_eff = max((e for e, k, _, _ in cands if k != "bend"), default=0.0)
            committed = False
            bend_fails = 0
            for eff, kind, pl, dL in cands:
                if kind == "bend":
                    if bend_fails >= 4:
                        continue
                    u, v, q = pl
                    if v not in self.adj[u]:
                        continue
                    ekey = (min(u, v), max(u, v))
                    is_bb = ekey in backbone_edges
                    w = self.split_edge(u, v, q)
                    if is_bb and self.eff_detour() > D_target:
                        self.del_edge(u, w)
                        self.del_edge(w, v)
                        self.add_edge(u, v)
                        self.pts.pop()
                        self.adj.pop()
                        blocked_bends.add(ekey)
                        bend_fails += 1
                        continue
                    new_min_d2 = self.compute_min_d2()
                    new_cov = float(self.pop[new_min_d2 <= R_COV2].sum())
                    net_eff = (new_cov - cov_pop) / max(dL, 0.04)
                    if new_cov <= cov_pop + 1.0 or net_eff < 0.72 * best_non_bend_eff:
                        self.del_edge(u, w)
                        self.del_edge(w, v)
                        self.add_edge(u, v)
                        self.pts.pop()
                        self.adj.pop()
                        if new_cov <= cov_pop + 1.0:
                            blocked_bends.add(ekey)
                        bend_fails += 1
                        continue
                    if is_bb:
                        backbone_edges.discard(ekey)
                        backbone_edges.add((min(u, w), max(u, w)))
                        backbone_edges.add((min(w, v), max(w, v)))
                    best_d2, best_e, best_t, best_p, A, B, AB, L2 = full_refresh_nearest()
                    cov_pop = float(self.pop[best_d2 <= R_COV2].sum())
                    committed = True
                    break
                elif kind == "corr":
                    e_att, t_att, p_att, attach_q, pL, pR, _ = pl
                    u, v, _ = edges[e_att]
                    if v not in self.adj[u]:
                        continue
                    if t_att <= 0.03:
                        src = u
                    elif t_att >= 0.97:
                        src = v
                    else:
                        src = incremental_split_edge(e_att, u, v, p_att)
                    if math.dist(self.pts[src], attach_q) > 0.03:
                        hub = self.add_node(attach_q)
                        self.add_edge(src, hub)
                        incremental_add_edge(src, hub)
                    else:
                        hub = src
                    for end_p in (pL, pR):
                        if math.dist(self.pts[hub], end_p) > 0.03:
                            en = self.add_node(end_p)
                            self.add_edge(hub, en)
                            incremental_add_edge(hub, en)
                    cov_pop = float(self.pop[best_d2 <= R_COV2].sum())
                    committed = True
                    break
                else:
                    e_i, t_i, p, q = pl
                    u, v, _ = edges[e_i]
                    if v not in self.adj[u]:
                        continue
                    if t_i <= 0.03:
                        src = u
                    elif t_i >= 0.97:
                        src = v
                    else:
                        src = incremental_split_edge(e_i, u, v, p)
                    dst = self.add_node(q)
                    self.add_edge(src, dst)
                    incremental_add_edge(src, dst)
                    cov_pop = float(self.pop[best_d2 <= R_COV2].sum())
                    committed = True
                    break

            if not committed:
                break

    def shrink_and_prune(self, D_target, P_target):
        """Crossing-split + Reverse-delete + Shrink-wrap + Re-attach + T-to-V Absorption + Steiner Y + Descent."""
        # Planarize corridor-backbone crossings first (0.00 km -> frees detour shortcuts -> reverse-delete!)
        self.split_all_crossings(max_splits=60)

        def build_cov_counts():
            edges = self.edges_list()
            pts_arr = np.asarray(self.pts, dtype=float)
            counts = np.zeros(self.M, dtype=np.int32)
            edge_cells = {}
            for u, v, _ in edges:
                d2 = seg_dists_sq(self.X, pts_arr[u], pts_arr[v])
                idx = np.flatnonzero(d2 <= R_COV2)
                edge_cells[(u, v)] = idx
                counts[idx] += 1
            return counts, edge_cells

        def is_leaf_edge(u, v):
            return (u >= self.K and len(self.adj[u]) == 1) or (v >= self.K and len(self.adj[v]) == 1)

        def reverse_delete_pass(max_passes=3):
            for _pass in range(max_passes):
                counts, edge_cells = build_cov_counts()
                cur_pop = float(self.pop[counts > 0].sum())
                deleted_any = False
                for u, v, d in sorted(self.edges_list(), key=lambda e: -e[2]):
                    if v not in self.adj[u]:
                        continue
                    idx = edge_cells.get((u, v), np.empty(0, dtype=int))
                    uniq = idx[counts[idx] == 1]
                    new_pop = cur_pop - float(self.pop[uniq].sum())
                    if new_pop / self.tot_pop < P_target:
                        continue
                    if is_leaf_edge(u, v):
                        self.del_edge(u, v)
                        counts[idx] -= 1
                        cur_pop = new_pop
                        deleted_any = True
                    else:
                        if (u < self.K and len(self.adj[u]) <= 2) or (v < self.K and len(self.adj[v]) <= 2):
                            continue
                        self.del_edge(u, v)
                        if self.is_connected_and_peaks_2ec() and self.eff_detour() <= D_target:
                            counts[idx] -= 1
                            cur_pop = new_pop
                            deleted_any = True
                        else:
                            self.add_edge(u, v)
                if not deleted_any:
                    break

        def shrink_leaves():
            counts, edge_cells = build_cov_counts()
            cur_pop = float(self.pop[counts > 0].sum())
            leaves = [v for v in range(self.K, len(self.pts)) if len(self.adj[v]) == 1]
            for v in leaves:
                if len(self.adj[v]) != 1:
                    continue
                u = next(iter(self.adj[v]))
                ekey = (min(u, v), max(u, v))
                idx = edge_cells.get(ekey, np.empty(0, dtype=int))
                uniq = idx[counts[idx] == 1]
                if len(uniq) == 0:
                    self.del_edge(u, v)
                    counts[idx] -= 1
                    continue
                surplus = cur_pop - P_target * self.tot_pop
                if surplus > 0:
                    u_ord = uniq[np.argsort(self.pop[uniq])]
                    keep, shed_pop = [], 0.0
                    for ci in u_ord:
                        if shed_pop + self.pop[ci] <= surplus:
                            shed_pop += float(self.pop[ci])
                        else:
                            keep.append(ci)
                    if not keep:
                        self.del_edge(u, v)
                        counts[idx] -= 1
                        cur_pop -= float(self.pop[uniq].sum())
                        continue
                    req = np.array(keep, dtype=int)
                else:
                    req = uniq

                pu = np.array(self.pts[u], dtype=float)
                pv = np.array(self.pts[v], dtype=float)
                Xreq = self.X[req]
                vec = pv - pu
                r_cur = float(np.hypot(vec[0], vec[1]))
                if r_cur < 0.03:
                    continue
                ang_cur = math.atan2(vec[1], vec[0])

                def ok_pt(q):
                    return bool(np.all(seg_dists_sq(Xreq, pu, q) <= R_COV2))

                lo, hi = 0.0, 1.0
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    if ok_pt(pu + mid * vec):
                        hi = mid
                    else:
                        lo = mid
                r_cur *= hi
                q_best = pu + hi * vec

                for da_deg in (24.0, 12.0, 6.0, 3.0, 1.2):
                    for sgn in (-1.0, 1.0):
                        ang_t = ang_cur + math.radians(sgn * da_deg)
                        dir_t = np.array([math.cos(ang_t), math.sin(ang_t)])
                        if ok_pt(pu + r_cur * dir_t):
                            lo_r, hi_r = 0.0, r_cur
                            for _ in range(12):
                                mr = 0.5 * (lo_r + hi_r)
                                if ok_pt(pu + mr * dir_t):
                                    hi_r = mr
                                else:
                                    lo_r = mr
                            if hi_r < r_cur - 1e-4:
                                r_cur = hi_r
                                ang_cur = ang_t
                                q_best = pu + r_cur * dir_t

                new_pts_v = clamp_pt(q_best)
                if math.dist(pu, new_pts_v) < math.dist(pu, self.pts[v]) - 1e-4:
                    counts[idx] -= 1
                    self.pts[v] = new_pts_v
                    self.add_edge(u, v)
                    new_idx = np.flatnonzero(seg_dists_sq(self.X, pu, np.array(new_pts_v)) <= R_COV2)
                    edge_cells[ekey] = new_idx
                    counts[new_idx] += 1
                    cur_pop = float(self.pop[counts > 0].sum())

        # Step 1: Reverse-delete + Leaf shrink-wrap
        reverse_delete_pass(3)
        shrink_leaves()

        def t_to_v_pass(max_passes=2):
            for _pass in range(max_passes):
                counts, edge_cells = build_cov_counts()
                cur_pop = float(self.pop[counts > 0].sum())
                core = self.core_nodes()
                absorbed = False
                for p in range(self.K, len(self.pts)):
                    if len(self.adj[p]) != 3:
                        continue
                    nbrs = list(self.adj[p].keys())
                    leaf_n = [n for n in nbrs if n >= self.K and len(self.adj[n]) == 1]
                    if len(leaf_n) != 1:
                        continue
                    q = leaf_n[0]
                    u, v = [n for n in nbrs if n != q]
                    if q in self.adj[u] or q in self.adj[v]:
                        continue
                    pu = np.array(self.pts[u], dtype=float)
                    pv = np.array(self.pts[v], dtype=float)
                    pq = np.array(self.pts[q], dtype=float)
                    old_len = self.adj[p][u] + self.adj[p][v] + self.adj[p][q]
                    new_len = float(np.hypot(*(pu - pq)) + np.hypot(*(pv - pq)))
                    if old_len - new_len < 0.04:
                        continue
                    ks = [(min(p, x), max(p, x)) for x in (u, v, q)]
                    inc = np.unique(np.concatenate([edge_cells.get(k, np.empty(0, dtype=int)) for k in ks]))
                    for k in ks:
                        counts[edge_cells.get(k, np.empty(0, dtype=int))] -= 1
                    uniq = inc[counts[inc] == 0]
                    ok_cov = True
                    if len(uniq) > 0:
                        Xu = self.X[uniq]
                        d2m = np.minimum(seg_dists_sq(Xu, pu, pq), seg_dists_sq(Xu, pq, pv))
                        lost = float(self.pop[uniq[d2m > R_COV2]].sum())
                        ok_cov = (cur_pop - lost) / self.tot_pop >= P_target
                    if not ok_cov:
                        for k in ks:
                            counts[edge_cells.get(k, np.empty(0, dtype=int))] += 1
                        continue
                    self.del_edge(p, u)
                    self.del_edge(p, v)
                    self.del_edge(p, q)
                    self.add_edge(u, q)
                    self.add_edge(q, v)
                    in_core = p in core
                    if (not in_core) or (self.is_connected_and_peaks_2ec() and self.eff_detour() <= D_target):
                        for a1, b1 in ((u, q), (q, v)):
                            k1 = (min(a1, b1), max(a1, b1))
                            ni = np.flatnonzero(seg_dists_sq(self.X, np.array(self.pts[a1]), np.array(self.pts[b1])) <= R_COV2)
                            edge_cells[k1] = ni
                            counts[ni] += 1
                        cur_pop = float(self.pop[counts > 0].sum())
                        absorbed = True
                    else:
                        self.del_edge(u, q)
                        self.del_edge(q, v)
                        self.add_edge(p, u)
                        self.add_edge(p, v)
                        self.add_edge(p, q)
                        for k in ks:
                            counts[edge_cells.get(k, np.empty(0, dtype=int))] += 1
                if not absorbed:
                    break

        def fermat_y_pass():
            counts, edge_cells = build_cov_counts()
            cur_pop = float(self.pop[counts > 0].sum())
            core = self.core_nodes()
            n_cur = len(self.pts)
            for w in range(n_cur):
                nbrs = [u for u in self.adj[w] if u >= self.K and (u not in core)]
                if len(nbrs) < 2:
                    continue
                pw = np.array(self.pts[w], dtype=float)
                for i in range(len(nbrs)):
                    for j in range(i + 1, len(nbrs)):
                        a, b = nbrs[i], nbrs[j]
                        if a not in self.adj[w] or b not in self.adj[w]:
                            continue
                        pa, pb = np.array(self.pts[a], dtype=float), np.array(self.pts[b], dtype=float)
                        s = fermat_point(pw, pa, pb)
                        if s is None:
                            continue
                        old_l = self.adj[w][a] + self.adj[w][b]
                        new_l = float(np.hypot(*(pw - s)) + np.hypot(*(pa - s)) + np.hypot(*(pb - s)))
                        if old_l - new_l < 0.04:
                            continue
                        ka, kb = (min(w, a), max(w, a)), (min(w, b), max(w, b))
                        ia, ib = edge_cells.get(ka, np.empty(0, dtype=int)), edge_cells.get(kb, np.empty(0, dtype=int))
                        counts[ia] -= 1
                        counts[ib] -= 1
                        both = np.unique(np.concatenate([ia, ib]))
                        uniq = both[counts[both] == 0]
                        ok = True
                        if len(uniq) > 0:
                            Xu = self.X[uniq]
                            d2_m = np.minimum(seg_dists_sq(Xu, pw, s), np.minimum(seg_dists_sq(Xu, s, pa), seg_dists_sq(Xu, s, pb)))
                            lost = float(self.pop[uniq[d2_m > R_COV2]].sum())
                            ok = (cur_pop - lost) / self.tot_pop >= P_target
                        if ok:
                            self.del_edge(w, a)
                            self.del_edge(w, b)
                            sid = self.add_node(s)
                            self.add_edge(w, sid)
                            self.add_edge(sid, a)
                            self.add_edge(sid, b)
                            for e1, e2 in ((w, sid), (sid, a), (sid, b)):
                                kk = (min(e1, e2), max(e1, e2))
                                ni = np.flatnonzero(seg_dists_sq(self.X, np.array(self.pts[e1]), np.array(self.pts[e2])) <= R_COV2)
                                edge_cells[kk] = ni
                                counts[ni] += 1
                            cur_pop = float(self.pop[counts > 0].sum())
                        else:
                            counts[ia] += 1
                            counts[ib] += 1

        # Step 2: Spur Re-Attachment (surplus-aware!)
        counts, edge_cells = build_cov_counts()
        cur_pop = float(self.pop[counts > 0].sum())
        leaves = sorted(
            [v for v in range(self.K, len(self.pts)) if len(self.adj[v]) == 1],
            key=lambda v: -next(iter(self.adj[v].values())),
        )
        for v in leaves:
            if len(self.adj[v]) != 1:
                continue
            u = next(iter(self.adj[v]))
            L_old = self.adj[u][v]
            if L_old < 0.35:
                continue
            ekey = (min(u, v), max(u, v))
            idx = edge_cells.get(ekey, np.empty(0, dtype=int))
            uniq = idx[counts[idx] == 1]
            if len(uniq) == 0:
                continue
            Xreq = self.X[uniq]
            Preq = self.pop[uniq]
            surplus = cur_pop - P_target * self.tot_pop
            pv = np.array(self.pts[v], dtype=float)
            edges_now = self.edges_list()
            pts_arr = np.asarray(self.pts, dtype=float)
            best_new = None
            best_L = L_old - 0.05
            for x, y, Lxy in edges_now:
                if (x == u and y == v) or (x == v and y == u) or x == v or y == v:
                    continue
                px_, py_ = pts_arr[x], pts_arr[y]
                xy = py_ - px_
                t = float(np.clip(np.dot(pv - px_, xy) / max(Lxy * Lxy, 1e-12), 0.0, 1.0))
                p_att = px_ + t * xy
                L_new = float(np.hypot(*(pv - p_att)))
                if L_new < best_L:
                    lost = float(Preq[seg_dists_sq(Xreq, p_att, pv) > R_COV2].sum())
                    if lost <= surplus + 1e-6:
                        best_L = L_new
                        best_new = (x, y, t, p_att)
            if best_new is not None:
                x, y, t, p_att = best_new
                counts[idx] -= 1
                self.del_edge(u, v)
                if t <= 0.03:
                    src = x
                elif t >= 0.97:
                    src = y
                else:
                    old_xy_idx = edge_cells.pop((min(x, y), max(x, y)), np.empty(0, dtype=int))
                    counts[old_xy_idx] -= 1
                    src = self.split_edge(x, y, p_att)
                    for a1, b1 in ((x, src), (src, y)):
                        k1 = (min(a1, b1), max(a1, b1))
                        ni = np.flatnonzero(seg_dists_sq(self.X, np.array(self.pts[a1]), np.array(self.pts[b1])) <= R_COV2)
                        edge_cells[k1] = ni
                        counts[ni] += 1
                self.add_edge(src, v)
                nk = (min(src, v), max(src, v))
                nidx = np.flatnonzero(seg_dists_sq(self.X, np.array(self.pts[src]), pv) <= R_COV2)
                edge_cells[nk] = nidx
                counts[nidx] += 1
                cur_pop = float(self.pop[counts > 0].sum())

        # Step 3 & 4: T-to-V Spur Absorption + Generalized Non-Core Fermat Y-Junction Merging
        t_to_v_pass(2)
        fermat_y_pass()

        # Step 5: Interior non-peak node relaxation (Weiszfeld + 8-dir descent + deg-2 straightening)
        dirs8 = np.array([[math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0)] for k in range(8)], dtype=float)
        for _pass in range(3):
            counts, edge_cells = build_cov_counts()
            cur_pop = float(self.pop[counts > 0].sum())
            core = self.core_nodes()
            for w in range(self.K, len(self.pts)):
                nbrs = list(self.adj[w].keys())
                if len(nbrs) < 2:
                    continue
                in_core = w in core
                inc_keys = [(min(w, u), max(w, u)) for u in nbrs]
                inc_cells = np.unique(np.concatenate([edge_cells[k] for k in inc_keys])) if inc_keys else np.empty(0, dtype=int)
                for k in inc_keys:
                    counts[edge_cells[k]] -= 1
                uniq = inc_cells[counts[inc_cells] == 0]
                Xuniq = self.X[uniq] if len(uniq) > 0 else None

                if len(nbrs) == 2:
                    a, b = nbrs[0], nbrs[1]
                    if b not in self.adj[a]:
                        pa, pb = np.array(self.pts[a], dtype=float), np.array(self.pts[b], dtype=float)
                        ok_cov = True
                        if Xuniq is not None and len(uniq) > 0:
                            lost = float(self.pop[uniq[seg_dists_sq(Xuniq, pa, pb) > R_COV2]].sum())
                            ok_cov = (cur_pop - lost) / self.tot_pop >= P_target
                        if ok_cov:
                            self.del_edge(w, a)
                            self.del_edge(w, b)
                            self.add_edge(a, b)
                            if (not in_core) or (self.is_connected_and_peaks_2ec() and self.eff_detour() <= D_target):
                                nk = (min(a, b), max(a, b))
                                nidx = np.flatnonzero(seg_dists_sq(self.X, pa, pb) <= R_COV2)
                                edge_cells[nk] = nidx
                                counts[nidx] += 1
                                cur_pop = float(self.pop[counts > 0].sum())
                                continue
                            else:
                                self.del_edge(a, b)
                                self.add_edge(w, a)
                                self.add_edge(w, b)

                old_pt = np.array(self.pts[w], dtype=float)
                nb_pts = np.array([self.pts[u] for u in nbrs], dtype=float)
                if len(nbrs) == 2:
                    target = 0.5 * (nb_pts[0] + nb_pts[1])
                else:
                    target = old_pt.copy()
                    for _ in range(8):
                        d = np.hypot(nb_pts[:, 0] - target[0], nb_pts[:, 1] - target[1])
                        if np.any(d < 1e-6):
                            break
                        wt = 1.0 / d
                        target = (nb_pts * wt[:, None]).sum(axis=0) / wt.sum()
                cur_pt = old_pt.copy()
                cur_l = float(np.hypot(nb_pts[:, 0] - cur_pt[0], nb_pts[:, 1] - cur_pt[1]).sum())

                def try_move(cand):
                    nonlocal cur_pt, cur_l
                    cand = np.array(clamp_pt(cand), dtype=float)
                    cand_l = float(np.hypot(nb_pts[:, 0] - cand[0], nb_pts[:, 1] - cand[1]).sum())
                    if cand_l >= cur_l - 0.002:
                        return False
                    if Xuniq is not None and len(uniq) > 0:
                        min_u = np.full(len(uniq), np.inf)
                        for pnb in nb_pts:
                            np.minimum(min_u, seg_dists_sq(Xuniq, cand, pnb), out=min_u)
                        lost_pop = float(self.pop[uniq[min_u > R_COV2]].sum())
                        if (cur_pop - lost_pop) / self.tot_pop < P_target:
                            return False
                    self.pts[w] = cand.tolist()
                    for u in nbrs:
                        self.add_edge(w, u)
                    if (not in_core) or self.eff_detour() <= D_target:
                        cur_pt = cand
                        cur_l = cand_l
                        return True
                    self.pts[w] = cur_pt.tolist()
                    for u in nbrs:
                        self.add_edge(w, u)
                    return False

                for alpha in (1.0, 0.70, 0.45, 0.25, 0.12):
                    if try_move((1.0 - alpha) * cur_pt + alpha * target):
                        break
                if not in_core:
                    for step_sz in (0.20, 0.08):
                        for dvec in dirs8:
                            try_move(cur_pt + step_sz * dvec)

                for k, u in zip(inc_keys, nbrs):
                    nidx = np.flatnonzero(seg_dists_sq(self.X, cur_pt, np.array(self.pts[u])) <= R_COV2)
                    edge_cells[k] = nidx
                    counts[nidx] += 1
                cur_pop = float(self.pop[counts > 0].sum())

        # Step 6: Second T-to-V + Fermat Y + leaf shrink + reverse-delete after relaxation
        t_to_v_pass(2)
        fermat_y_pass()
        shrink_leaves()
        reverse_delete_pass(3)

    def to_output(self):
        vis = set()
        stack = [0]
        vis.add(0)
        while stack:
            u = stack.pop()
            for v in self.adj[u]:
                if v not in vis:
                    vis.add(v)
                    stack.append(v)
        order = list(range(self.K)) + sorted(u for u in vis if u >= self.K)
        remap = {old: new for new, old in enumerate(order)}
        nodes = [[round(self.pts[old][0], 5), round(self.pts[old][1], 5)] for old in order]
        links = sorted([min(remap[u], remap[v]), max(remap[u], remap[v])]
                       for u, v, _ in self.edges_list() if u in vis and v in vis)
        return {"nodes": nodes, "links": links, "peaks": list(range(self.K))}


def solve(city):
    ctx = CityContext(city["peaks"], city["people"])
    D_target, P_target = ctx.choose_adaptive_targets()

    # Stage 1: Build 5 diverse exact-MILP / MST backbones across detour-slack regimes (~3s total!)
    backbones = []
    specs = [
        ("ecss_pure", 0.0, 0.010),
        ("ecss_pure", 0.0, 0.042),
        ("ecss_pop", 0.0, 0.025),
        ("ecss_chords", 0.0, 0.020),
        ("mst", 0.0, 0.020),
    ]
    for mode, pb, slack in specs:
        net = RailwayNet(ctx)
        net.build_backbone(D_target - slack, mode=mode, pop_bias=pb)
        net.bend_backbone_into_density(D_target, P_target, max_bends=85, max_reach=4.2)
        L_bb = net.total_length()
        cov_bb, _ = net.exact_coverage()
        backbones.append((L_bb - 170.0 * cov_bb, L_bb, mode, net))
    backbones.sort(key=lambda x: x[0])

    # Stage 2: Grow coverage + full shrink-wrap (incl. crossing-splits & T-to-V absorption) on top 3!
    best_net = None
    best_len = 1e18
    for _, _, _, bb in backbones[:3]:
        net = bb.clone()
        net.grow_coverage(D_target, P_target, stub_floor=0.14)
        net.shrink_and_prune(D_target, P_target)
        L = net.total_length()
        if L < best_len:
            best_len = L
            best_net = net

    out = best_net.to_output()
    for i, p in enumerate(city["peaks"]):
        out["nodes"][i] = [float(p[0]), float(p[1])]
    return out


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    out = solve(city)
    json.dump(out, open(sys.argv[2], "w"))
