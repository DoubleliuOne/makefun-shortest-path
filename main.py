import sys, os
from heapq import heappush, heappop

def solve() -> None:
    raw = None
    try:
        names = os.listdir('/input')
        if names:
            with open('/input/' + names[0], 'rb') as f:
                raw = f.read()
    except OSError:
        raw = None
    if raw is None:
        raw = sys.stdin.buffer.read()
    data = list(map(int, raw.split()))
    if not data:
        return
    it = iter(data)
    n = next(it); m = next(it); q = next(it)
    # adjacency as parallel lists in CSR-like arrays built from edges
    eu = [0]*m; ev = [0]*m; ew = [0]*m
    out_deg = [0]*n; in_deg = [0]*n
    max_w = 0
    idx = 3
    for i in range(m):
        u = data[idx]; v = data[idx+1]; w = data[idx+2]; idx += 3
        eu[i] = u; ev[i] = v; ew[i] = w
        out_deg[u] += 1; in_deg[v] += 1
        if w > max_w: max_w = w
    queries = []
    for _ in range(q):
        queries.append((data[idx], data[idx+1])); idx += 2

    def build_csr(deg, srcs, dsts):
        start = [0]*(n+1)
        s = 0
        for i in range(n):
            start[i] = s; s += deg[i]
        start[n] = s
        to = [0]*m; wt = [0]*m
        pos = start[:-1][:]
        for i in range(m):
            u = srcs[i]; p = pos[u]; pos[u] = p+1
            to[p] = dsts[i]; wt[p] = ew[i]
        return start, to, wt

    f_start, f_to, f_wt = build_csr(out_deg, eu, ev)
    r_start, r_to, r_wt = build_csr(in_deg, ev, eu)
    INF = 1 << 62
    out_lines = []

    # group queries by source
    by_src = {}
    for qi, (s, t) in enumerate(queries):
        by_src.setdefault(s, []).append((t, qi))
    answers = [-1]*q

    def dijkstra_multi(s, targets):
        # targets: dict node -> list of query indices
        dist = [INF]*n
        dist[s] = 0
        heap = [(0, s)]
        remaining = set(targets)
        if s in remaining:
            for qi in targets[s]: answers[qi] = 0
            remaining.discard(s)
        while heap and remaining:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            if u in remaining:
                for qi in targets[u]: answers[qi] = d
                remaining.discard(u)
                if not remaining:
                    break
            du = d
            for p in range(f_start[u], f_start[u+1]):
                v = f_to[p]; nd = du + f_wt[p]
                if nd < dist[v]:
                    dist[v] = nd
                    heappush(heap, (nd, v))

    def bidirectional(s, t):
        if s == t:
            return 0
        dist_f = {s: 0}; dist_b = {t: 0}
        heap_f = [(0, s)]; heap_b = [(0, t)]
        best = INF
        while heap_f and heap_b:
            # expand smaller frontier top
            if heap_f[0][0] <= heap_b[0][0]:
                d, u = heappop(heap_f)
                if d != dist_f.get(u):
                    continue
                if d + heap_b[0][0] >= best:
                    break
                for p in range(f_start[u], f_start[u+1]):
                    v = f_to[p]; nd = d + f_wt[p]
                    if nd < dist_f.get(v, INF):
                        dist_f[v] = nd
                        heappush(heap_f, (nd, v))
                        db = dist_b.get(v)
                        if db is not None and nd + db < best:
                            best = nd + db
            else:
                d, u = heappop(heap_b)
                if d != dist_b.get(u):
                    continue
                if d + heap_f[0][0] >= best:
                    break
                for p in range(r_start[u], r_start[u+1]):
                    v = r_to[p]; nd = d + r_wt[p]
                    if nd < dist_b.get(v, INF):
                        dist_b[v] = nd
                        heappush(heap_b, (nd, v))
                        df = dist_f.get(v)
                        if df is not None and nd + df < best:
                            best = nd + df
        return -1 if best == INF else best

    # Heuristic: many queries sharing sources -> grouped Dijkstra;
    # otherwise bidirectional per query usually explores far less.
    if q > 20:
        for s, lst in by_src.items():
            targets = {}
            for t, qi in lst:
                targets.setdefault(t, []).append(qi)
            dijkstra_multi(s, targets)
    else:
        for qi, (s, t) in enumerate(queries):
            answers[qi] = bidirectional(s, t)

    out = "\n".join(map(str, answers)) + "\n"
    try:
        names = os.listdir('/input')
        os.makedirs('/output', exist_ok=True)
        base = names[0][:-3] if names and names[0].endswith('.in') else 'out'
        with open('/output/' + base + '.out', 'w') as f:
            f.write(out)
    except OSError:
        sys.stdout.write(out)

if __name__ == "__main__":
    solve()
