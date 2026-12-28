"""Post-allocation FFMA scheduling. All times are relative issue slots."""

from heapq import heappop, heappush

import numpy as np

LATENCY = 4


def dependencies(ops):
    # An edge follows the most recent definition or all intervening readers.
    graph = np.zeros((len(ops), len(ops)), dtype=int)
    writes, readers = {}, {}
    for i, (dst, *src) in enumerate(ops):
        for reg in set(src):
            if reg in writes:
                graph[writes[reg], i] = LATENCY
        if dst in writes and not graph[writes[dst], i]:
            graph[writes[dst], i] = 1
        for j in readers.pop(dst, ()):
            graph[j, i] = max(graph[j, i], 1)
        for reg in set(src) - {dst}:
            readers.setdefault(reg, []).append(i)
        writes[dst] = i
    return graph


def reusable(ops):
    regs = np.asarray(ops)
    return [
        (r[:, None] == r[None, :]) & (r[None, :] != regs[None, :, 0])
        for r in regs[:, 1:].T
    ]


def list_schedule(graph, bonus=False, reuse=None):
    n = len(graph)
    edges = [[] for _ in range(n)]
    unmet = [0] * n
    for i, j in zip(*graph.nonzero()):
        edges[i].append((int(j), int(graph[i, j])))
        unmet[j] += 1
    height = [1] * n
    for i in reversed(range(n)):
        height[i] = max([1] + [height[j] + lag for j, lag in edges[i]])
    priorities = [
        4 * h + 2 * sum(lag == LATENCY for _, lag in edges[i]) * bonus
        for i, h in enumerate(height)
    ]
    release = [0] * n
    ready, future, order = [], [], []
    for i, k in enumerate(unmet):
        if k == 0:
            heappush(future, (0, i))
    cycle = 0
    while len(order) < n:
        if not ready:
            cycle = max(cycle, future[0][0])
        while future and future[0][0] <= cycle:
            _, i = heappop(future)
            if bonus or reuse is not None:
                ready.append((-priorities[i], i))
            else:
                heappush(ready, (-priorities[i], i))
        if bonus or reuse is not None:

            def rank(entry):
                priority, idx = entry
                age = min(8, cycle - release[idx]) if bonus else 0
                hits = 0
                if reuse is not None and order and order[-1][0] == cycle - 1:
                    hits = sum(int(table[idx, order[-1][1]]) for table in reuse)
                return priority - age - 12 * hits, idx

            entry = min(ready, key=rank)
            ready.remove(entry)
            i = entry[1]
        else:
            _, i = heappop(ready)
        order.append((cycle, i))
        for j, lag in edges[i]:
            unmet[j] -= 1
            release[j] = max(release[j], cycle + lag)
            if not unmet[j]:
                heappush(future, (release[j], j))
        cycle += 1
    return order


# Analytic projections in the residual basis. Token zero is the idle slot.
ONE, REAL, ID, HEIGHT, FAN, PENDING, COOL, AGE, TMP, READY, WIN, HITS, PRIOR = np.eye(
    13
)


def attend(scores, values=None):
    """Constant-query attention on the last axis with integer logits.

    A unique integer maximum saturates in float64. Without explicit values
    the value vectors are the positions' one-hot basis.
    """
    weights = np.exp(1024.0 * (scores - scores.max(axis=-1, keepdims=True)))
    if values is None:
        return weights / weights.sum(axis=-1, keepdims=True)
    return (weights * values).sum(axis=-1) / weights.sum(axis=-1)


def head(h, key, value, mask=None):
    q = h @ ONE
    k = h @ key
    v = h @ value
    if mask is None:
        scores = q[:1, None] * k
        values = v
    else:
        scores = q[:, None] * k[mask]
        values = v[mask]
    return attend(scores, values)


def neighbors(edges):
    # Pad with the idle token. Its key and value are zero in the graph heads.
    idx = np.zeros((len(edges) + 1, max(1, int(edges.sum(1).max()))), dtype=int)
    for i, row in enumerate(edges, 1):
        js = np.flatnonzero(row)
        idx[i, : len(js)] = js + 1
    return idx


def mlp(*terms):
    up, bias, down = zip(*terms)
    return np.stack(up, axis=1), np.array(bias), np.stack(down)


def apply(h, weights):
    up, bias, down = weights
    h += np.maximum(h @ up + bias, 0) @ down


LOCAL = mlp((TMP, -2, HITS), (TMP, 0, -TMP))
RELAX = mlp((TMP - HEIGHT, 0, HEIGHT), (TMP, 0, -TMP))
CHECK = mlp((PENDING - TMP, 0, READY), (TMP, 0, -TMP))
DELTA = ID - WIN + 1024 * (REAL - ONE)
UPDATE = -PENDING + (LATENCY - 1) * COOL
COMMIT = mlp(
    (DELTA, 1, UPDATE),
    (DELTA, 0, -2 * UPDATE),
    (DELTA, -1, UPDATE),
    (COOL, 0, -COOL),
    (COOL, -1, COOL),
    (READY, 0, AGE - READY),
    (AGE + READY, -8, -AGE),
    (WIN, 0, -WIN),
    (HITS, 0, -HITS),
)


def transformer(graph, bonus=True, reuse=None, priority=None):
    """Use exact masked attention, residual projections and ReLU blocks in float64."""
    n = len(graph)
    if not 0 < n <= 256:
        raise ValueError("Supported block length is 1 to 256")
    h = np.zeros((n + 1, len(ONE)))
    h[0] = ONE
    h[1:] = ONE + REAL + HEIGHT + PENDING + np.arange(1, n + 1)[:, None] * ID
    if priority is not None:
        priority = np.asarray(priority)
        if (
            priority.shape != (n,)
            or not np.issubdtype(priority.dtype, np.integer)
            or priority.min() < 0
            or priority.max() > 1024
        ):
            raise ValueError("Expected integer priorities in [0,1024]")
        h[1:] += priority[:, None] * PRIOR
    h[1:] += (graph == LATENCY).sum(1)[:, None] * FAN
    masks = [
        (lag, neighbors(graph == lag), neighbors(graph.T == lag))
        for lag in (1, LATENCY)
    ]
    for _ in range(n):
        prev = h @ HEIGHT
        for lag, children, _ in masks:
            key = HEIGHT + lag * REAL
            h += head(h, key, key, children)[:, None] * TMP
            apply(h, RELAX)
        if np.array_equal(prev, h @ HEIGHT):
            break
    peers = [] if reuse is None else [neighbors(table) for table in reuse]
    score = (
        512
        * (
            4 * HEIGHT
            + bonus * (2 * FAN + AGE)
            + 12 * HITS
            + PRIOR
            + 8192 * (READY - REAL)
        )
        - ID
    )
    order = []
    for cycle in range(LATENCY * n):
        for lag, _, parents in masks:
            key = LATENCY * PENDING + (lag == LATENCY) * COOL
            h += head(h, key, key, parents)[:, None] * TMP
        apply(h, CHECK)
        for peer in peers:
            h += head(h, COOL, COOL, peer)[:, None] * TMP
            apply(h, LOCAL)
        h += head(h, score, ID)[0] * WIN
        selected = int(h[0] @ WIN)
        apply(h, COMMIT)
        if selected:
            order.append((cycle, selected - 1))
            if len(order) == n:
                return order
    raise RuntimeError("Issue limit exceeded")


def validate(ops, schedule):
    """Check every pair independently of the scheduler's reduced DAG."""
    times = [t for t, _ in schedule]
    if (
        sorted(i for _, i in schedule) != list(range(len(ops)))
        or times != sorted(set(times))
        or times[0] != 0
    ):
        raise ValueError("Invalid schedule")
    slot = {i: t for t, i in schedule}
    for i, (dst, *src) in enumerate(ops):
        for j in range(i + 1, len(ops)):
            other, *inputs = ops[j]
            lag = LATENCY if dst in inputs else 1 if other == dst or other in src else 0
            if lag and slot[j] - slot[i] < lag:
                raise ValueError(f"Overlap at {i} -> {j}")
