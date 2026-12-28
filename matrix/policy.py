"""Rank measured, feasible schedules with recurrent masked attention."""

from statistics import median

import numpy as np
from choices import choose, median_head

from schedule import attend


def select(samples):
    """Rows are policies, columns are positive paired time ratios."""
    return choose(median_head(samples))


def conventional(samples):
    return min(
        range(len(samples)),
        key=lambda i: median(round(float(x) * 10**6) for x in samples[i]),
    )


def handoffs(indices, priority, radius, model):
    """Maximal set of hints separated by more than radius instructions."""
    if not indices:
        return []
    if not model:
        blocked = set()
        result = []
        for _, i in sorted(zip(priority, indices), key=lambda x: (-x[0], x[1])):
            if i not in blocked:
                result.append(i)
                blocked.update(range(i - radius, i + radius + 1))
        return sorted(result)
    # Broadcast the highest remaining priority within a band of positions.
    # Parallel local winners suppress their neighbors before the next step.
    pos = np.array(indices)
    ids = np.arange(len(pos))
    hood = np.clip(ids[:, None] + np.arange(-radius, radius + 1), 0, len(pos) - 1)
    mask = np.abs(pos[hood] - pos[:, None]) <= radius
    key = np.array(priority, dtype=float) * len(pos) - ids
    pending = np.ones(len(pos))
    result = np.zeros(len(pos))
    while pending.any():
        scores = np.where(mask, key[hood] * pending[hood], -1)
        winner = attend(scores, hood)
        won = np.maximum(pending - np.abs(winner - ids), 0)
        result += won
        covered = attend(np.where(mask, won[hood], 0.0), won[hood] * mask)
        pending = np.maximum(0, pending - covered.ravel())
    return pos[result == 1].tolist()
