"""Stage 2 diff attack: attacker sees S_old, S_new and knows D'."""
import numpy as np


def marg_freqs(S, sizes):
    return [np.bincount(S[:, j], minlength=sizes[j]) / S.shape[0] for j in range(S.shape[1])]


def scores(R, freqs, C):
    """C: (m, d) candidates. score1 = mean_R sim - mean_Sold sim; score2 = max_R sim."""
    base = np.array([sum(freqs[j][c[j]] for j in range(C.shape[1])) for c in C])
    if R.shape[0] == 0:
        return None, None
    sim = np.zeros((R.shape[0], C.shape[0]), np.int32)
    for j in range(C.shape[1]):
        sim += R[:, j:j + 1] == C[None, :, j]
    return sim.mean(axis=0) - base, sim.max(axis=0).astype(float)


def pick_rate(sc):
    """sc[0] = target x, sc[1:] = decoys. Ties count 0.5."""
    if sc is None:
        return 0.5
    return float(np.mean((sc[0] > sc[1:]) + 0.5 * (sc[0] == sc[1:])))
