import numpy as np, pandas as pd

PCT = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
XY = [f'{a}{i}' for i in range(1, 7) for a in 'xy']


def fit_similarity(P, Q, reflection=False):
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    mp = P.mean(-2, keepdims=True); mq = Q.mean(-2, keepdims=True)
    A = P - mp; B = Q - mq
    H = np.einsum('...ni,...nj->...ij', A, B)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum('...ij,...jk->...ik', U, Vt)))
    if reflection:
        d = np.ones_like(d)
    D = np.zeros(H.shape); D[..., 0, 0] = 1; D[..., 1, 1] = d
    R = np.einsum('...ij,...jk,...kl->...il', U, D, Vt)
    var = (A ** 2).sum((-1, -2))
    s = (S[..., 0] + d * S[..., 1]) / np.where(var > 0, var, 1)
    s = np.where(var > 0, s, 0.0)
    return s[..., None, None] * np.einsum('...ni,...ij->...nj', A, R) + mq


def path_error(P, Q, path_len, reflection=False):
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    bad = ~np.isfinite(P).all((-1, -2))
    P = np.where(bad[..., None, None], 0.0, P)
    F = fit_similarity(P, Q, reflection)
    rmse = np.sqrt(((F - Q) ** 2).sum(-1).mean(-1))
    e = rmse / np.maximum(path_len, 5.0)
    return np.where(bad, np.inf, e)


def clip_scores(pred, truth, track_len, reflection=False, len_mode='clip'):
    m = truth.merge(pred, on='clip_id', how='left', suffixes=('_t', '_p'))
    L = m.track_t.map(track_len).values
    ok = (m.track_p == m.track_t).values
    e_start = L * np.abs(m.fraction_start_p - m.fraction_start_t).values
    e_span = L * np.abs((m.fraction_end_p - m.fraction_start_p) - (m.fraction_end_t - m.fraction_start_t)).values
    P = m[XY].values.reshape(-1, 6, 2)
    Q = m[['t' + c for c in XY]].values.reshape(-1, 6, 2)
    pl = m.path_len.values if len_mode == 'clip' else m.path_len_six.values
    e_path = path_error(P, Q, pl, reflection)
    s_start = np.clip(1 - np.nan_to_num(e_start, nan=np.inf) / 100, 0, 1)
    s_span = np.clip(1 - np.nan_to_num(e_span, nan=np.inf) / 60, 0, 1)
    s_path = np.clip(1 - e_path / 0.20, 0, 1)
    S = ok * (0.10 + 0.25 * s_start + 0.15 * s_span + 0.50 * s_path)
    return pd.DataFrame(dict(clip_id=m.clip_id, track=m.track_t, ok=ok, e_start=e_start, e_span=e_span,
                             e_path=e_path, s_start=s_start, s_span=s_span, s_path=s_path, S=S))


def leaderboard(cs):
    return cs.groupby('track').S.mean().mean()
