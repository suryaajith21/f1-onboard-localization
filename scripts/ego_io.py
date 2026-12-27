import numpy as np


def load_ego(path):
    z = np.load(path, allow_pickle=False)
    off = z['offsets']; t = z['t']; v = z['speed']; w = z['yaw_rate']
    return {str(c): (t[off[i]:off[i + 1]], v[off[i]:off[i + 1]], w[off[i]:off[i + 1]]) for i, c in enumerate(z['clip_ids'])}


def heading(t, yaw_rate):
    t = np.asarray(t, float); w = np.deg2rad(np.asarray(yaw_rate, float))
    return np.r_[0.0, np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(t))]


def integrate(t, speed, yaw_rate):
    t = np.asarray(t, float); v = np.asarray(speed, float)
    h = heading(t, yaw_rate)
    dt = np.diff(t)
    vx, vy = v * np.cos(h), v * np.sin(h)
    x = np.r_[0.0, np.cumsum((vx[1:] + vx[:-1]) / 2 * dt)]
    y = np.r_[0.0, np.cumsum((vy[1:] + vy[:-1]) / 2 * dt)]
    return np.stack([x, y], 1)


def distance(t, speed):
    t = np.asarray(t, float); v = np.asarray(speed, float)
    return np.r_[0.0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(t))]


def resample(t, x, tq):
    x = np.asarray(x, float)
    if x.ndim == 1:
        return np.interp(tq, t, x)
    return np.stack([np.interp(tq, t, x[:, k]) for k in range(x.shape[1])], 1)


def extend_to(t, speed, yaw_rate, T):
    if T > t[-1] + 1e-6:
        return np.r_[t, T], np.r_[speed, speed[-1]], np.r_[yaw_rate, yaw_rate[-1]]
    return t, speed, yaw_rate
