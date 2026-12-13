"""
channels.py - makes the wireless channels (paper Sec. 5), with more options.

Every frame t gives a matrix h_t of shape (M, N): h_t[m, i] is the power gain
between AP m and device i. It is

    h_t[m, i] = h_bar[m, i] * |g_t[m, i]|^2

    h_bar = 10^(gain_db/10) * A_d * (3e8 / (4 pi f_c d))^d_e   (path loss,
            distance d in metres, at least 1 m)
    g_t   = small-scale fading with E|g|^2 = 1:
              rayleigh  g ~ CN(0, 1)                              (paper)
              rician    g = sqrt(K/(K+1)) e^(j theta) + sqrt(1/(K+1)) CN(0,1)
              none      g = 1
            Over time the random part follows g_t = rho g_(t-1) + sqrt(1-rho^2) n_t
            (rho = 0: new fading every frame, as in the paper; rho close to 1:
            slowly moving devices).

Randomness and seeds ("common random numbers"): a seed fixes the device
layout (for random placement), random weights, the line-of-sight phases and
the fading sequence, each from its own random stream. So two runs with the
same seed but, say, a different P or path-loss exponent see exactly the same
devices and the same fading: the difference between them comes from the
parameter, not from luck.

Note on the authors' data: their channels (data_10.mat) have exactly these
distances (2.5 to 5.2 m, evenly spaced, not random as the paper says) and
Rayleigh fading, and their average gains match A_d = 3, not the paper's
A_d = 4.11 (ratio 0.73 for every device). Our default therefore uses A_d = 3.
The placement "authors_data" replays their channels exactly.
"""

from pathlib import Path

import numpy as np
import scipy.io as sio

DATA_DIR = Path(__file__).resolve().parents[2] / "DROO" / "data"


def _streams(seed):
    """Independent random streams for layout, weights, LOS phases, fading."""
    ss = np.random.SeedSequence(seed)
    return [np.random.default_rng(s) for s in ss.spawn(4)]


def ap_positions(p):
    """AP 1 at the centre (as in the paper); APs 2..M evenly spaced on a
    circle of radius ap_radius around it. Adding an AP never moves the others."""
    pos = [np.zeros(2)]
    for m in range(1, p.n_aps):
        ang = 2 * np.pi * (m - 1) / (p.n_aps - 1) + np.pi / 4
        pos.append(p.ap_radius * np.array([np.cos(ang), np.sin(ang)]))
    return np.array(pos)


def device_positions(p, rng):
    N = p.N
    if p.placement in ("fixed", "authors_data"):
        d = np.linspace(p.d_min, p.d_max, N) if N > 1 else np.array([p.d_min])
        ang = 2 * np.pi * np.arange(N) / N
    elif p.placement == "random":
        # uniform over the ring area d_min <= d <= d_max
        d = np.sqrt(rng.uniform(p.d_min ** 2, p.d_max ** 2, N))
        ang = rng.uniform(0, 2 * np.pi, N)
    else:
        raise ValueError("unknown placement %r" % p.placement)
    return np.c_[d * np.cos(ang), d * np.sin(ang)]


def path_loss(p, dist):
    d = np.maximum(dist, 1.0)
    return (10 ** (p.gain_db / 10) * p.A_d
            * (3e8 / (4 * np.pi * p.f_c * d)) ** p.d_e)


def device_weights(p, seed):
    rng = _streams(seed)[1]
    if p.weights == "alternate":
        return np.array([p.w2 if i % 2 == 1 else 1.0 for i in range(p.N)])
    if p.weights == "equal":
        return np.ones(p.N)
    if p.weights == "random":
        return rng.uniform(p.w_lo, p.w_hi, p.N)
    raise ValueError("unknown weights %r" % p.weights)


class Channels:
    """All channels of one run: .h has shape (n_frames, M, N)."""

    def __init__(self, p, seed, n_frames):
        self.p = p
        rng_geo, _, rng_los, rng_fad = _streams(seed)
        M, N = p.n_aps, p.N

        if p.placement == "authors_data":
            if M != 1:
                raise ValueError("authors_data has one AP only")
            h = sio.loadmat(str(DATA_DIR / ("data_%d" % N)))["input_h"]
            idx = np.arange(n_frames) % len(h)
            self.h = h[idx][:, None, :].astype(float)
            self.h_bar = h.mean(axis=0)[None, :]
            self.aps = ap_positions(p)
            self.devices = device_positions(p, rng_geo)
            return

        self.aps = ap_positions(p)
        self.devices = device_positions(p, rng_geo)
        dist = np.linalg.norm(self.aps[:, None, :] - self.devices[None, :, :], axis=2)
        self.h_bar = path_loss(p, dist)                          # (M, N)

        # small-scale fading, shape (n_frames, M, N)
        shape = (n_frames, M, N)
        if p.fading == "none":
            g2 = np.ones(shape)
        else:
            w = (rng_fad.standard_normal(shape)
                 + 1j * rng_fad.standard_normal(shape)) / np.sqrt(2)
            if p.rho > 0:                                        # AR(1) in time
                c = np.sqrt(1 - p.rho ** 2)
                for t in range(1, n_frames):
                    w[t] = p.rho * w[t - 1] + c * w[t]
            if p.fading == "rayleigh":
                g = w
            elif p.fading == "rician":
                K = p.rician_K
                theta = rng_los.uniform(0, 2 * np.pi, (M, N))
                g = (np.sqrt(K / (K + 1)) * np.exp(1j * theta)[None]
                     + np.sqrt(1 / (K + 1)) * w)
            else:
                raise ValueError("unknown fading %r" % p.fading)
            g2 = np.abs(g) ** 2
        self.h = self.h_bar[None] * g2
