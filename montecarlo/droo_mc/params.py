"""
params.py - every number that describes the system, in one place.

The defaults are the values in the authors' code (DROO/optimization.py and the
data set), so the baseline of this study is the paper's setting:

    P = 3 W, mu = 0.7 (code; the paper's text says 0.51), phi = 100 cycles/bit,
    k = 1e-26, B = 2 MHz, v_u = 1.1, N0 = 1e-10 W,
    path loss  h_bar = A_d * (3e8 / (4 pi f_c d))^d_e,  A_d = 3 (data; paper 4.11),
    f_c = 915 MHz, d_e = 2.8, devices at 2.5 ... 5.2 m, Rayleigh fading,
    weights [1, 1.5, 1, 1.5, ...]

New knobs (all "off" by default, so the default reproduces DROO exactly):

    task_bits     bits in each device's task per frame (L). A device can never
                  compute more than L bits in a frame. inf = DROO's model
                  (always more data waiting).
    server_hz     CPU speed of each AP's edge server (cycles/s). The server can
                  process at most server_hz * T / phi bits per frame, shared
                  EQUALLY by the devices offloading to it (processor sharing).
                  inf = DROO's model (edge computing time is negligible).
    device_fmax   largest CPU speed of a device (cycles/s). inf = no limit.
    n_aps         number of access points (each with its own edge server and
                  its own frequency band). 1 = DROO's model.

Everything here is plain data; the experiments file (experiments.toml)
overrides any field by name.
"""

from dataclasses import dataclass, field, asdict, replace
import math


@dataclass
class SystemParams:
    # --- network size -------------------------------------------------------
    N: int = 10                    # number of wireless devices (WDs)
    n_aps: int = 1                 # number of access points (APs)

    # --- energy transfer and computing (paper Sec. 3) ------------------------
    P: float = 3.0                 # transmit power of each AP (W)
    mu: float = 0.7                # energy harvesting efficiency
    phi: float = 100.0             # CPU cycles needed per bit
    k: float = 1e-26               # energy efficiency of the device CPUs
    T: float = 1.0                 # frame length (s)

    # --- communication ------------------------------------------------------
    B: float = 2e6                 # bandwidth of each AP (Hz)
    vu: float = 1.1                # communication overhead factor
    N0: float = 1e-10              # receiver noise power (W)

    # --- channel model (paper Sec. 5) ---------------------------------------
    A_d: float = 3.0               # antenna gain. The paper's text says
                                   # 4.11, but the authors' data set matches
                                   # A_d = 3 (average gains are 3/4.11 = 0.73
                                   # of the 4.11 value, checked on data_10)
    f_c: float = 915e6             # carrier frequency (Hz)
    d_e: float = 2.8               # path loss exponent
    fading: str = "rayleigh"       # "rayleigh", "rician" or "none"
    rician_K: float = 3.0          # Rician K-factor (power of LOS / scattered)
    rho: float = 0.0               # time correlation of the fading between
                                   # frames (0 = new fading every frame, as in
                                   # the paper; close to 1 = slowly moving WDs)

    # --- placement ----------------------------------------------------------
    placement: str = "fixed"       # "fixed": WD i at distance d_min + i*(d_max
                                   #          - d_min)/(N-1) from the centre (as
                                   #          in the authors' data set)
                                   # "random": WDs uniformly at random in the
                                   #          ring d_min..d_max around the
                                   #          centre, a new layout per seed
                                   # "authors_data": the authors' channels
                                   #          from DROO/data/data_<N>.mat
                                   #          (sanity check, 1 AP only)
    d_min: float = 2.5             # m
    d_max: float = 5.2             # m
    ap_radius: float = 3.0         # m: AP 1 stands at the centre of the
                                   # devices (as in the paper); extra APs are
                                   # evenly spaced on a circle of this radius
    split_power: bool = False      # several APs: True = total power P shared
                                   # by the APs, False = each AP sends P
    gain_db: float = 0.0           # extra gain on every link (dB): a simple
                                   # "stronger / weaker channel" knob

    # --- priorities ---------------------------------------------------------
    weights: str = "alternate"     # "alternate": [1, w2, 1, w2, ...]
                                   # "equal": all 1
                                   # "random": uniform in [w_lo, w_hi] per seed
    w2: float = 1.5                # second weight of "alternate"
    w_lo: float = 0.5
    w_hi: float = 2.0

    # --- new constraints (inf = off) ------------------------------------------
    task_bits: float = math.inf    # L, bits per task per frame
    server_hz: float = math.inf    # edge server CPU speed (cycles/s)
    device_fmax: float = math.inf  # device CPU speed limit (cycles/s)

    # derived ------------------------------------------------------------------
    @property
    def epsilon(self):
        """B / (v_u ln 2): turns 'tau * ln(1 + SNR)' into bits/s."""
        return self.B / (self.vu * math.log(2))

    def with_(self, **changes):
        return replace(self, **changes)

    def as_dict(self):
        d = asdict(self)
        return {k: (str(v) if isinstance(v, float) and math.isinf(v) else v)
                for k, v in d.items()}


@dataclass
class DROOParams:
    """The learning part (paper Sec. 4-5 defaults)."""
    n_frames: int = 10000          # time frames per run
    eval_frames: int = 2000        # last frames used for the averages
    K: int = 0                     # candidates per frame (0 = N, as in paper)
    delta: int = 0                 # adaptive-K update interval (0 = fixed K)
    decoder: str = "OP"            # "OP" (order-preserving) or "KNN"
    memory: int = 1024
    batch: int = 128
    interval: int = 10             # training interval
    lr: float = 0.01
    hidden: tuple = field(default=(120, 80))
    hidden_scale: float = 1.0      # multiply both hidden layer sizes
    ap_flips: bool = True          # multi-AP: also try switching the AP of the
                                   # least certain devices (see agent.py)

    def with_(self, **changes):
        return replace(self, **changes)

    def as_dict(self):
        return asdict(self)
