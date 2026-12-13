# DROO Monte Carlo study

A separate copy of DROO for running many experiments. The replication
(`../DROO`, `../experiments`, `../baselines`) is not touched. This folder
uses the authors' learning code unchanged in behaviour, plus a channel
generator and a more general solver, so the system model can change.

**One click:** double-click `run_all.bat` (Windows), or run

```
python montecarlo/run.py
```

It runs every experiment in `experiments.toml` over several seeds, then
draws all graphs into `figures/` and writes every number to
`results/summary.md`. Finished runs are saved and skipped, so you can stop
and restart. Other options:

| Command | What it does |
|---|---|
| `python montecarlo/run.py --quick` | tiny runs of every experiment (~2 min), output in `quicktest/` |
| `python montecarlo/run.py --only baseline n_aps` | only these experiments |
| `python montecarlo/run.py --plot-only` | redraw the graphs from saved runs |
| `python montecarlo/run.py --dry-run` | list the runs and which are done |
| `python montecarlo/run.py --workers 11` | runs in parallel (default: cores - 1) |
| `python montecarlo/tests/test_solver.py` | check the solver against the authors' and CVXPY |

Install once: `pip install -r montecarlo/requirements.txt` (adds numba,
which makes the new solver ~7x faster).

---

## How the study works

1. **Baseline** = the paper's setting (N = 10, one AP, K = 10, P = 3 W, ...)
   over 10 seeds.
2. **Experiments**: each one changes ONE thing (or one group of linked
   things) and runs every value with seeds 0-4.
3. **Monte Carlo averaging**: every point in a graph is the mean over the
   seeds, and the error bar is ±1 standard deviation over the seeds.
4. **Common random numbers**: a seed fixes the device layout, the random
   weights and the whole fading sequence, each from its own random stream.
   So within one experiment, seed 3 sees the same devices and the same
   fading for every value of the parameter. The difference between two
   points comes from the parameter, not from luck.

Each run is online learning, like the paper. Every frame has new channels,
DROO decides, solves (P2) for its K candidates, and learns. The averages
use the **last 2,000 of 10,000 frames** (20,000 for N = 30 and the larger
experiments), after DROO has converged. On 300 of those frames the study
also computes:

* **Optimum**: the best action, by trying all actions when there are at
  most 1,024 (N ≤ 10 with one AP). Otherwise it uses coordinate descent
  (CD), like the paper does for N = 20 and 30.
* **Edge**: every device offloads, each to its strongest AP.
* **Local**: every device computes locally.

The graphs show the **average computation rate** (Mbit/s) of the four
methods, DROO's rate divided by the optimum, and the share of devices that
offload (or DROO's CPU time per frame, for the experiments on DROO's own
size).

## The experiments (`experiments.toml`)

| Name | What changes | Values |
|---|---|---|
| `placement` | devices at fixed distances (paper) vs. random in the ring | fixed, random |
| `cell_size` | random placement, largest distance d_max | 3.5, 5.2, 7, 10 m |
| `channel_strength` | extra gain on every link | -10 ... +10 dB |
| `path_loss` | path loss exponent d_e | 2.0 ... 3.6 |
| `fading` | fading type | Rayleigh, Rician K = 3, 10, none |
| `mobility` | fading correlation between frames rho | 0 ... 0.999 |
| `n_devices` | number of devices N (adaptive K, 20,000 frames) | 5 ... 30 |
| `weights` | device weights | all 1, 1/1.5, 1/3, random |
| `ap_power` | AP transmit power P | 1 ... 5 W |
| `harvesting` | harvesting efficiency mu | 0.3, 0.51, 0.7, 0.9 |
| `bandwidth` | bandwidth B | 0.5 ... 4 MHz |
| `noise` | noise power N0 | 1e-11 ... 1e-9 W |
| `task_size` | bits per task L (new) | 25 kbit ... inf |
| `server_cpu` | edge server CPU speed f_s (new) | 0.05 GHz ... inf |
| `n_aps` | number of APs, each with power P (new) | 1 ... 4 |
| `n_aps_same_power` | number of APs, total power P shared (new) | 1 ... 4 |
| `dnn_size` | DROO hidden layers x0.5 ... x4, N = 30 | 0.5, 1, 2, 4 |
| `delta` | DROO adaptive-K interval, N = 30 | 8, 32, 128, fixed K |

To add an experiment, add an `[[experiment]]` block. Any field of
`SystemParams` or `DROOParams` (`droo_mc/params.py`) can be changed by name.

---

## The system model, and what is new

The default reproduces the paper exactly (Sec. 3). For an action x, where
each device is local (0) or offloads to AP m, the solver finds the
energy-transfer time a and upload times tau that maximise
`Q = sum_i w_i c_i`. Here c_i is the number of bits per second device i
gets computed:

* local: `c_i = (g_i a / k)^(1/3) / phi`, with `g_i = mu * sum_m P_m h_{m,i}`
  (with one AP this is the paper's Eq. 1)
* offload to AP m: `c_i = eps * tau_i * ln(1 + g_i h_{m,i} a / (N0 tau_i))`,
  with `eps = B / (v_u ln 2)` (the paper's Eq. 3)
* time on every AP: `a + sum_{i -> m} tau_i <= 1`

**New parts.** Each is off by default (inf, or 1 AP).

* **Bits per task L**: each device has one task of L bits per frame, so it
  cannot compute more than that: `c_i <= L / T`.
* **Edge server CPU f_s**: AP m's server processes at most `f_s T / phi`
  bits per frame. It splits its CPU **equally** among the devices
  offloading to it (processor sharing), so each one gets
  `c_i <= f_s / (phi * n_m)`. This keeps (P2) convex. It also means that
  sending one more device to a busy server lowers everyone else's share,
  and DROO has to learn that.
* **Several APs**: all APs send energy during aT, so every device harvests
  from all of them. Each AP has its own band, its own upload slots and its
  own server. Each device decides between local, AP 1, ..., AP M. AP 1
  stays at the centre and extra APs sit on a circle around it, so adding an
  AP never moves the others.
* A device CPU limit (`device_fmax`) is also available but not used in the
  experiments.

**Solver** (`droo_mc/solver.py`, compiled copy in `droo_mc/fastsolver.py`).
With one AP and no limits, it uses the authors' own algorithm (bisection
on the price of time, closed-form a and tau through the Lambert W
function), vectorised. Otherwise it uses a general method for the same
convex problem: for each a, every AP shares its time by water-filling, and
the best a comes from a bisection on dQ/da. `tests/test_solver.py` checks
it against the authors' `bisection()` (agreement ~1e-10) and against
CVXPY, a generic convex solver, for every new constraint (~1e-8).

**Channels** (`droo_mc/channels.py`): path loss
`A_d (3e8 / (4 pi f_c d))^d_e` with a 1 m minimum distance, then fading
`|g|^2`. The fading is Rayleigh (as in the paper), Rician or none, and
moves over time as `g_t = rho g_(t-1) + sqrt(1 - rho^2) n_t`.

**DROO** (`droo_mc/agent.py`): a copy of the authors' `MemoryDNN`, with
the same network, training, replay memory, quantization and adaptive K.
The input is the channel gains divided by the average path loss (the
authors multiply by 1e6, which only suits the default distances). With
several APs, the network outputs one score per (device, AP). A device's
offloading score is the sum of its AP scores, and order-preserving
quantization runs on those scores, each offloader going to its best-scored
AP. Every other candidate is an extra one: the same decision with each
offloader on its strongest AP, then the least certain devices moved to
each of their other APs. Without these extras, DROO got stuck at 50-65 %
of the optimum on some seeds with 4 APs.

### Things we found in the authors' setup

* **Antenna gain**: the authors' data uses A_d = 3, not the paper's 4.11.
  Every device's average gain is 3 / 4.11 = 0.73 times the 4.11 value.
  We use 3, so the baseline matches their data.
* **Placement**: in the data the devices sit at fixed, evenly spaced
  distances (2.5, 2.8, ..., 5.2 m). The paper says the distances are
  random. "fixed" is our baseline, and the `placement` experiment tests
  random positions.
* **mu = 0.7** in the code and data, but 0.51 in the paper's text. The
  `harvesting` experiment includes both.

## Results (full run: 400 runs, ~1 h 40 min on 4 cores)

All numbers are in `results/summary.md`. The two overview graphs are
`figures/overview_rate.png` (rate of every method in every experiment)
and `figures/overview_droo.png` (DROO / optimum everywhere).

* **Baseline** (paper setting, 10 seeds): DROO reaches **0.9992 ± 0.0006**
  of the optimum at **2.0 ms per frame**, with a rate of 3.20 Mbit/s.
* **DROO stays above 0.99 of the optimum** when we change device placement,
  cell size, channel strength (-10 to +10 dB), path loss, fading type,
  weights, AP power, mu, bandwidth and noise. These change the rate a lot
  (0.25 to 22.6 Mbit/s) but not how well DROO does.
* **Where DROO loses the most:**
  * a slow edge server: f_s = 0.05 GHz gives 0.931, 0.1 GHz gives 0.955.
    DROO has to learn that sending one more device to a busy server slows
    the others down.
  * mid-size tasks: L = 100 kbit gives 0.971 (200k: 0.983, 400k: 0.990).
    At 25k and 50k every device computes locally, which DROO finds exactly.
  * more devices: N = 20 gives 0.986 and N = 30 gives 0.980 (against CD).
  * almost static channels: rho = 0.999 gives 0.987, and no fading at all
    gives 0.993. Some seeds get stuck because the input barely changes.
  * a short adaptive-K interval at N = 30: Delta = 8 gives 0.944, while a
    fixed K = N gives 0.991 at 2.3x the CPU time. A bigger network helps
    only a little (0.977 to 0.984).
* **More APs** (each with 3 W): the rate goes 2.3, 8.3, 13.3, 15.1 Mbit/s
  for 1 to 4 APs, and DROO stays at 0.998 to 0.992. With the same 3 W
  shared between them: 2.3, 6.6, 9.2, 9.4 Mbit/s. Shorter links matter
  more than extra power.

**Reading the graphs.** Experiments with random placement (`cell_size`,
`n_aps`) have large error bars on the rate, because each seed places the
devices differently. The DROO / optimum ratio is the fair comparison
there. In `mobility`, the rate goes up at rho = 0.999 only because the
2,000 evaluation frames are strongly correlated, so they cover fewer
independent channels; it is not a real gain.

## Files

```
montecarlo/
├── run.py              one command: run everything, then plot
├── run_all.bat         the same, by double-click (Windows)
├── experiments.toml    every experiment and its values
├── droo_mc/
│   ├── params.py       all system and learning parameters (defaults = paper)
│   ├── channels.py     placement, path loss, fading, mobility
│   ├── solver.py       (P2) solvers: authors' algorithm + general version
│   ├── fastsolver.py   the general solver compiled with numba
│   ├── agent.py        DROO's network and quantization (authors' code, + APs)
│   ├── baselines.py    optimum / CD, all-edge, all-local
│   ├── simulate.py     one run and its measurements
│   └── plots.py        graphs and summary table
├── tests/test_solver.py
├── results/            one .json + .npz per run, and summary.md
└── figures/            all graphs
```
