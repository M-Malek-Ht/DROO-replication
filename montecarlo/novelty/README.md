# Novelty study: why DROO fails under shared edge capacity

Builds on the Monte Carlo framework in `../droo_mc` (same simulator, solver and DROO agent).

| File | What it does |
|---|---|
| `diagnose.py` | Runs DROO and candidate-generation variants online; on evaluation frames solves all 2^N actions and classifies each miss as a *search miss* (the optimum is a top-k set of the network's scores) or a *ranking miss* (it is not). N = 30 settings use coordinate descent as the reference. |
| `summarize.py` | Writes `summary.md` and `figures/diagnosis.png` from `results/`. |
| `timing.py` | Decision time per frame of DROO, DROO + swap search and coordinate descent, measured alone. Output in `timing.md`. |

Run everything (about 2.5 h on 4 cores):

    python montecarlo/novelty/diagnose.py --seeds 5 --workers 4 --settings fs_0.05GHz fs_0.1GHz fs_0.2GHz L_100kbit L_200kbit paper --variants droo topk topk+prior droo+swap
    python montecarlo/novelty/diagnose.py --seeds 5 --workers 4 --settings fs_0.05GHz fs_0.1GHz --variants droo+swap10
    python montecarlo/novelty/diagnose.py --seeds 3 --workers 4 --settings N30_fs_0.1GHz N30_fs_0.3GHz N30_paper --variants droo droo+swap
    python montecarlo/novelty/summarize.py
    python montecarlo/novelty/timing.py

Main results (N = 10, 5 seeds): 0% search misses in all 6 settings; DROO + swap search 0.9993 to 1.0000 of the optimum (DROO: 0.931 at a 0.05 GHz server). See `summary.md`.
