# Deln-Benchmarks

An open, reproducible benchmark for **GPU kernels of exotic / scientific math
operators** — 174 operators across 34 domains (special functions, information
theory, point processes, copulas, Bayesian & GP methods, PDE solvers,
computational geometry, materials, medical imaging, and more).

Each operator ships a **PyTorch reference oracle**. A candidate GPU kernel is
scored on **correctness against that oracle** and **speedup over torch eager**,
across a diverse, reward-hack-resistant battery of inputs. If you can run it, you
can verify every number.

```bash
pip install -r requirements.txt          # torch, numpy
python run_benchmark.py --list           # all 174 operators
python run_benchmark.py specfun.bessel_i0 my_kernel.py
```

A candidate file defines an `nn.Module` named `ModelNew` whose `forward` matches
the reference's signature (the KernelBench candidate format).

## What is measured

- **Correctness** — the candidate must reproduce the reference output within
  tolerance on **multiple independent random draws** *and* **multiple shape
  variants**. It is correct only if it passes **every** regime. This is the
  anti-reward-hacking core: a kernel that hardcodes one shape, caches one input,
  or returns a constant passes some regimes and fails others.
- **Speedup** — `torch-eager time / candidate time`, timed with warmup + adaptive
  (time-boxed) sampling and reported as the **worst-case speedup across regimes**.
  A kernel is only as fast as its slowest shape.
- **Suspicious flagging** — implausible speedups or near-floor timings are flagged
  for review rather than trusted (cf. the reward-hacks that produced fake numbers
  by exploiting eval harnesses).

## Precision tiers

Numerical fidelity is a **first-class, disclosed axis** — set in `evaluator.py`
via `SCIENTIFIC_MODE`:

| tier | TF32 | tolerance | what it measures |
|---|---|---|---|
| **ML-grade** (default) | on | 1e-3 | speedups at ML precision (KernelBench-style); admits fast-math / tensor-core kernels |
| **Scientific** | off | 1e-5 + conditioning-aware per-op bounds | true-FP32 fidelity; rejects TF32 / fast-math approximations |

Report which tier a number came from. An ML-grade speedup is a legitimate,
standard measurement — it is **not** a fidelity claim, and the scientific tier is
where the tight-tolerance / reproducibility numbers live. The per-op tolerance
overrides (for ill-conditioned linear algebra and cancellation-prone distances)
are documented in `evaluator.py`.

## Methodology details

- **Baseline:** PyTorch eager on the same GPU (unfused). Speedups are *vs eager*,
  not vs a fused/compiled baseline — stated plainly so the comparison is honest.
- **Timing:** warmup, then adaptive sampling to a wall-time budget (median +
  p10/p90/std), so fast kernels get many samples and slow kernels are not
  over-measured; noisy timings are flagged.
- **Battery:** `tests.py` builds `n_seeds` random-draw regimes + small/large shape
  variants per operator; a regime whose reference can't run on its inputs is
  skipped (never a false failure).
- **Isolation:** each candidate is evaluated in a fresh subprocess, so a
  GPU-faulting kernel can't corrupt the scoring of the next.
- **Hardware:** developed on NVIDIA A100. Report your GPU with your numbers.

## Auditing the oracles

```bash
python run_benchmark.py --audit
```
`audit_benchmarks.py` checks every reference oracle's contract: single-tensor,
finite, input-sensitive, deterministic.

## Adding an operator

Add a `tasks_<domain>.py` with a `TASKS` dict mapping `op -> (module_factory,
input_factory)`, where `module_factory()` returns the reference `nn.Module` and
`input_factory(device, seed, **shape_kwargs)` returns its inputs. Include a CPU
self-test under `if __name__ == "__main__"`.

## License

MIT. See `LICENSE`.
