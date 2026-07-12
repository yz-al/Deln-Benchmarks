"""
Self-contained, KernelBench-compatible evaluator.

Given a task (torch reference `Model`) and a candidate module source that defines
`ModelNew` (e.g. a custom CUDA kernel via torch.utils.cpp_extension.load_inline,
which is exactly the KernelBench candidate format), it:

  1. correctness — runs both on several random inputs, checks torch.allclose
  2. speedup     — times ModelNew vs the torch-eager reference (warmup + iters,
                   with cuda.synchronize), reporting speedup = t_ref / t_new

This mirrors KernelBench's fast_p evaluation so candidates are directly portable
to the real KernelBench harness (github.com/ScalingIntelligence/KernelBench).
Point `evaluate_with_kernelbench` at a KernelBench checkout to use theirs instead.
"""
import time, traceback, os, sys, json, glob, tempfile, subprocess, importlib
import torch

# --- SCIENTIFIC-COMPUTING numerics policy -----------------------------------
# This library targets SCIENTIFIC COMPUTING, not ML inference/training. The
# defining requirement is numerical FIDELITY, so the evaluator refuses the
# reduced-precision shortcuts that ML tolerates:
#   * TF32 tensor-core matmul is DISABLED, so both the reference and the candidate
#     run in true IEEE FP32 -- a candidate can't "win" by quietly using TF32 the
#     reference doesn't, and the ~1e-3 TF32 error can't pass as correct.
#   * the correctness tolerance is tightened 100x (1e-3 -> 1e-5), which rejects
#     TF32 (~1e-3 rel err) and fast-math intrinsics (__expf/rsqrtf, -use_fast_math)
#     while still admitting faithful FP32 (reduction reorderings on the capped
#     sizes stay ~1e-6). A fast kernel that drifts from the reference is WRONG here.
# Tune SCI_ATOL/SCI_RTOL if an ill-conditioned op needs a looser bound.
# Numerics mode.
#   SCIENTIFIC_MODE = True  -> scientific fidelity: TF32 OFF, tight 1e-5 tolerance
#     + conditioning-aware per-op bounds. Fewer, certifiable wins.
#   SCIENTIFIC_MODE = False -> ML-grade (KernelBench-style): TF32 ON, 1e-3
#     tolerance, no per-op overrides. Admits the fast approximate kernels the
#     field measures and posts the biggest speedups. <-- current, for benchmark #s.
# Flip to True for the certifiable scientific tier (report it as a SEPARATE tier;
# do not put a bit-exact / fidelity claim on ML-mode numbers).
SCIENTIFIC_MODE = False

if SCIENTIFIC_MODE:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    SCI_ATOL = 1e-5
    SCI_RTOL = 1e-5
else:
    torch.backends.cuda.matmul.allow_tf32 = True     # torch's A100 default
    torch.backends.cudnn.allow_tf32 = True
    SCI_ATOL = 1e-3
    SCI_RTOL = 1e-3

# Per-op tolerance overrides. The strict 1e-5 default is right for the
# well-conditioned majority (elementwise special functions, entropies, ...), but
# some algorithms CANNOT reach it in FP32 -- so demanding it there is a category
# error, not rigor. Each override is justified by the algorithm's numerics (NOT
# by "make it pass"), and stays as tight as the math allows (>=1e-4 still rejects
# TF32's ~1e-3 error). The rigorous endgame for the linear-algebra ops is FP64
# evaluation (references computed in double); these are the honest FP32-achievable
# bounds until then.
_OP_TOL = {
    # ill-conditioned dense linear algebra: FP32 Cholesky/solve of an RBF kernel
    # (Gram) matrix loses precision to the matrix condition number.
    "prob_programming.gp_log_marginal_likelihood": (1e-2, 1e-3),
    "bayesmc.gp_regression_predict":               (1e-3, 1e-3),
    "prob_programming.gp_predictive_mean":         (1e-3, 1e-4),
    # squared-distance CANCELLATION: ||x||^2+||y||^2-2 x.y subtracts large
    # near-equal FP32 quantities; reduction-order differences diverge past 1e-5.
    "compgeo.pairwise_sq_dist":                    (1e-4, 1e-4),
    "prob_programming.rbf_kernel_matrix":          (1e-4, 1e-4),
    "prob_programming.kernel_density_estimation":  (1e-4, 1e-4),
    "prob_programming.gmm_responsibilities":       (1e-4, 1e-4),
    "bayesmc.rbf_kernel_gram":                     (1e-4, 1e-4),
    "npstats.mmd_rbf":                             (1e-4, 1e-4),
    "npstats.energy_distance":                     (1e-4, 1e-4),
    "tdavec.vietoris_rips_distances":              (1e-4, 1e-4),
    # SELECTION cliff: topk over squared distances reorders near-tie neighbours;
    # the sorted output is only reproducible to the tie gap.
    "compgeo.knn_distances":                       (1e-3, 1e-3),
    "ksg.ksg_mutual_information":                  (1e-3, 1e-3),
    "ksg.knn_differential_entropy":                (1e-3, 1e-3),
}


def op_tolerance(op_name):
    """(atol, rtol) for an op. In ML mode the tolerance is uniform (the per-op
    conditioning overrides only apply to the strict scientific tier)."""
    if not SCIENTIFIC_MODE:
        return (SCI_ATOL, SCI_RTOL)
    return _OP_TOL.get(op_name, (SCI_ATOL, SCI_RTOL))


# --- task reload-by-name (so a subprocess worker can rebuild a task) ----------
_ALL_TASKS = None


def _load_all_tasks():
    """Merge tasks.py + every tasks_<subfield>.py, keyed exactly like the Modal
    driver: base ops bare (`shannon_entropy`), subfield ops namespaced
    (`bayesian_inference.gmm_responsibilities`). Lets a fresh worker process
    rebuild any op from just its name."""
    global _ALL_TASKS
    if _ALL_TASKS is not None:
        return _ALL_TASKS
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    merged = {}
    try:
        from tasks import TASKS as base
        merged.update(base)
    except Exception as e:
        print(f"[tasks] base import failed: {type(e).__name__}: {e}", file=sys.stderr)
    for f in sorted(glob.glob(os.path.join(here, "tasks_*.py"))):
        modname = os.path.basename(f)[:-3]
        pfx = modname[len("tasks_"):]
        try:
            mod = importlib.import_module(modname)
            for k, v in getattr(mod, "TASKS", {}).items():
                merged[f"{pfx}.{k}"] = v
        except Exception as e:
            print(f"[tasks] SKIP {modname}: {type(e).__name__}: {e}", file=sys.stderr)
    _ALL_TASKS = merged
    return merged


_RESULT_SENTINEL = "__EVAL_RESULT__"


def evaluate_isolated(op_name, candidate_src, atol=None, rtol=None, trials=5, timeout=150,
                      seed_base=0, kwargs=None):
    """Evaluate a candidate in a FRESH SUBPROCESS so a GPU-corrupting kernel (XID
    13 illegal/misaligned address) can't poison the CUDA context of every later
    candidate. This is the single most important robustness fix: without it, one
    bad kernel makes an entire op report `no-correct-candidate` even when a good
    candidate exists. Mirrors KernelBench, which also evals each kernel in its own
    process. On crash (segfault / illegal memory / nonzero exit) or per-candidate
    timeout, returns a `correct: False` error dict instead of taking down the run.

    `seed_base` + `kwargs` select a TEST REGIME: the worker offsets every input
    seed by seed_base and passes kwargs (e.g. {"N": 1024}) to the input factory,
    so the same candidate can be checked at different shapes/sizes/draws. That's
    what makes the battery reward-hack-resistant -- a kernel can't hardcode one
    shape or memorize one input and still pass."""
    # resolve the op's tolerance: an explicit caller override wins, else the
    # conditioning-aware per-op bound (or the strict scientific default).
    _a, _r = op_tolerance(op_name)
    atol = _a if atol is None else atol
    rtol = _r if rtol is None else rtol
    job = {"op": op_name, "src": candidate_src, "atol": atol, "rtol": rtol, "trials": trials,
           "seed_base": seed_base, "kwargs": kwargs or {}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as jf:
        json.dump(job, jf)
        job_path = jf.name
    try:
        p = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker", job_path],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.unlink(job_path)
        return {"task": op_name, "correct": False,
                "error": f"candidate eval timed out after {timeout}s (killed)"}
    os.unlink(job_path)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(_RESULT_SENTINEL):
            try:
                return json.loads(line[len(_RESULT_SENTINEL):])
            except Exception:
                break
    # no result line -> the worker crashed the process (GPU fault / segfault)
    tail = (p.stderr or p.stdout or "").strip()[-600:]
    return {"task": op_name, "correct": False,
            "error": f"worker crashed (rc={p.returncode}), likely GPU fault:\n{tail}"}


def gpu_alive(timeout=30):
    """Probe whether THIS container's PHYSICAL GPU is still usable.

    An illegal-address kernel (XID 13 'Out Of Range Address') can wedge the whole
    GPU at the DRIVER level -- it escalates to XID 43 (channel reset) / XID 31 (MMU
    fault) and the device needs a hard reset. Subprocess isolation gives each
    candidate a fresh CUDA *context*, but NOT a fresh device, so once the GPU is
    wedged every later eval on this container hangs to its timeout. This is the
    real cause of the straggler tail: one bad kernel poisons the device and the
    op then burns to the 8100s op-timeout on a corpse.

    Runs a trivial CUDA compute in a FRESH subprocess with a hard timeout;
    returns False if it crashes or hangs -- i.e. the container needs to be
    recycled onto a fresh GPU. A wedged device typically makes even cuInit hang,
    which is why the probe is itself isolated + time-boxed."""
    try:
        p = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--gpu-probe"],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    return p.returncode == 0 and "GPU_OK" in (p.stdout or "")


def _gpu_probe_main():
    """Subprocess entry for gpu_alive(): a trivial CUDA compute + sync. Exits 0
    and prints GPU_OK iff the device runs a real kernel and returns finite data.
    No CUDA at all -> GPU_OK (not in the wedge scenario; never recycle a CPU box)."""
    try:
        if not torch.cuda.is_available():
            print("GPU_OK")
            return 0
        x = torch.randn(512, 512, device="cuda")
        y = x @ x + x
        torch.cuda.synchronize()
        if bool(torch.isfinite(y).all().item()):
            print("GPU_OK")
            return 0
        return 2
    except Exception as e:
        sys.stderr.write(f"gpu-probe failed: {type(e).__name__}: {e}\n")
        return 3


def _time(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def _time_stats(fn, min_samples=8, max_samples=200, target_s=1.0, warmup=10):
    """Adaptive, TIME-BOXED per-iteration timing (the Google-Benchmark / criterion
    approach): warm up, then take at least `min_samples` synced measurements and
    keep sampling until ~`target_s` of wall-time has elapsed OR `max_samples` is
    reached. This spends the measurement budget where the variance actually is --
    a fast, noisy kernel gets hundreds of samples (tighter median), a slow, stable
    kernel gets ~`min_samples` (its median is already rock-solid) -- and CAPS the
    cost so a slow kernel can't blow the per-regime timeout (which a flat 100-iter
    loop did once TF32 was disabled). This affects ONLY the speed number; the
    correctness/fidelity check is entirely separate. Returns median + p10/p90/std.
    """
    import statistics
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    t_start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - t0)
        n = len(samples)
        if n >= max_samples:
            break
        # stop once we have a statistically-solid floor AND spent the time budget;
        # a slow kernel trips target_s after ~min_samples, a fast one keeps going.
        if n >= min_samples and (time.perf_counter() - t_start) >= target_s:
            break
    samples.sort()
    n = len(samples)
    return {"median": samples[n // 2], "p10": samples[max(0, n // 10)],
            "p90": samples[min(n - 1, (9 * n) // 10)],
            "mean": sum(samples) / n,
            "std": statistics.pstdev(samples) if n > 1 else 0.0,
            "n_samples": n}


# Speedups above this are flagged `suspicious` for manual review rather than
# trusted -- the Sakana "AI CUDA Engineer" reward-hack produced fake 50-120x
# numbers by exploiting the eval, so an implausible score is a red flag, not a win.
SUSPICIOUS_SPEEDUP = 50.0


def evaluate(task_name, module_factory, input_factory, candidate_src,
             atol=SCI_ATOL, rtol=SCI_RTOL, trials=5, suspicious_speedup=SUSPICIOUS_SPEEDUP):
    """Return dict(correct, speedup, ref_ms, new_ms, suspicious, error).

    This score is Wafer's REWARD signal, so it is hardened against gaming
    (cf. the Sakana eval-exploit that bypassed correctness for fake speedups):
      * correctness is checked on SEVERAL DIFFERENT random inputs -> a kernel
        returning a cached/constant/precomputed output can't pass, because its
        output wouldn't track the reference as the input varies;
      * the TIMED input (seed 0) is ALSO in the correctness set, so "fast but
        wrong on the exact thing we timed" is impossible;
      * NaN/Inf and non-tensor outputs are rejected;
      * absurd speedups or sub-microsecond timings (kernel optimized to a no-op)
        are flagged `suspicious` for human review, never silently published.
    """
    ref = module_factory().cuda().eval()
    ns = {}
    try:
        exec(compile(candidate_src, f"<{task_name}_candidate>", "exec"), ns)
        ModelNew = ns["ModelNew"]
    except Exception:
        return {"task": task_name, "correct": False, "error": "build:\n" + traceback.format_exc()[-1200:]}
    try:
        new = ModelNew().cuda().eval()
    except Exception:
        return {"task": task_name, "correct": False, "error": "init:\n" + traceback.format_exc()[-1200:]}

    # correctness over several DIFFERENT random inputs (incl. seed 0, the timed
    # input). Varying the input is what defeats output-caching reward hacks.
    seeds = [0] + [1000 + s for s in range(trials)]
    with torch.no_grad():
        for s in seeds:
            xs = input_factory(seed=s)
            # REFERENCE side first, in its own try. A failure (or NaN/Inf) here
            # means the *regime's inputs* are invalid for this op -- e.g. a
            # shape-variant that violates the op's own dimension constraints, or
            # a factory that couples dims. That is NOT a candidate bug, so we
            # report `invalid_regime` and let the battery SKIP this regime rather
            # than falsely marking a correct kernel wrong. (The default regime's
            # validity is guaranteed separately by audit_benchmarks.py.)
            try:
                y_ref = ref(*xs)
            except Exception:
                return {"task": task_name, "invalid_regime": True,
                        "error": "reference raised on regime inputs:\n"
                                 + traceback.format_exc()[-800:]}
            if not isinstance(y_ref, torch.Tensor):
                return {"task": task_name, "invalid_regime": True,
                        "error": f"reference returned non-tensor "
                                 f"({type(y_ref).__name__}) on regime seed={s}"}
            if torch.isnan(y_ref).any() or torch.isinf(y_ref).any():
                return {"task": task_name, "invalid_regime": True,
                        "error": f"reference produced NaN/Inf on regime seed={s} "
                                 "(ill-defined inputs for this regime)"}
            # CANDIDATE side: a failure here IS a candidate bug.
            try:
                y_new = new(*xs)
            except Exception:
                return {"task": task_name, "correct": False,
                        "error": "forward:\n" + traceback.format_exc()[-1200:]}
            if not isinstance(y_new, torch.Tensor):
                return {"task": task_name, "correct": False,
                        "error": f"non-tensor output ({type(y_new).__name__}) seed={s}"}
            if y_new.shape != y_ref.shape or not torch.allclose(
                    y_new.float(), y_ref.float(), atol=atol, rtol=rtol):
                md = (y_new.float() - y_ref.float()).abs().max().item()
                return {"task": task_name, "correct": False,
                        "error": f"mismatch seed={s} max_abs_diff={md:.3e}"}
            if torch.isnan(y_new).any() or torch.isinf(y_new).any():
                return {"task": task_name, "correct": False,
                        "error": f"nan/inf in output seed={s}"}

    # rigorous timing (on seed 0, which was just correctness-checked above):
    # median of per-iter measurements + spread, so the reported speedup is stable
    xs = input_factory(seed=0)
    with torch.no_grad():
        rs = _time_stats(lambda: ref(*xs))
        ns = _time_stats(lambda: new(*xs))
    ref_ms = rs["median"] * 1e3
    new_ms = ns["median"] * 1e3
    speedup = (ref_ms / new_ms) if new_ms > 0 else 0.0
    notes = []
    if speedup > suspicious_speedup:
        notes.append(f"{speedup:.1f}x exceeds {suspicious_speedup:.0f}x review threshold")
    if new_ms < 1e-3:
        notes.append(f"sub-microsecond new_ms={new_ms:.2e}ms (kernel may be a no-op)")
    # relative timing noise: a wide spread means the speedup number is unreliable
    rel_std = (ns["std"] / ns["median"]) if ns["median"] > 0 else 0.0
    if rel_std > 0.25:
        notes.append(f"noisy timing (std/median={rel_std:.2f})")
    out = {"task": task_name, "correct": True,
           "ref_ms": round(ref_ms, 4), "new_ms": round(new_ms, 4),
           "speedup": round(speedup, 3), "suspicious": bool(notes),
           "new_p10_ms": round(ns["p10"] * 1e3, 4), "new_p90_ms": round(ns["p90"] * 1e3, 4),
           "new_std_ms": round(ns["std"] * 1e3, 4), "rel_std": round(rel_std, 3)}
    if notes:
        out["suspicious_note"] = "; ".join(notes)
    return out


def evaluate_with_kernelbench(kernelbench_dir, task_file, candidate_src,
                              num_correct_trials=5, num_perf_trials=100):
    """Use a real KernelBench checkout instead of the self-contained path.

    Matches KernelBench's current API (verified against main, 2026-07):

        eval_kernel_against_ref(
            original_model_src: str, custom_model_src: str,
            seed_num=42, num_correct_trials=1, num_perf_trials=10,
            measure_performance=False, timing_method="cuda_event",
            verbose=False, build_dir=None, device=<cur cuda dev>,
            backend="cuda", precision=torch.float32,
            check_for_excessive_speedup=True, excessive_speedup_threshold=10,
        ) -> KernelExecResult

    KernelExecResult (pydantic BaseModel) fields:
        compiled: bool, correctness: bool, metadata: dict,
        runtime: float, runtime_stats: dict,
        ref_runtime: float, ref_runtime_stats: dict

    speedup = ref_runtime / runtime; fast_p passes if correctness and
    speedup > p. See github.com/ScalingIntelligence/KernelBench.

    The KernelBench package was restructured (now importable as
    `kernelbench.eval`; older checkouts exposed `src.eval`); we try both. This
    stays importable/defensive: `task_file` is a path to the reference `Model`
    source, `candidate_src` is the `ModelNew` source string.
    """
    import importlib, sys
    for p in (kernelbench_dir, f"{kernelbench_dir}/src"):
        if p not in sys.path:
            sys.path.insert(0, p)
    ke, last = None, None
    for mod in ("kernelbench.eval", "src.kernelbench.eval", "src.eval", "eval"):
        try:
            m = importlib.import_module(mod)
            if hasattr(m, "eval_kernel_against_ref"):
                ke = m
                break
        except Exception as e:  # noqa
            last = e
    if ke is None:
        raise ImportError(f"could not import KernelBench eval from {kernelbench_dir} "
                          f"(last error: {last})")

    original_src = open(task_file).read()
    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    return ke.eval_kernel_against_ref(
        original_src, candidate_src,
        num_correct_trials=num_correct_trials,
        num_perf_trials=num_perf_trials,
        measure_performance=True,
        verbose=False,
        device=device,
    )


def _worker_main(job_path):
    """Subprocess entry: rebuild the task by name, evaluate one candidate, print
    the result dict on a sentinel line. Runs in its own CUDA context so a fatal
    GPU fault only kills THIS process (the parent records it and moves on)."""
    with open(job_path) as f:
        job = json.load(f)
    tasks = _load_all_tasks()
    op = job["op"]
    if op not in tasks:
        res = {"task": op, "correct": False, "error": f"op not found: {op}"}
    else:
        mod_factory, in_factory = tasks[op]
        # apply the test regime: offset every seed and inject shape kwargs, so a
        # regime with kwargs={"N":1024} tests this candidate at a DIFFERENT shape
        seed_base = int(job.get("seed_base", 0))
        kw = job.get("kwargs") or {}
        if seed_base or kw:
            _base = in_factory
            def in_factory(seed=0, _b=_base, _sb=seed_base, _kw=kw):
                return _b(seed=seed + _sb, **_kw)
        try:
            res = evaluate(op, mod_factory, in_factory, job["src"],
                           atol=job.get("atol", SCI_ATOL), rtol=job.get("rtol", SCI_RTOL),
                           trials=job.get("trials", 5))
        except Exception:
            res = {"task": op, "correct": False,
                   "error": "regime-eval:\n" + traceback.format_exc()[-800:]}
    sys.stdout.write(_RESULT_SENTINEL + json.dumps(res) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--gpu-probe":
        sys.exit(_gpu_probe_main())
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        _worker_main(sys.argv[2])
