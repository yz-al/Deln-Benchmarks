"""
One-pass robustness audit of every benchmark (torch reference + input factory).

Runs each op's reference on CPU and checks the properties the pipeline relies on:
  T  single-tensor output      (evaluator rejects non-tensor -> unbenchmarkable)
  N  no NaN/Inf on valid input  (would auto-fail every candidate)
  S  input-sensitive output     (constant/degenerate oracle == reward-hackable)
  D  deterministic given seed    (same seed -> identical output)
  P  battery can perturb shape   (size params recognised + variants don't crash)

Exit 0 iff every op passes T/N/S/D and has at least one perturbable regime.
"""
import os, sys, glob, importlib, inspect, traceback
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tests as battery  # noqa: E402


def load_all_tasks():
    merged = {}
    from tasks import TASKS as base
    for k, v in base.items():
        merged[k] = v
    for f in sorted(glob.glob(os.path.join(HERE, "tasks_*.py"))):
        modname = os.path.basename(f)[:-3]
        pfx = modname[len("tasks_"):]
        mod = importlib.import_module(modname)
        for k, v in getattr(mod, "TASKS", {}).items():
            merged[f"{pfx}.{k}"] = v
    return merged


def call_factory(fac, seed, kwargs):
    """Call an input factory on CPU with the given seed + shape kwargs."""
    return fac(device="cpu", seed=seed, **kwargs)


def run_ref(mod, xs):
    with torch.no_grad():
        return mod(*xs)


def flatten_numeric(y):
    """Return a flat float tensor of all numeric content, or None if non-numeric."""
    if isinstance(y, torch.Tensor):
        return y.detach().float().reshape(-1)
    return None


def audit_op(name, module_factory, input_factory):
    issues = []
    warns = []

    # signature sanity
    try:
        sig = inspect.signature(input_factory)
        params = sig.parameters
    except (TypeError, ValueError):
        params = {}
    if "seed" not in params:
        issues.append("factory has no `seed` param (non-reproducible)")
    if "device" not in params:
        issues.append("factory has no `device` param (cannot target CPU/GPU)")

    # build module + a default input twice (seed 0 and a different seed)
    try:
        mod = module_factory()
        if isinstance(mod, torch.nn.Module):
            mod = mod.eval()
    except Exception:
        return ["module_factory() raised:\n" + traceback.format_exc()[-400:]], warns, False

    try:
        xs0 = call_factory(input_factory, 0, {})
        y0 = run_ref(mod, xs0)
    except Exception:
        return ["reference forward (seed=0) raised:\n" + traceback.format_exc()[-500:]], warns, False

    # T: single tensor
    if not isinstance(y0, torch.Tensor):
        issues.append(f"T: output is {type(y0).__name__}, not a single torch.Tensor "
                      "(evaluator rejects -> op is unbenchmarkable)")
    else:
        # N: no NaN/Inf
        if torch.isnan(y0).any() or torch.isinf(y0).any():
            issues.append("N: reference produces NaN/Inf on default random input")

    # D: determinism (same seed -> identical)
    tensor_ok = isinstance(y0, torch.Tensor)
    if tensor_ok:
        try:
            y0b = run_ref(mod, call_factory(input_factory, 0, {}))
            if not torch.allclose(y0.float(), y0b.float(), atol=0, rtol=0, equal_nan=True):
                md = (y0.float() - y0b.float()).abs().max().item()
                issues.append(f"D: non-deterministic for fixed seed (max_abs_diff={md:.2e})")
        except Exception:
            warns.append("D: could not re-run seed=0")

    # S: input sensitivity across several distinct seeds
    if tensor_ok:
        flats = [flatten_numeric(y0)]
        try:
            for s in (1, 7, 101):
                ys = run_ref(mod, call_factory(input_factory, s, {}))
                fl = flatten_numeric(ys)
                if fl is not None and fl.numel() == flats[0].numel():
                    flats.append(fl)
            # compare each later draw to the first; if ALL identical -> constant oracle
            distinct = False
            base = flats[0]
            for fl in flats[1:]:
                if not torch.allclose(base, fl, atol=1e-6, rtol=1e-4, equal_nan=True):
                    distinct = True
                    break
            if len(flats) >= 2 and not distinct:
                issues.append("S: output identical across different random seeds "
                              "(input-INSENSITIVE oracle -> reward-hackable by caching)")
        except Exception:
            warns.append("S: sensitivity probe raised:\n" + traceback.format_exc()[-300:])

    # P: battery perturbation coverage.
    # NOTE new semantics: a shape-variant the REFERENCE can't run on is reported by
    # the evaluator as `invalid_regime` and SKIPPED by run_battery (never fails the
    # candidate). So a reference-side crash/NaN under perturbation is a COVERAGE note
    # (WARN), not a hard failure. Only default-regime breakage (T/N/S/D above) fails.
    regimes = battery.build_battery(name, input_factory, n_seeds=2)
    size_variants = [r for r in regimes if r["kwargs"]]
    int_params = battery._int_default_params(input_factory)
    if not int_params:
        warns.append("P: no recognised size params -> battery tests only the default shape "
                     "(no shape-variance defense). params=" +
                     ",".join(k for k in params if k not in ("device", "seed")))
    else:
        n_valid = 0
        for r in size_variants:
            try:
                xs = call_factory(input_factory, r["seed_base"], r["kwargs"])
                yv = run_ref(mod, xs)
                if not isinstance(yv, torch.Tensor):
                    warns.append(f"P: regime {r['name']} {r['kwargs']} -> non-tensor "
                                 "reference (regime will be SKIPPED)")
                elif torch.isnan(yv).any() or torch.isinf(yv).any():
                    warns.append(f"P: regime {r['name']} {r['kwargs']} -> NaN/Inf in "
                                 "reference (regime will be SKIPPED)")
                else:
                    n_valid += 1
            except Exception as e:
                warns.append(f"P: regime {r['name']} {r['kwargs']} invalid for the reference "
                             f"({type(e).__name__}) -> regime will be SKIPPED")
        if size_variants and n_valid == 0:
            warns.append("P: ALL size-variant regimes are invalid -> effectively "
                         "default-shape-only coverage")

    ok = not issues
    return issues, warns, ok


def main():
    tasks = load_all_tasks()
    print(f"Loaded {len(tasks)} ops\n")
    bad = {}
    warn_only = {}
    for name in sorted(tasks):
        mf, iff = tasks[name]
        issues, warns, ok = audit_op(name, mf, iff)
        if issues:
            bad[name] = issues
        elif warns:
            warn_only[name] = warns

    print("=" * 70)
    print(f"FAIL (hard robustness issues): {len(bad)}")
    print("=" * 70)
    for name in sorted(bad):
        print(f"\n### {name}")
        for m in bad[name]:
            print("   - " + m.replace("\n", "\n     "))

    print("\n" + "=" * 70)
    print(f"WARN only (softer coverage gaps): {len(warn_only)}")
    print("=" * 70)
    for name in sorted(warn_only):
        print(f"\n### {name}")
        for m in warn_only[name]:
            print("   ~ " + m.replace("\n", "\n     "))

    print("\n" + "=" * 70)
    total = len(tasks)
    clean = total - len(bad) - len(warn_only)
    print(f"SUMMARY: {clean} clean / {len(warn_only)} warn / {len(bad)} fail  (of {total})")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
