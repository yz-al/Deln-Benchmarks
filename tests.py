"""
Diverse, multi-regime correctness/benchmark TEST BATTERY generator for the kernel
pipeline.

The whole point of this module is anti-reward-hacking: instead of validating a
candidate kernel against ONE fixed input at ONE fixed shape, we validate it across
a *battery* of regimes that are "different enough that you cannot reward-hack them":

  - several independent RANDOM DRAWS at the default size (distinct seeds), and
  - several SIZE/SHAPE VARIANTS (small + large) derived by introspecting the op's
    `input_factory` signature.

A kernel that overfits to (or hardcodes) one input or one shape will pass some
regimes but fail others, and a kernel is deemed correct ONLY if it passes EVERY
regime.

This module is intentionally *pure / logical / CPU-safe*: battery construction is
just signature introspection + dict bookkeeping. It NEVER imports the evaluator,
never touches the GPU, and never runs a candidate itself. The caller injects an
`evaluate_regime(seed_base, kwargs) -> dict` callable (wired to the hardened
evaluator) into `run_battery`, and this module only aggregates the results.

Interface:
    build_battery(op_name, input_factory, n_seeds=6) -> list[dict]
    battery_signature(op_name, input_factory) -> str          # stable sha1[:16]
    run_battery(op_name, evaluate_regime, regimes=None, input_factory=None) -> dict
"""
import hashlib
import inspect

# Size/shape kwargs we know how to perturb: the integer DIMENSION knobs used
# across the tasks_*.py input factories. Anything else (device, seed, dtype,
# non-int defaults) is left untouched.
#
# Perturbing a dimension is always SAFE now: the evaluator reports a regime whose
# reference can't run (e.g. a factory that couples two dims) as `invalid_regime`,
# and run_battery skips it instead of failing the candidate. So this set can be
# generous -- it only ever ADDS shape coverage where the op supports it. We still
# deliberately exclude non-dimension integer hyperparameters (norm order p/q,
# quadrature ORDER) whose perturbation would test a *different problem* rather
# than a different shape.
_SIZE_PARAMS = {
    # canonical dims
    "B", "N", "D", "M", "Q", "H", "W", "L", "P", "T",
    # lowercase matrix / geometry dims
    "n", "m", "d", "dx", "dy",
    # secondary tensor dims seen across the fields (matrix ranks, class/component
    # counts, action/state sizes, grid/point counts, band limits, ...)
    "K", "R", "I", "J", "S", "A", "E", "V", "X", "Y", "Ne",
    "Npix", "ncols", "Lmax", "npts", "La", "Lb",
}

# Never let a perturbed dimension drop below this — factories generally assume at
# least a couple of rows/cols, and going lower "obviously breaks" them.
_MIN_DIM = 2

# Keep batteries affordable: cap how many size-variant regimes we emit.
_MAX_SIZE_VARIANTS = 6


def _int_default_params(input_factory):
    """Ordered list of (name, default) for int-defaulted size params of the factory.

    Skips device/seed and anything whose default is not a plain positive int, or
    whose name isn't a recognised size knob. Booleans are excluded (bool is an int
    subclass in Python, but a bool default is never a dimension).
    """
    try:
        sig = inspect.signature(input_factory)
    except (TypeError, ValueError):
        return []
    out = []
    for name, param in sig.parameters.items():
        if name in ("device", "seed"):
            continue
        if name not in _SIZE_PARAMS:
            continue
        default = param.default
        if default is inspect.Parameter.empty:
            continue
        if isinstance(default, bool) or not isinstance(default, int):
            continue
        if default < _MIN_DIM:
            continue
        out.append((name, default))
    return out


def _small_value(default):
    """A 'small' variant of an integer dimension that stays valid (>= _MIN_DIM)."""
    return max(_MIN_DIM, default // 2)


# A 'large' shape variant must exercise a bigger shape WITHOUT blowing the
# per-regime timing budget. A flat x2 is fine for O(N) / O(N^2) ops but is
# catastrophic for O(N^3) ops (x2 dim = x8 work), which is what pushed the GP /
# dense-linear-algebra ops past the 150s per-regime timeout. So the large variant
# grows by x1.5 (x3.4 work at worst for a cubic op, vs x8) and is hard-capped at
# an absolute ceiling so no single dimension can explode the sweep.
_LARGE_MULT = 1.5
_MAX_VARIANT_DIM = 4096


def _large_value(default):
    """A 'large' variant of an integer dimension: x1.5 (not x2), capped at
    _MAX_VARIANT_DIM, and always strictly larger than the default so it stays a
    distinct regime."""
    grown = int(round(default * _LARGE_MULT))
    grown = min(grown, _MAX_VARIANT_DIM)
    return max(grown, default + 1)


def build_battery(op_name, input_factory, n_seeds=6):
    """Return a list of "regime" dicts, each ``{"name", "seed_base", "kwargs"}``.

    Regimes:
      - ``n_seeds`` random-draw regimes at DEFAULT size: names "rand0".."rand{n-1}",
        distinct ``seed_base`` per i, ``kwargs`` == {}.
      - SIZE-VARIANT regimes: for each int-defaulted size param of ``input_factory``,
        up to two variants ("<name>_small", "<name>_large") that change just that one
        dimension, each with a distinct ``seed_base`` and single-key ``kwargs``.
        Capped at ~6 variants total so batteries stay affordable.
      - Identical ``kwargs`` combos are de-duplicated.

    Always returns at least the ``n_seeds`` random regimes, even for a factory that
    takes no size kwargs. Conservative: never sets a dimension below ``_MIN_DIM``.
    """
    n_seeds = max(1, int(n_seeds))
    regimes = []
    seen_kwargs = set()

    def _kw_key(kwargs):
        return tuple(sorted(kwargs.items()))

    def _add(name, seed_base, kwargs, dedupe=True):
        # Random regimes all share empty kwargs and are distinguished by seed, so
        # dedupe applies only to the size-variant regimes (where an identical shape
        # combo really is a redundant test).
        if dedupe:
            key = _kw_key(kwargs)
            if key in seen_kwargs:
                return False
            seen_kwargs.add(key)
        regimes.append({"name": name, "seed_base": int(seed_base), "kwargs": dict(kwargs)})
        return True

    # --- random-draw regimes at default size --------------------------------
    # Distinct, well-spread seed bases so the underlying per-regime seeds don't
    # collide with the size-variant seeds below.
    for i in range(n_seeds):
        _add(f"rand{i}", seed_base=1000 + i * 101, kwargs={}, dedupe=False)

    # --- size-variant regimes ----------------------------------------------
    params = _int_default_params(input_factory)
    variant_seed = 5000
    n_variants = 0
    for name, default in params:
        if n_variants >= _MAX_SIZE_VARIANTS:
            break
        candidates = [
            (f"{name}_small", {name: _small_value(default)}),
            (f"{name}_large", {name: _large_value(default)}),
        ]
        for reg_name, kwargs in candidates:
            if n_variants >= _MAX_SIZE_VARIANTS:
                break
            # Only emit variants that actually change the shape and are valid.
            if kwargs[name] == default or kwargs[name] < _MIN_DIM:
                continue
            if _add(reg_name, seed_base=variant_seed, kwargs=kwargs):
                variant_seed += 137
                n_variants += 1

    return regimes


def _regime_descriptor(regime):
    """Stable, hashable descriptor of a regime: (name, sorted kwargs items).

    Intentionally EXCLUDES seed_base — the signature is about *which shapes/tests*
    are in the battery, not about the particular seed offsets.
    """
    kwargs_items = tuple(sorted((str(k), repr(v)) for k, v in regime["kwargs"].items()))
    return (regime["name"], kwargs_items)


def battery_signature(op_name, input_factory):
    """Stable sha1 hex (first 16 chars) over the sorted regime descriptors.

    DETERMINISTIC — depends only on ``op_name`` and the set of regime names/kwargs
    produced by ``build_battery``. No time, no randomness. Used to detect when the
    test set changed (so a champion validated under an old battery can be re-checked).
    """
    regimes = build_battery(op_name, input_factory)
    descriptors = sorted(_regime_descriptor(r) for r in regimes)
    payload = repr((str(op_name), descriptors))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return float((s[mid - 1] + s[mid]) / 2.0)


def run_battery(op_name, evaluate_regime, regimes=None, input_factory=None,
                short_circuit=True):
    """Aggregate a candidate's results across all regimes.

    ``evaluate_regime(seed_base, kwargs) -> dict`` is an INJECTED callable (the caller
    wires it to the hardened evaluator running ONE regime). This module never imports
    the evaluator or touches the GPU. Each returned dict looks like
    ``{"correct": bool, "speedup": float, "suspicious": bool, "error": str?}``.

    If ``regimes`` is None, build them via ``build_battery(op_name, input_factory)``.

    SHORT-CIRCUIT (default on): the moment a candidate FAILS a valid regime, stop --
    a kernel that's wrong on one shape is rejected; there is no need to prove it wrong
    on the rest. This makes rejecting a broken kernel ~Nx cheaper (critical for
    GPU-faulting candidates, which each hang to the per-regime timeout), while keeping
    the reward-hack resistance fully intact: a candidate that PASSES is still checked
    on EVERY regime, so a kernel that overfits one shape is still caught. Invalid
    regimes never trigger the short-circuit (they're skipped). Pass short_circuit=False
    to force a complete per-regime report.

    A regime whose result carries ``invalid_regime=True`` (the reference itself
    could not run on that regime's inputs) is SKIPPED: it does not count toward
    ``n_total`` and cannot fail the candidate. This is the mechanism that keeps a
    correct kernel from being punished for a factory whose dimensions are coupled.

    Returns:
      {"correct": all(case.correct over VALID regimes) and n_total > 0,
       "n_pass", "n_total" (valid regimes only), "n_skipped" (invalid regimes),
       "min_speedup", "median_speedup",   # over CORRECT cases (0.0 if none)
       "suspicious": any(case.suspicious for PASSING cases),
       "cases": [{"name","correct","speedup","suspicious","error"} ...],
       "battery_sig": battery_signature(...) if input_factory else None}
    """
    if regimes is None:
        regimes = build_battery(op_name, input_factory)

    cases = []
    correct_speedups = []
    n_pass = 0
    n_skipped = 0
    all_correct = True
    any_suspicious = False

    for regime in regimes:
        name = regime["name"]
        seed_base = regime["seed_base"]
        kwargs = regime.get("kwargs", {})
        try:
            result = evaluate_regime(seed_base, kwargs) or {}
        except Exception as exc:  # a crashing regime is a failing regime
            result = {"correct": False, "speedup": 0.0, "suspicious": False,
                      "error": f"{type(exc).__name__}: {exc}"}

        # An INVALID regime (the reference itself couldn't run on these inputs --
        # e.g. a shape-variant that violates the op's own dimension constraints)
        # is SKIPPED, not counted as a failure. This is what lets a correct kernel
        # survive a factory whose dims are coupled: the bad shape-variant simply
        # drops out of the battery instead of falsely failing the candidate.
        if result.get("invalid_regime"):
            n_skipped += 1
            cases.append({
                "name": name, "skipped": True, "correct": None,
                "speedup": 0.0, "suspicious": False,
                "error": result.get("error"),
            })
            continue

        correct = bool(result.get("correct", False))
        speedup = float(result.get("speedup", 0.0) or 0.0)
        suspicious = bool(result.get("suspicious", False))
        error = result.get("error")

        cases.append({
            "name": name,
            "correct": correct,
            "speedup": speedup,
            "suspicious": suspicious,
            "error": error,
        })

        if correct:
            n_pass += 1
            correct_speedups.append(speedup)
            if suspicious:
                any_suspicious = True
        else:
            all_correct = False
            if short_circuit:
                # reject cheap: a kernel wrong on one valid regime is wrong. Stop
                # here instead of paying the (possibly hung/timeout) cost of every
                # remaining regime. Passing candidates never hit this, so full
                # multi-shape coverage of real winners is unchanged.
                break

    # Only VALID (non-skipped) regimes that were actually EVALUATED count toward the
    # verdict. A battery with no valid regimes at all is not "correct" -- nothing
    # actually validated the kernel.
    n_total = len(cases) - n_skipped
    overall_correct = all_correct and n_total > 0

    min_speedup = float(min(correct_speedups)) if correct_speedups else 0.0
    median_speedup = _median(correct_speedups) if correct_speedups else 0.0

    battery_sig = battery_signature(op_name, input_factory) if input_factory else None

    return {
        "correct": overall_correct,
        "n_pass": n_pass,
        "n_total": n_total,
        "n_skipped": n_skipped,
        "min_speedup": min_speedup,
        "median_speedup": median_speedup,
        "suspicious": any_suspicious,
        "cases": cases,
        "battery_sig": battery_sig,
    }


# --------------------------------------------------------------------------- #
# CPU-only self-test (no CUDA).                                                 #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    _ok = True

    def check(name, cond):
        global _ok
        good = bool(cond)
        _ok = _ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    # Fake factories with different signatures (never actually called for tensors).
    def factory_sized(device="cuda", seed=0, B=4096, D=512):
        return [device, seed, B, D]

    def factory_plain(device="cuda", seed=0):
        return [device, seed]

    N_SEEDS = 6

    bat_sized = build_battery("sized_op", factory_sized, n_seeds=N_SEEDS)
    bat_plain = build_battery("plain_op", factory_plain, n_seeds=N_SEEDS)

    sized_names = [r["name"] for r in bat_sized]
    plain_names = [r["name"] for r in bat_plain]

    # --- n_seeds random regimes for BOTH factories --------------------------
    sized_rand = [n for n in sized_names if n.startswith("rand")]
    plain_rand = [n for n in plain_names if n.startswith("rand")]
    check("sized: n_seeds random regimes", len(sized_rand) == N_SEEDS)
    check("plain: n_seeds random regimes", len(plain_rand) == N_SEEDS)
    check("sized: rand names are rand0..rand5",
          sized_rand == [f"rand{i}" for i in range(N_SEEDS)])

    # --- size-variant regimes only for the sized factory --------------------
    for expected in ("B_small", "B_large", "D_small", "D_large"):
        check(f"sized: has {expected}", expected in sized_names)
    plain_variants = [n for n in plain_names if not n.startswith("rand")]
    check("plain: no size-variant regimes", plain_variants == [])
    check("plain: exactly n_seeds regimes total", len(bat_plain) == N_SEEDS)

    # --- distinct seed_bases (random + variant regimes don't collide) -------
    seed_bases = [r["seed_base"] for r in bat_sized]
    check("sized: all seed_bases distinct", len(set(seed_bases)) == len(seed_bases))

    # --- all perturbed kwargs stay >= 2 -------------------------------------
    all_kwargs_valid = True
    for r in bat_sized:
        for k, v in r["kwargs"].items():
            if isinstance(v, int) and v < 2:
                all_kwargs_valid = False
    check("sized: all kwargs values >= 2", all_kwargs_valid)

    # concrete expected values for B (default 4096) and D (default 512)
    kw_by_name = {r["name"]: r["kwargs"] for r in bat_sized}
    check("sized: B_small == 2048", kw_by_name.get("B_small") == {"B": 2048})
    check("sized: B_large == 4097", kw_by_name.get("B_large") == {"B": 4097})
    check("sized: D_small == 256", kw_by_name.get("D_small") == {"D": 256})
    check("sized: D_large == 768", kw_by_name.get("D_large") == {"D": 768})

    # --- dedupe: no duplicate kwargs combos among size-variant regimes ------
    # (random regimes intentionally share empty kwargs, distinguished by seed.)
    variant_kw_keys = [tuple(sorted(r["kwargs"].items()))
                       for r in bat_sized if not r["name"].startswith("rand")]
    check("sized: size-variant kwargs combos are unique",
          len(set(variant_kw_keys)) == len(variant_kw_keys))

    # --- size-variant cap ----------------------------------------------------
    def factory_many(device="cuda", seed=0, B=64, N=64, D=64, M=64, H=64, W=64):
        return []
    bat_many = build_battery("many_op", factory_many, n_seeds=N_SEEDS)
    many_variants = [n for n in bat_many if not n["name"].startswith("rand")]
    check("many: size-variants capped at 6", len(many_variants) <= _MAX_SIZE_VARIANTS)

    # --- signature: stable across calls, differs between factories ----------
    sig_a1 = battery_signature("sized_op", factory_sized)
    sig_a2 = battery_signature("sized_op", factory_sized)
    sig_b = battery_signature("plain_op", factory_plain)
    check("signature is 16 hex chars", len(sig_a1) == 16 and all(c in "0123456789abcdef" for c in sig_a1))
    check("signature stable across two calls", sig_a1 == sig_a2)
    check("signature differs between factories", sig_a1 != sig_b)
    # op_name participates in the signature
    check("signature differs with op_name",
          battery_signature("other_name", factory_sized) != sig_a1)

    # --- run_battery with a FAKE evaluate_regime ----------------------------
    # Correct everywhere with speedup 2.0, EXCEPT it fails one specific large-shape
    # regime (B_large) -> overall correct must be False.
    def fake_eval_fail_one(seed_base, kwargs):
        if kwargs.get("B") == 4097:  # the B_large regime
            return {"correct": False, "speedup": 0.0, "suspicious": False,
                    "error": "hardcoded shape mismatch"}
        return {"correct": True, "speedup": 2.0, "suspicious": False}

    # COMPLETE report (short_circuit=False): every regime runs, one fails.
    res_full = run_battery("sized_op", fake_eval_fail_one, input_factory=factory_sized,
                           short_circuit=False)
    check("run_battery(full): overall correct is False (one regime failed)",
          res_full["correct"] is False)
    check("run_battery(full): n_total matches battery size",
          res_full["n_total"] == len(bat_sized))
    check("run_battery(full): n_pass == n_total - 1",
          res_full["n_pass"] == len(bat_sized) - 1)
    check("run_battery(full): min_speedup over correct == 2.0", res_full["min_speedup"] == 2.0)
    check("run_battery(full): battery_sig present", res_full["battery_sig"] == sig_a1)
    failing = [c for c in res_full["cases"] if c.get("correct") is False]
    check("run_battery(full): exactly one failing case named B_large",
          len(failing) == 1 and failing[0]["name"] == "B_large")
    check("run_battery(full): failing case carries error string",
          failing[0]["error"] == "hardcoded shape mismatch")

    # SHORT-CIRCUIT (default): stops at the first failing regime (B_large), so fewer
    # regimes are evaluated and the last evaluated case IS the failure.
    res = run_battery("sized_op", fake_eval_fail_one, input_factory=factory_sized)
    check("run_battery(sc): overall correct is False", res["correct"] is False)
    check("run_battery(sc): stopped early (n_total < full battery)",
          res["n_total"] < len(bat_sized))
    evaluated = [c for c in res["cases"] if not c.get("skipped")]
    check("run_battery(sc): last evaluated case is the failure",
          evaluated[-1]["correct"] is False and evaluated[-1]["name"] == "B_large")
    check("run_battery(sc): exactly one failing case (rejected cheap)",
          sum(1 for c in evaluated if c.get("correct") is False) == 1)

    # --- run_battery where EVERYTHING passes --------------------------------
    def fake_eval_all_pass(seed_base, kwargs):
        return {"correct": True, "speedup": 3.0, "suspicious": False}

    res_ok = run_battery("sized_op", fake_eval_all_pass, input_factory=factory_sized)
    check("run_battery(all pass): overall correct True", res_ok["correct"] is True)
    check("run_battery(all pass): n_pass == n_total",
          res_ok["n_pass"] == res_ok["n_total"])
    check("run_battery(all pass): median_speedup == 3.0", res_ok["median_speedup"] == 3.0)

    # --- run_battery: no correct cases -> speedups 0.0 ----------------------
    def fake_eval_all_fail(seed_base, kwargs):
        return {"correct": False, "speedup": 0.0}

    res_bad = run_battery("sized_op", fake_eval_all_fail, input_factory=factory_sized)
    check("run_battery(all fail): correct False", res_bad["correct"] is False)
    check("run_battery(all fail): min_speedup 0.0", res_bad["min_speedup"] == 0.0)
    check("run_battery(all fail): median_speedup 0.0", res_bad["median_speedup"] == 0.0)

    # --- run_battery: suspicious only counts PASSING cases ------------------
    def fake_eval_suspicious_fail(seed_base, kwargs):
        # the failing regime is flagged suspicious, but since it FAILED it must
        # not make the overall report suspicious.
        if kwargs.get("B") == 4097:
            return {"correct": False, "speedup": 0.0, "suspicious": True}
        return {"correct": True, "speedup": 2.0, "suspicious": False}

    res_susp = run_battery("sized_op", fake_eval_suspicious_fail, input_factory=factory_sized)
    check("run_battery: suspicious ignores failing cases", res_susp["suspicious"] is False)

    def fake_eval_suspicious_pass(seed_base, kwargs):
        if kwargs.get("B") == 2048:  # a PASSING regime flagged suspicious
            return {"correct": True, "speedup": 100.0, "suspicious": True}
        return {"correct": True, "speedup": 2.0, "suspicious": False}

    res_susp2 = run_battery("sized_op", fake_eval_suspicious_pass, input_factory=factory_sized)
    check("run_battery: suspicious flagged on passing case", res_susp2["suspicious"] is True)

    # --- run_battery: a crashing evaluate_regime becomes a failed case ------
    def fake_eval_crash(seed_base, kwargs):
        if kwargs.get("D") == 768:
            raise RuntimeError("boom")
        return {"correct": True, "speedup": 2.0}

    res_crash = run_battery("sized_op", fake_eval_crash, input_factory=factory_sized)
    crash_cases = [c for c in res_crash["cases"] if c["name"] == "D_large"]
    check("run_battery: crashing regime -> correct False", res_crash["correct"] is False)
    check("run_battery: crashing regime records error",
          len(crash_cases) == 1 and "boom" in (crash_cases[0]["error"] or ""))

    # --- run_battery: input_factory=None -> battery_sig None ----------------
    explicit_regimes = build_battery("sized_op", factory_sized, n_seeds=N_SEEDS)
    res_none = run_battery("sized_op", fake_eval_all_pass, regimes=explicit_regimes,
                           input_factory=None)
    check("run_battery: battery_sig None when no input_factory",
          res_none["battery_sig"] is None)
    check("run_battery: works with explicit regimes",
          res_none["n_total"] == len(explicit_regimes))

    # --- build_battery: at least n_seeds regimes even with 0 size kwargs -----
    check("plain: at least n_seeds regimes", len(bat_plain) >= N_SEEDS)

    print("ALL PASS" if _ok else "SOME FAILED")
    raise SystemExit(0 if _ok else 1)
