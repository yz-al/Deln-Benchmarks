"""Deln-Benchmarks CLI.

    python run_benchmark.py --list                 # list all operators
    python run_benchmark.py --audit                # audit oracle contracts
    python run_benchmark.py <op> path/to/ModelNew.py   # score a candidate kernel

A candidate file must define an ``nn.Module`` named ``ModelNew`` whose
``forward`` matches the reference operator's signature. The candidate is scored
across the diverse, reward-hack-resistant battery (multiple random draws + shape
variants); it is CORRECT only if it passes every regime, and its speedup is the
worst-case over regimes. See README.md for the methodology and precision tiers.
"""
import sys

from evaluator import evaluate_isolated, _load_all_tasks, SCIENTIFIC_MODE
from tests import build_battery, run_battery


def _list():
    for op in sorted(_load_all_tasks()):
        print(op)


def _audit():
    import audit_benchmarks
    audit_benchmarks.main() if hasattr(audit_benchmarks, "main") else None


def _score(op, candidate_path):
    tasks = _load_all_tasks()
    if op not in tasks:
        print("unknown operator: {0} (see --list)".format(op))
        return 2
    src = open(candidate_path).read()
    _mod_factory, in_factory = tasks[op]
    regimes = build_battery(op, in_factory, n_seeds=4)

    def eval_regime(seed_base, kwargs):
        return evaluate_isolated(op, src, seed_base=seed_base, kwargs=kwargs)

    rep = run_battery(op, eval_regime, regimes=regimes, input_factory=in_factory)
    tier = "SCIENTIFIC (TF32 off, 1e-5)" if SCIENTIFIC_MODE else "ML-grade (TF32 on, 1e-3)"
    print("operator : {0}".format(op))
    print("tier     : {0}".format(tier))
    print("correct  : {0}   (passes {1}/{2} valid regimes)".format(
        rep.get("correct"), rep.get("n_pass"), rep.get("n_total")))
    print("speedup  : {0}x  (worst-case across regimes)".format(rep.get("min_speedup")))
    if rep.get("suspicious"):
        print("NOTE     : flagged suspicious -- {0}".format(rep.get("suspicious_note", "review")))
    return 0 if rep.get("correct") else 1


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "--list":
        _list(); return 0
    if argv[0] == "--audit":
        _audit(); return 0
    if len(argv) < 2:
        print("usage: run_benchmark.py <op> path/to/ModelNew.py  (or --list / --audit)")
        return 2
    return _score(argv[0], argv[1])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
