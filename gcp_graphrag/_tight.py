"""Tight-budget sweep (T=512, 256): Naive vs GCP (raw / 0.3 mix). Was: diagnostic (regime B, K=25, T=1024, eps=0): which scoring makes GCP match Naive?
Usage: python _diag.py [--n 200]   Runs: R=raw retrieval, R=mix 0.3, then Naive at K=4 and K=5."""
import sys, json, time, argparse, os
sys.path.insert(0, ".")
from research.runner import run_experiment, save_results
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); a = ap.parse_args()
base = json.load(open("research/paper_config.json")); base.pop("_note", None)
B = dict(top_k=25, context_length=1024, density_floor=0.0)
RUNS = []
for T in (512, 256):
    over = dict(B, context_length=T)
    RUNS.append((f"T{T}_naive_gcp_raw", "retrieval", ["naive_rag", "gcp_graphrag"], over))
    RUNS.append((f"T{T}_gcp_mix0.3",    "mix:0.3",   ["gcp_graphrag"], over))
t0 = time.time()
for name, mode, bl, over in RUNS:
    os.environ["IMPORTANCE_MODE"] = mode
    print(f"\n=== {name} mode={mode} n={a.n}", flush=True)
    last = [0]
    def prog(d, t, m):
        if d - last[0] >= 50 or d == t:
            last[0] = d; print(f"  {d}/{t} ({(time.time()-t0)/3600:.2f} h)", flush=True)
    try:
        r = run_experiment("hotpotqa", baselines=bl, seeds=1, base_cfg=dict(base, **over), limit=a.n, progress_cb=prog)
        print("  saved:", save_results(r, tag=name)["markdown"], flush=True)
        for b, g in r["aggregated"].items():
            m = lambda k: g.get(k, {}).get("mean", 0) * 100
            print(f"  {b:<17} F1 {m('f1'):5.1f} EM {m('exact_match'):5.1f} red {m('context_reduction'):5.1f}", flush=True)
    except Exception as e:
        print(f"  {name} FAILED: {e}", flush=True)
print(f"\nALL DONE in {(time.time()-t0)/3600:.2f} h", flush=True)
