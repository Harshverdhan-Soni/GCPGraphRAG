"""End-to-end F1 on UNTOUCHED HotpotQA queries 600-1000 (real data), repaired vs paper-default GCP vs Naive.
Usage: python _final_f1.py [--n 400] [--budgets 1024] ; e.g. --budgets 1024,512 --n 200 for a quicker two-budget run."""
import sys, json, time, argparse, os
sys.path.insert(0, ".")
from research.runner import run_experiment, save_results
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=400); ap.add_argument("--budgets", default="1024")
a = ap.parse_args()
base = json.load(open("research/paper_config.json")); base.pop("_note", None)
t0 = time.time()
for T in [int(x) for x in a.budgets.split(",")]:
    cfg = dict(base, top_k=25, context_length=T, density_floor=0.0)
    for tag, env, bl in [
        (f"F_T{T}_naive_and_paperGCP", dict(IMPORTANCE_MODE="propagated", GCP_COST_EXP="1.0", GAT_AGG_WEIGHT="1.0", GCP_REDUND="0"), ["naive_rag", "gcp_graphrag"]),
        (f"F_T{T}_repairedGCP",        dict(IMPORTANCE_MODE="retrieval",  GCP_COST_EXP="0.15", GAT_AGG_WEIGHT="1.0", GCP_REDUND="0"), ["gcp_graphrag"]),
    ]:
        os.environ.update(env)
        print(f"\n=== {tag} n={a.n} (queries 600+)", flush=True)
        last = [0]
        def prog(d, t, m):
            if d - last[0] >= 50 or d == t:
                last[0] = d; print(f"  {d}/{t} ({(time.time()-t0)/3600:.2f} h)", flush=True)
        try:
            r = run_experiment("hotpotqa", baselines=bl, seeds=1, base_cfg=cfg, limit=a.n, skip=600, progress_cb=prog)
            print("  saved:", save_results(r, tag=tag)["markdown"], flush=True)
            for b, g in r["aggregated"].items():
                m = lambda k: g.get(k, {}).get("mean", 0) * 100
                print(f"  {b:<17} F1 {m('f1'):5.1f} EM {m('exact_match'):5.1f} red {m('context_reduction'):5.1f}", flush=True)
        except Exception as e:
            print(f"  {tag} FAILED: {e}", flush=True)
print(f"\nALL DONE in {(time.time()-t0)/3600:.2f} h", flush=True)
