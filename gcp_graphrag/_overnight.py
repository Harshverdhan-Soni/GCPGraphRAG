"""Overnight benchmark: HotpotQA, 4 baselines, two regimes. Usage: python _overnight.py [--n 200] [--seeds 1]"""
import sys, json, time, argparse
sys.path.insert(0, ".")
from research.runner import run_experiment, save_results

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--only", default="", help="run only regimes whose name starts with this, e.g. B")
args = ap.parse_args()

base = json.load(open("research/paper_config.json")); base.pop("_note", None)
REGIMES = {
    "A_paper_K8_T4096_eps0.0023": dict(top_k=8,  context_length=4096, density_floor=0.0023),
    "B_budgetbound_K25_T1024_eps0": dict(top_k=25, context_length=1024, density_floor=0.0),
}
t0 = time.time()
for name, over in REGIMES.items():
    if args.only and not name.startswith(args.only):
        continue
    print(f"\n=== regime {name}  (n={args.n}, seeds={args.seeds})", flush=True)
    last = [0]
    def prog(done, total, msg):
        if done - last[0] >= 50 or done == total:
            last[0] = done
            print(f"  {done}/{total}  ({(time.time()-t0)/3600:.2f} h elapsed)", flush=True)
    try:
        r = run_experiment("hotpotqa", seeds=args.seeds, base_cfg=dict(base, **over), limit=args.n, progress_cb=prog)
        paths = save_results(r, tag=name)
        print("  saved:", paths["markdown"], flush=True)
        for b, a in r["aggregated"].items():
            g = lambda k: a.get(k, {}).get("mean", 0) * 100
            print(f"  {b:<17} F1 {g('f1'):5.1f}  EM {g('exact_match'):5.1f}  R@5 {g('recall@5'):5.1f}  red {g('context_reduction'):5.1f}  budget {g('budget_adherence'):5.1f}", flush=True)
    except Exception as e:
        print(f"  regime {name} FAILED: {e}", flush=True)
print(f"\nALL DONE in {(time.time()-t0)/3600:.2f} h", flush=True)
