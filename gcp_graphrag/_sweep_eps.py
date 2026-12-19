import sys, json
sys.path.insert(0, ".")
from research.runner import run_experiment

base = json.load(open("research/paper_config.json")); base.pop("_note", None)
base["top_k"] = 8
print("K=8 | paper reports ~41% context reduction at T_max=4096", flush=True)
print("ctx   eps      f1     EM    recall@5  budget_adh  ctx_red", flush=True)
for ctx in [4096, 1024]:
    for eps in [0.04, 0.01, 0.004, 0.0]:
        cfg = dict(base, context_length=ctx, density_floor=eps)
        r = run_experiment(dataset="hotpotqa", baselines=["gcp_graphrag"], seeds=1, base_cfg=cfg, limit=20)
        a = r["aggregated"]["gcp_graphrag"]
        g = lambda k: a.get(k, {}).get("mean", 0) * 100
        print(f"{ctx:<5} {eps:<8} {g('f1'):5.1f}% {g('exact_match'):5.1f}% {g('recall@5'):6.1f}%  {g('budget_adherence'):8.1f}%  {g('context_reduction'):6.1f}%", flush=True)
