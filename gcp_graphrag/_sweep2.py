import sys, json
sys.path.insert(0, ".")
from research.runner import run_experiment

base = json.load(open("research/paper_config.json")); base.pop("_note", None)
base.update(top_k=8, context_length=4096)
N = 50
print(f"K=8, T_max=4096, {N} queries | paper: ~41% reduction", flush=True)
print("method        eps       f1     EM    ctx_red  budget_adh", flush=True)

def row(name, eps, a):
    g = lambda k: a.get(k, {}).get("mean", 0) * 100
    print(f"{name:<13} {eps:<8} {g('f1'):5.1f}% {g('exact_match'):5.1f}%  {g('context_reduction'):6.1f}%  {g('budget_adherence'):6.1f}%", flush=True)

first = True
for eps in [0.0, 0.0005, 0.001, 0.002, 0.003]:
    bl = ["naive_rag", "gcp_graphrag"] if first else ["gcp_graphrag"]
    r = run_experiment(dataset="hotpotqa", baselines=bl, seeds=1, base_cfg=dict(base, density_floor=eps), limit=N)
    if first:
        row("naive_rag", "-", r["aggregated"]["naive_rag"])
        first = False
    row("gcp_graphrag", eps, r["aggregated"]["gcp_graphrag"])
