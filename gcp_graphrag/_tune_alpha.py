"""Held-out tuning of the GCP cost exponent (no LLM). Dev = queries [200:600], Test = first 200.
Usage: python _tune_alpha.py"""
import sys, json, os, statistics as st, math
sys.path.insert(0, ".")
from research import datasets as ds
from research.runner import _cfg_from_dict
from research.baseline_pipeline import ResearchPipeline
from research.metrics import _norm_title
from corpus.store import load_all
cfg = json.load(open("research/paper_config.json")); cfg.pop("_note", None)
meta, embs = load_all()
allq = ds.load_queries("hotpotqa", limit=600)
test, dev = allq[:200], allq[200:600]
print(f"queries: test={len(test)} dev={len(dev)}")
ALPHAS = ["1.0", "0.75", "0.5", "0.35", "0.25", "0.15", "0.0"]
def run(queries, T, pipe):
    out = {"naive": []}; out.update({a: [] for a in ALPHAS})
    for q in queries:
        gold = {_norm_title(g) for g in q["gold_sources"]}
        if not gold: continue
        q_emb, cands = pipe.encode_and_retrieve(q["question"], "en", top_k=25)
        budget = pipe.compute_token_budget(q["question"])
        os.environ["IMPORTANCE_MODE"] = "propagated"
        ev, _, _ = pipe._run_flat("naive_rag", cands, q_emb, budget)
        out["naive"].append(len(gold & {_norm_title(e["source"]) for e in ev}) / len(gold))
        os.environ["IMPORTANCE_MODE"] = "retrieval"
        for a in ALPHAS:
            os.environ["GCP_COST_EXP"] = a
            ev, _, _ = pipe._run_graph("gcp_graphrag", cands, q_emb, budget)
            out[a].append(len(gold & {_norm_title(e["source"]) for e in ev}) / len(gold))
    return out
def paired(a, b):
    d = [x - y for x, y in zip(a, b)]; m = st.mean(d); se = st.stdev(d) / math.sqrt(len(d)); return 100*m, 100*se
res = {}
for T in (512, 1024):
    pipe = ResearchPipeline(_cfg_from_dict({**cfg, "seed": 1, "top_k": 25, "context_length": T, "density_floor": 0.0}))
    pipe.index_corpus_from_matrix(meta, embs)
    res[T] = {"dev": run(dev, T, pipe), "test": run(test, T, pipe)}
print("\nDEV (gold-kept %, and paired diff vs naive):")
print(f"{'alpha':>6}" + "".join(f"  T{T}: kept   Δnaive" for T in (512, 1024)))
for a in ["naive"] + ALPHAS:
    row = f"{a:>6}"
    for T in (512, 1024):
        d = res[T]["dev"]; k = 100*st.mean(d[a])
        row += f"  {k:11.1f}" + (f"  {paired(d[a], d['naive'])[0]:+5.1f}±{paired(d[a], d['naive'])[1]:.1f}" if a != "naive" else "          ")
    print(row)
best = max(ALPHAS, key=lambda a: sum(st.mean(res[T]["dev"][a]) for T in (512, 1024)))
print(f"\nBest alpha on DEV (mean gold-kept over both budgets): {best}")
print("TEST (first 200, untouched by the choice): gold-kept %, paired Δ vs naive")
for T in (512, 1024):
    t = res[T]["test"]; m, se = paired(t[best], t["naive"])
    print(f"  T={T}: naive {100*st.mean(t['naive']):.1f}  gcp(a={best}) {100*st.mean(t[best]):.1f}  Δ {m:+.1f} ± {se:.1f}")
