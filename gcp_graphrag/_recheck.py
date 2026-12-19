"""Re-check selection quality AFTER the embedding fix (candidates now carry real vectors).
Explore on queries [0:600]; confirm the best GCP config on untouched queries [600:1000]. No LLM.
Usage: python _recheck.py"""
import sys, json, os, statistics as st, math, itertools
sys.path.insert(0, ".")
from research import datasets as ds
from research.runner import _cfg_from_dict
from research.baseline_pipeline import ResearchPipeline
from research.metrics import _norm_title
from corpus.store import load_all
cfg = json.load(open("research/paper_config.json")); cfg.pop("_note", None)
meta, embs = load_all()
allq = ds.load_queries("hotpotqa", limit=1000)
explore, confirm = allq[:600], allq[600:1000]
print(f"queries: explore={len(explore)} confirm={len(confirm)}")
MODES = ["propagated", "retrieval", "mix:0.3"]; ALPHAS = ["1.0", "0.5", "0.15"]
CONFIGS = [(m, a) for m in MODES for a in ALPHAS]
def kept(pipe, kind, cands, q_emb, budget, gold, mode="propagated", alpha="1.0"):
    os.environ["IMPORTANCE_MODE"] = mode; os.environ["GCP_COST_EXP"] = alpha
    ev = pipe._run_flat("naive_rag", cands, q_emb, budget)[0] if kind == "naive" else pipe._run_graph("gcp_graphrag", cands, q_emb, budget)[0]
    return len(gold & {_norm_title(e["source"]) for e in ev}) / len(gold)
def run(queries, pipe, configs):
    out = {"naive": []}; out.update({c: [] for c in configs})
    for q in queries:
        gold = {_norm_title(g) for g in q["gold_sources"]}
        if not gold: continue
        q_emb, cands = pipe.encode_and_retrieve(q["question"], "en", top_k=25)
        b = pipe.compute_token_budget(q["question"])
        out["naive"].append(kept(pipe, "naive", cands, q_emb, b, gold))
        for c in configs: out[c].append(kept(pipe, "gcp", cands, q_emb, b, gold, *c))
    return out
def pd(a, b):
    d = [x - y for x, y in zip(a, b)]; return 100 * st.mean(d), 100 * st.stdev(d) / math.sqrt(len(d))
res = {}
for T in (512, 1024):
    pipe = ResearchPipeline(_cfg_from_dict({**cfg, "seed": 1, "top_k": 25, "context_length": T, "density_floor": 0.0}))
    pipe.index_corpus_from_matrix(meta, embs)
    res[T] = {"explore": run(explore, pipe, CONFIGS)}
    res[T]["pipe"] = pipe
print("\nEXPLORE: gold-kept %  (paired Δ vs naive)")
print(f"{'mode':<11}{'alpha':>6}" + "".join(f"   T{T}" + " " * 14 for T in (512, 1024)))
print(f"{'naive':<17}" + "".join(f"   {100*st.mean(res[T]['explore']['naive']):5.1f}" + " " * 14 for T in (512, 1024)))
for c in CONFIGS:
    row = f"{c[0]:<11}{c[1]:>6}"
    for T in (512, 1024):
        e = res[T]["explore"]; m, se = pd(e[c], e["naive"])
        row += f"   {100*st.mean(e[c]):5.1f} {m:+5.1f}±{se:.1f}  "
    print(row)
best = max(CONFIGS, key=lambda c: sum(st.mean(res[T]["explore"][c]) for T in (512, 1024)))
print(f"\nBest on explore: mode={best[0]} alpha={best[1]}   (also checking the paper default propagated/1.0)")
print("CONFIRM (untouched queries 600-1000): gold-kept %, paired Δ vs naive")
for T in (512, 1024):
    cf = run(confirm, res[T]["pipe"], list({best, ("propagated", "1.0")}))
    for c in [best, ("propagated", "1.0")]:
        m, se = pd(cf[c], cf["naive"])
        print(f"  T={T} {c[0]:<10} a={c[1]:<5} naive {100*st.mean(cf['naive']):.1f}  gcp {100*st.mean(cf[c]):.1f}  Δ {m:+.1f} ± {se:.1f}")
