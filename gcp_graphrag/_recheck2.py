"""Does a residual/self term repair the propagated score? Explore on queries [0:600], confirm on [600:1000]. No LLM.
Usage: python _recheck2.py"""
import sys, json, os, statistics as st, math
sys.path.insert(0, ".")
from research import datasets as ds
from research.runner import _cfg_from_dict
from research.baseline_pipeline import ResearchPipeline
from research.metrics import _norm_title
from corpus.store import load_all
import numpy as np
cfg = json.load(open("research/paper_config.json")); cfg.pop("_note", None)
meta, embs = load_all()
allq = ds.load_queries("hotpotqa", limit=1000); explore, confirm = allq[:600], allq[600:1000]
WS = ["1.0", "0.5", "0.25", "0.1", "0.0"]
def kept(pipe, kind, cands, q_emb, b, gold, mode="propagated", alpha="0.15", w="1.0"):
    os.environ.update(IMPORTANCE_MODE=mode, GCP_COST_EXP=alpha, GAT_AGG_WEIGHT=w)
    ev = pipe._run_flat("naive_rag", cands, q_emb, b)[0] if kind == "naive" else pipe._run_graph("gcp_graphrag", cands, q_emb, b)[0]
    return len(gold & {_norm_title(e["source"]) for e in ev}) / len(gold)
def run(qs, pipe, configs):
    out = {"naive": []}; out.update({c: [] for c in configs}); chk = []
    for q in qs:
        gold = {_norm_title(g) for g in q["gold_sources"]}
        if not gold: continue
        q_emb, cands = pipe.encode_and_retrieve(q["question"], "en", top_k=25)
        if len(chk) < 20 and cands and "embedding" in cands[0]:
            chk.append(abs(float(np.dot(cands[0]["embedding"], q_emb)) - cands[0]["score"]))
        b = pipe.compute_token_budget(q["question"])
        out["naive"].append(kept(pipe, "naive", cands, q_emb, b, gold))
        for c in configs: out[c].append(kept(pipe, "gcp", cands, q_emb, b, gold, *c))
    return out, chk
def pd(a, b):
    d = [x - y for x, y in zip(a, b)]; return 100 * st.mean(d), 100 * st.stdev(d) / math.sqrt(len(d))
CONF = [("propagated", "0.15", w) for w in WS] + [("retrieval", "0.15", "1.0")]
R = {}
for T in (512, 1024):
    pipe = ResearchPipeline(_cfg_from_dict({**cfg, "seed": 1, "top_k": 25, "context_length": T, "density_floor": 0.0}))
    pipe.index_corpus_from_matrix(meta, embs)
    R[T] = (pipe, *run(explore, pipe, CONF))
chk = R[512][2]
print("embedding attached to candidates:", bool(chk), "| |cos(q,emb)-faiss score| max:", f"{max(chk):.4f}" if chk else "n/a")
print("\nEXPLORE gold-kept % (Δ vs naive), alpha=0.15; w = weight on neighbour aggregate (1.0 = current)")
print(f"{'config':<26}{'T512':>20}{'T1024':>20}")
print(f"{'naive':<26}" + "".join(f"{100*st.mean(R[T][1]['naive']):>20.1f}" for T in (512, 1024)))
for c in CONF:
    row = f"{c[0]+' w='+c[2]:<26}"
    for T in (512, 1024):
        e = R[T][1]; m, se = pd(e[c], e["naive"]); row += f"{100*st.mean(e[c]):>8.1f} {m:+5.1f}±{se:.1f}  "
    print(row)
best = max(CONF[:-1], key=lambda c: sum(st.mean(R[T][1][c]) for T in (512, 1024)))
print(f"\nBest propagated config on explore: w={best[2]}. CONFIRM on untouched queries 600-1000:")
for T in (512, 1024):
    cf, _ = run(confirm, R[T][0], [best, CONF[-1]])
    for c in (best, CONF[-1]):
        m, se = pd(cf[c], cf["naive"]); print(f"  T={T} {c[0]:<10} w={c[2]:<4} naive {100*st.mean(cf['naive']):.1f} gcp {100*st.mean(cf[c]):.1f} Δ {m:+.1f} ± {se:.1f}")
