"""Utility-weight sweep on HotpotQA 600-1000, with and without synthetic duplicates (no LLM). Was: where could GCP help?
 A) IndicQA-Hindi (real data, 500 queries)
 B) HotpotQA queries 600-1000 with SYNTHETIC duplicates injected (top-6 candidates copied at 0.999x score)
 C) Sanity: mix:1.0 + GAT_AGG_WEIGHT=0 (rescaled plain cosine) should reproduce the 'retrieval' row.
Usage: python _redundancy.py"""
import sys, json, os, statistics as st, math, copy
sys.path.insert(0, ".")
from research import datasets as ds
from research.runner import _cfg_from_dict
from research.baseline_pipeline import ResearchPipeline
from research.metrics import _norm_title
from corpus.store import load_all
cfg = json.load(open("research/paper_config.json")); cfg.pop("_note", None)
meta, embs = load_all()
def inject_dups(cands, m=6):
    top = sorted(range(len(cands)), key=lambda i: cands[i]["score"], reverse=True)[:m]
    return cands + [dict(cands[i], score=cands[i]["score"] * 0.999) for i in top]
def dedup(cands, thr=0.95):
    out = []
    for c in sorted(cands, key=lambda c: c["score"], reverse=True):
        e = c["embedding"] / (np.linalg.norm(c["embedding"]) + 1e-9)
        if all(float(e @ (o["embedding"] / (np.linalg.norm(o["embedding"]) + 1e-9))) < thr for o in out): out.append(c)
    return out
import numpy as np
hq = ds.load_queries("hotpotqa", limit=1000)[600:1000]
METHODS = ["naive", "naive+dedup", "dense_rag (MMR)", "gcp rho=1 tau=0.95"]
for dups in (False, True):
    print(f"\n=== HotpotQA 600-1000 {'+ SYNTHETIC duplicates' if dups else '(real)'}: GCP vs fair baselines")
    print(f"{'T':>5} {'method':<22}{'chunks':>7}{'dup%':>6}{'gold-kept%':>11}   Δgold vs naive")
    for T in (512, 1024):
        pipe = ResearchPipeline(_cfg_from_dict({**cfg, "seed": 1, "top_k": 25, "context_length": T, "density_floor": 0.0}))
        pipe.index_corpus_from_matrix(meta, embs)
        res = {m: [] for m in METHODS}
        for q in hq:
            gold = {_norm_title(g) for g in q["gold_sources"]}
            if not gold: continue
            q_emb, cands = pipe.encode_and_retrieve(q["question"], "en", top_k=25)
            if dups: cands = inject_dups(cands)
            b = pipe.compute_token_budget(q["question"])
            for m in METHODS:
                if m == "naive": ev = pipe._run_flat("naive_rag", cands, q_emb, b)[0]
                elif m == "naive+dedup": ev = pipe._run_flat("naive_rag", dedup(cands), q_emb, b)[0]
                elif m.startswith("dense"): ev = pipe._run_flat("dense_rag", cands, q_emb, b)[0]
                else:
                    os.environ.update(IMPORTANCE_MODE="retrieval", GCP_COST_EXP="0.15", GAT_AGG_WEIGHT="1.0", GCP_REDUND="1", GCP_REDUND_TAU="0.95")
                    ev = pipe._run_graph("gcp_graphrag", cands, q_emb, b)[0]
                srcs = {_norm_title(e["source"]) for e in ev}
                res[m].append((len(ev), 1 - len({e["content"] for e in ev}) / max(len(ev), 1), len(gold & srcs) / len(gold)))
        nb = [x[2] for x in res["naive"]]
        for m, v in res.items():
            d = [x[2] - y for x, y in zip(v, nb)]
            dt = "" if m == "naive" else f"{100*st.mean(d):+5.1f} ± {100*st.stdev(d)/math.sqrt(len(d)):.1f}"
            print(f"{T:>5} {m:<22}{st.mean(x[0] for x in v):7.1f}{100*st.mean(x[1] for x in v):6.1f}{100*st.mean(x[2] for x in v):11.1f}   {dt}")
