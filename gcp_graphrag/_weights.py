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
WSETS = {  # label: (relevance, coherence, provenance, diversity) -- each sums to 1
  "default .4/.3/.2/.1": (0.4, 0.3, 0.2, 0.1),
  "no coherence":        (0.6, 0.0, 0.2, 0.2),
  "diversity-heavy":     (0.5, 0.0, 0.1, 0.4),
  "relevance+div":       (0.7, 0.0, 0.0, 0.3),
  "relevance only":      (1.0, 0.0, 0.0, 0.0),
}
def inject_dups(cands, m=6):
    top = sorted(range(len(cands)), key=lambda i: cands[i]["score"], reverse=True)[:m]
    return cands + [dict(cands[i], score=cands[i]["score"] * 0.999) for i in top]
hq = ds.load_queries("hotpotqa", limit=1000)[600:1000]
os.environ.update(IMPORTANCE_MODE="retrieval", GCP_COST_EXP="0.15", GAT_AGG_WEIGHT="1.0")
for dups in (False, True):
    print(f"\n=== HotpotQA 600-1000 {'+ SYNTHETIC duplicates' if dups else '(real)'}; GCP = rescaled retrieval, alpha=0.15")
    print(f"{'T':>5} {'weights':<22}{'chunks':>7}{'dup%':>6}{'gold-kept%':>11}   Δgold vs naive")
    for T in (512, 1024):
        base = {**cfg, "seed": 1, "top_k": 25, "context_length": T, "density_floor": 0.0}
        pipes = {}
        for lab, (r, c, p, d) in [("naive", (0.4, 0.3, 0.2, 0.1))] + list(WSETS.items()):
            pipes[lab] = ResearchPipeline(_cfg_from_dict({**base, "relevance_weight": r, "coherence_weight": c, "provenance_weight": p, "diversity_weight": d}))
            pipes[lab].index_corpus_from_matrix(meta, embs)
        res = {k: [] for k in pipes}
        for q in hq:
            gold = {_norm_title(g) for g in q["gold_sources"]}
            if not gold: continue
            q_emb, cands = pipes["naive"].encode_and_retrieve(q["question"], "en", top_k=25)
            if dups: cands = inject_dups(cands)
            b = pipes["naive"].compute_token_budget(q["question"])
            for k, pp in pipes.items():
                ev = pp._run_flat("naive_rag", cands, q_emb, b)[0] if k == "naive" else pp._run_graph("gcp_graphrag", cands, q_emb, b)[0]
                srcs = {_norm_title(e["source"]) for e in ev}
                res[k].append((len(ev), 1 - len({e["content"] for e in ev}) / max(len(ev), 1), len(gold & srcs) / len(gold)))
        nb = [x[2] for x in res["naive"]]
        for k, v in res.items():
            d = [x[2] - y for x, y in zip(v, nb)]
            dt = "" if k == "naive" else f"{100*st.mean(d):+5.1f} ± {100*st.stdev(d)/math.sqrt(len(d)):.1f}"
            print(f"{T:>5} {k:<22}{st.mean(x[0] for x in v):7.1f}{100*st.mean(x[1] for x in v):6.1f}{100*st.mean(x[2] for x in v):11.1f}   {dt}")
