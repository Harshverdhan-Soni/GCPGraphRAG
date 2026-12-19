"""Where could GCP's objective help? (no LLM)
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
CONF = {  # label: (mode, alpha, w)
  "gcp paper-default": ("propagated", "1.0", "1.0"),
  "gcp raw a=1.0":     ("retrieval",  "1.0", "1.0"),
  "gcp raw a=0.15":    ("retrieval",  "0.15", "1.0"),
  "gcp C: mix1 w=0":   ("mix:1.0",    "0.15", "0.0"),
}
def inject_dups(cands, m=6):
    top = sorted(range(len(cands)), key=lambda i: cands[i]["score"], reverse=True)[:m]
    extra = []
    for i in top:
        c = dict(cands[i]); c["score"] = cands[i]["score"] * 0.999; extra.append(c)
    return cands + extra
def evaluate(queries, lang, dups, tag):
    print(f"\n=== {tag}: {len(queries)} queries")
    print(f"{'T':>5} {'method':<20}{'chunks':>7}{'dup%':>6}{'gold-kept%':>11}{'any-gold%':>10}   Δgold vs naive")
    for T in (512, 1024):
        pipe = ResearchPipeline(_cfg_from_dict({**cfg, "seed": 1, "top_k": 25, "context_length": T, "density_floor": 0.0}))
        pipe.index_corpus_from_matrix(meta, embs)
        res = {k: [] for k in ["naive", *CONF]}
        for q in queries:
            gold = {_norm_title(g) for g in q["gold_sources"]}
            if not gold: continue
            q_emb, cands = pipe.encode_and_retrieve(q["question"], lang, top_k=25)
            if dups: cands = inject_dups(cands)
            b = pipe.compute_token_budget(q["question"])
            for k in res:
                if k == "naive":
                    os.environ["IMPORTANCE_MODE"] = "propagated"; ev = pipe._run_flat("naive_rag", cands, q_emb, b)[0]
                else:
                    mode, a, w = CONF[k]; os.environ.update(IMPORTANCE_MODE=mode, GCP_COST_EXP=a, GAT_AGG_WEIGHT=w)
                    ev = pipe._run_graph("gcp_graphrag", cands, q_emb, b)[0]
                srcs = {_norm_title(e["source"]) for e in ev}
                uniq = len({e["content"] for e in ev})
                res[k].append((len(ev), 1 - uniq / max(len(ev), 1), len(gold & srcs) / len(gold), bool(gold & srcs)))
        base = [x[2] for x in res["naive"]]
        for k, v in res.items():
            d = [x[2] - y for x, y in zip(v, base)]
            dtxt = "" if k == "naive" else f"{100*st.mean(d):+5.1f} ± {100*st.stdev(d)/math.sqrt(len(d)):.1f}"
            print(f"{T:>5} {k:<20}{st.mean(x[0] for x in v):7.1f}{100*st.mean(x[1] for x in v):6.1f}"
                  f"{100*st.mean(x[2] for x in v):11.1f}{100*st.mean(x[3] for x in v):10.1f}   {dtxt}")
evaluate(ds.load_queries("indicqa", lang="hi"), "hi", False, "A) IndicQA-Hindi (real)")
hq = ds.load_queries("hotpotqa", limit=1000)[600:1000]
evaluate(hq, "en", False, "B0) HotpotQA 600-1000 (no duplicates, reference)")
evaluate(hq, "en", True,  "B1) HotpotQA 600-1000 + SYNTHETIC duplicates (stress test, favourable to diversity by construction)")
