"""Selection-only inspection (no LLM): how many gold supporting passages does each method keep?
Usage: python _inspect.py [--n 200]"""
import sys, json, os, argparse, statistics as st
sys.path.insert(0, ".")
from research import datasets as ds
from research.runner import _cfg_from_dict
from research.baseline_pipeline import ResearchPipeline
from research.metrics import _norm_title
from corpus.store import load_all
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); a = ap.parse_args()
cfg = json.load(open("research/paper_config.json")); cfg.pop("_note", None)
meta, embs = load_all()
queries = ds.load_queries("hotpotqa", limit=a.n)
print(f"{'T':>5} {'method':<22}{'chunks':>7}{'words':>7}{'gold-kept%':>11}{'both-gold%':>11}{'any-gold%':>10}")
for T in (512, 1024):
    pcfg = _cfg_from_dict({**cfg, "seed": 1, "top_k": 25, "context_length": T, "density_floor": 0.0})
    pipe = ResearchPipeline(pcfg); pipe.index_corpus_from_matrix(meta, embs)
    methods = [("naive", "naive_rag", "propagated", "1.0")] + [(f"gcp raw a={x}", "gcp_graphrag", "retrieval", x) for x in ("1.0", "0.75", "0.5", "0.25", "0.0")] + [("gcp mix0.3 a=0.5", "gcp_graphrag", "mix:0.3", "0.5")]
    stats = {m[0]: [] for m in methods}
    for q in queries:
        gold = {_norm_title(g) for g in q["gold_sources"]}
        if not gold: continue
        q_emb, cands = pipe.encode_and_retrieve(q["question"], "en", top_k=25)
        budget = pipe.compute_token_budget(q["question"])
        for label, b, mode, alpha in methods:
            os.environ['GCP_COST_EXP'] = alpha
            os.environ["IMPORTANCE_MODE"] = mode
            if b == "naive_rag": ev, ts, _ = pipe._run_flat(b, cands, q_emb, budget)
            else:                ev, ts, _ = pipe._run_graph(b, cands, q_emb, budget)
            kept = {_norm_title(e["source"]) for e in ev}
            stats[label].append((len(ev), ts["tokens_used"], len(gold & kept) / len(gold), gold <= kept, bool(gold & kept)))
    for label, *_ in methods:
        s = stats[label]
        print(f"{T:>5} {label:<22}{st.mean(x[0] for x in s):7.1f}{st.mean(x[1] for x in s):7.0f}"
              f"{100*st.mean(x[2] for x in s):11.1f}{100*st.mean(x[3] for x in s):11.1f}{100*st.mean(x[4] for x in s):10.1f}")
