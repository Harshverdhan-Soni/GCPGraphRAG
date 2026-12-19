import sys, json
sys.path.insert(0, ".")
from research import datasets as ds
from research.runner import _cfg_from_dict
from research.baseline_pipeline import ResearchPipeline
from corpus.store import load_all

cfg = json.load(open("research/paper_config.json")); cfg.pop("_note", None)
pcfg = _cfg_from_dict({**cfg, "seed": 1})
meta, embs = load_all()
pipe = ResearchPipeline(pcfg)
pipe.index_corpus_from_matrix(meta, embs)
print(f"config: top_k={pcfg.retrieval.top_k} eps={pcfg.gcp.density_floor} ctx={pcfg.model.context_length}\n")
for q in ds.load_queries("hotpotqa", limit=5):
    q_emb, cands = pipe.encode_and_retrieve(q["question"], "en", top_k=pcfg.retrieval.top_k)
    budget = pipe.compute_token_budget(q["question"])
    r = pipe.run_baseline("gcp_graphrag", q["question"], q_emb, cands, lang="en", token_budget=budget)
    print("="*78)
    print("Q   :", q["question"])
    print("GOLD:", q["gold_answer"], "| gold sources:", q["gold_sources"])
    print("PRED:", repr(r["response"][:400]))
    ev = r["pruned_evidence"]
    print(f"KEPT: {len(ev)}/{len(cands)} chunks, tokens {r['token_stats'].get('tokens_used')}/{budget}")
    for e in ev:
        print("   -", e["source"], "|", e["content"][:90].replace("\n", " "))
