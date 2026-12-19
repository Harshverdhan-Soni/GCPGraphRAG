import sys, json
sys.path.insert(0, ".")
from research import datasets as ds
from research.runner import _cfg_from_dict
from research.baseline_pipeline import ResearchPipeline
from corpus.store import load_all
import generation.generator as G
cls = G.MultilingualGenerator
orig = cls._clean_response
def spy(self, text, lang):
    print("RAW OUTPUT:", repr(text[:300]))
    return orig(self, text, lang)
cls._clean_response = spy
cfg = json.load(open("research/paper_config.json")); cfg.pop("_note", None)
pipe = ResearchPipeline(_cfg_from_dict({**cfg, "seed": 1}))
meta, embs = load_all(); pipe.index_corpus_from_matrix(meta, embs)
qs = ds.load_queries("hotpotqa", limit=5)
for q in (qs[1], qs[4]):
    q_emb, cands = pipe.encode_and_retrieve(q["question"], "en", top_k=8)
    b = pipe.compute_token_budget(q["question"])
    r = pipe.run_baseline("gcp_graphrag", q["question"], q_emb, cands, lang="en", token_budget=b)
    print("Q:", q["question"][:70], "| FINAL:", repr(r["response"]))
    ctx = pipe.generator._linearise(r["pruned_evidence"], 800)
    print("CONTEXT HEAD:", repr(ctx[:200]), "...  TAIL:", repr(ctx[-120:]))
