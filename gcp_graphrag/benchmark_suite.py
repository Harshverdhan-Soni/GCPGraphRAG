"""
GCP-GraphRAG Benchmark Suite v2
================================
Runs 7 RAG benchmarks using models CURRENTLY selected in the server config.
Uses ground-truth QA pairs from the benchmark corpus for accurate scoring.

Run:
    python benchmark_suite.py                          # all tests
    python benchmark_suite.py --test fever --verbose
    python benchmark_suite.py --test all --save
"""

import os, sys, json, time, re, argparse, requests
from pathlib import Path
from datetime import datetime
from collections import Counter

BASE_URL    = os.getenv("GCP_API_URL", "http://localhost:8000")
RESULTS_DIR = Path("benchmark_results")
QA_FILE     = Path("corpus/files/benchmark_corpus/benchmark_qa_pairs.json")
FEVER_FILE  = Path("corpus/files/benchmark_corpus/fever_claims.json")

G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"; C = "\033[96m"
B = "\033[1m";  E = "\033[0m"
ok   = lambda s: f"{G}✓{E} {s}"
fail = lambda s: f"{R}✗{E} {s}"
info = lambda s: f"{C}→{E} {s}"
head = lambda s: f"\n{B}{C}{'═'*62}\n  {s}\n{'═'*62}{E}"

# ── Fetch active model config from server ─────────────────────────────────────
def get_active_config() -> dict:
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        health = r.json()
        cfg = health.get("config", {})
        return {
            "embedding_model": cfg.get("embedding_model", "bge-m3"),
            "generator_model": cfg.get("generator_model", "mistral"),
            "context_length":  cfg.get("context_length",  4096),
            "device":          cfg.get("device",          "cuda"),
            "top_k":           cfg.get("top_k",           8),
            "corpus_size":     health.get("corpus_size",  0),
        }
    except Exception:
        return {"embedding_model":"unknown","generator_model":"unknown",
                "context_length":4096,"device":"cpu","top_k":8,"corpus_size":0}

# ── Query pipeline ─────────────────────────────────────────────────────────────
def query(q: str, cfg: dict, lang: str = "en", timeout: int = 120) -> dict:
    payload = {
        "query": q, "lang": lang,
        "config": {
            "relevance_weight":  0.55,
            "coherence_weight":  0.30,
            "provenance_weight": 0.15,
            "top_k":             cfg.get("top_k", 8),
            "context_length":    cfg.get("context_length", 4096),
            "embedding_model":   cfg.get("embedding_model", "bge-m3"),
            "generator_model":   cfg.get("generator_model", "mistral"),
            "device":            cfg.get("device", "cuda"),
            "edge_threshold":    0.35,
            "num_gat_layers":    2,
        }
    }
    try:
        res = requests.post(f"{BASE_URL}/run/stream", json=payload,
                            stream=True, timeout=timeout)
        for line in res.iter_lines():
            if not line: continue
            text = line.decode("utf-8")
            if text.startswith("data:"): text = text[5:].strip()
            try:
                msg = json.loads(text)
                if msg.get("stage") == "done":
                    result = msg.get("message")
                    if isinstance(result, str): result = json.loads(result)
                    return result or {"error": "empty result"}
                if msg.get("stage") == "error":
                    return {"error": msg.get("message","pipeline error")}
            except Exception: pass
        return {"error": "stream ended without result"}
    except Exception as e:
        return {"error": str(e)}

# ── Metrics ──────────────────────────────────────────────────────────────────
def norm(t): return re.sub(r"\s+"," ", re.sub(r"[^\w\s]","",str(t).lower())).strip()

def f1(pred, gold):
    p,g = norm(pred).split(), norm(gold).split()
    c = Counter(p) & Counter(g); n = sum(c.values())
    if n==0: return 0.0
    pr = n/len(p) if p else 0; rc = n/len(g) if g else 0
    return 2*pr*rc/(pr+rc) if pr+rc else 0.0

def contains(pred, gold): return norm(gold) in norm(pred)

def ctx_rel(evidence, query_text):
    if not evidence: return 0.0
    q = set(norm(query_text).split())
    scores = []
    for e in evidence:
        et = set(norm(e.get("content","")).split())
        scores.append(len(q&et)/max(len(q),1))
    return sum(scores)/len(scores) if scores else 0.0

STOPWORDS = {"the","a","an","is","are","was","were","of","in","to","and",
             "or","not","it","this","that","be","for","on","with","as","at","by","from"}

def faithfulness(response, ev_texts):
    r = set(norm(response).split()) - STOPWORDS
    ev = set()
    for t in ev_texts: ev.update(norm(t).split())
    if not r: return 1.0
    return len(r & ev) / len(r)

# ── Load QA pairs ──────────────────────────────────────────────────────────────
def load_qa(lang_filter=None, type_filter=None):
    if not QA_FILE.exists():
        return []
    qa = json.loads(QA_FILE.read_text(encoding="utf-8"))
    if lang_filter: qa = [q for q in qa if q.get("lang") == lang_filter]
    if type_filter: qa = [q for q in qa if q.get("type") == type_filter]
    return qa

def load_fever():
    if not FEVER_FILE.exists():
        return []
    return json.loads(FEVER_FILE.read_text(encoding="utf-8"))

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 1 — NIAH
# ══════════════════════════════════════════════════════════════════════════════
def run_niah(cfg, verbose):
    print(head("1 / 7  —  Needle in a Haystack (NIAH)"))
    print(info("Finds specific facts buried in large corpus"))

    qa = load_qa() or [
        {"question":"What weight of drone requires Remote ID in India?",
         "answer":"250 grams","difficulty":"easy","lang":"en"},
        {"question":"Where is CDAC CINE located?",
         "answer":"Guwahati","difficulty":"easy","lang":"en"},
        {"question":"What is the penalty for flying in a no-fly zone?",
         "answer":"confiscation","difficulty":"medium","lang":"en"},
        {"question":"What does UAOP stand for?",
         "answer":"Unmanned Aircraft Operator Permit","difficulty":"medium","lang":"en"},
        {"question":"What percentage of sepsis cases can AI predict early?",
         "answer":"70%","difficulty":"hard","lang":"en"},
    ]

    by_diff = {"easy":[],"medium":[],"hard":[]}
    logs = []
    for item in qa[:10]:  # cap at 10
        t0 = time.time()
        r  = query(item["question"], cfg, lang=item.get("lang","en"))
        lat = time.time()-t0
        resp = (r.get("response","") if r else "").strip()
        ev   = r.get("pruned_evidence",[]) if r else []
        found = contains(resp, item["answer"])
        f1s   = f1(resp, item["answer"])
        diff  = item.get("difficulty","medium")
        by_diff.setdefault(diff,[]).append(1.0 if found else 0.0)
        status = ok(f"Found '{item['answer']}'") if found else fail(f"Missed '{item['answer']}'")
        print(f"  [{diff:6}] {status}")
        if verbose:
            print(f"    F1={f1s:.3f} | Ctx={ctx_rel(ev,item['question']):.3f} | {lat:.1f}s")
            print(f"    {resp[:100]}...")
        logs.append({"q":item["question"],"answer":item["answer"],"found":found,
                     "f1":f1s,"latency":lat,"diff":diff})

    acc = {d: sum(v)/len(v) if v else 0 for d,v in by_diff.items()}
    overall = sum(sum(v) for v in by_diff.values()) / max(sum(len(v) for v in by_diff.values()),1)
    print(f"\n  Overall: {overall*100:.1f}%  Easy:{acc.get('easy',0)*100:.0f}%  "
          f"Medium:{acc.get('medium',0)*100:.0f}%  Hard:{acc.get('hard',0)*100:.0f}%")
    return {"benchmark":"NIAH","overall_accuracy":overall,**{f"{d}_accuracy":v for d,v in acc.items()},"cases":logs}

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 2 — BeIR
# ══════════════════════════════════════════════════════════════════════════════
def run_beir(cfg, verbose):
    print(head("2 / 7  —  BeIR: Zero-shot Domain Retrieval"))
    print(info("Keyword hit rate across 5 retrieval task types"))

    tests = [
        ("What are drone regulations in India?",        ["drone","DGCA","regulation","UAV"],   "fact_retrieval"),
        ("Who works at CDAC CINE Guwahati?",            ["CDAC","Harshverdhan","Technical"],    "entity_lookup"),
        ("Explain machine learning types",              ["supervised","unsupervised","reinforcement"],"document_retrieval"),
        ("What biometric technologies does CDAC use?", ["biometric","fingerprint","Aadhaar"],   "domain_specific"),
        ("What AI tools help nurses in clinical care?", ["AI","nurse","clinical","diagnostic"],  "medical_qa"),
    ]
    scores = []; logs = []
    for q, kws, task in tests:
        t0 = time.time()
        r  = query(q, cfg); lat = time.time()-t0
        ev = r.get("pruned_evidence",[]) if r else []
        ev_text = " ".join(e.get("content","") for e in ev).lower()
        hits = sum(1 for k in kws if k.lower() in ev_text)
        prec = hits/len(kws); scores.append(prec)
        status = ok(f"{hits}/{len(kws)} keywords") if prec>=0.5 else fail(f"{hits}/{len(kws)} keywords")
        print(f"  [{task:20}] {status}")
        if verbose: print(f"    Ctx-Rel={ctx_rel(ev,q):.3f} | {lat:.1f}s")
        logs.append({"query":q,"task":task,"precision":prec,"latency":lat})

    avg = sum(scores)/max(len(scores),1)
    print(f"\n  Avg Retrieval Precision: {avg*100:.1f}%")
    return {"benchmark":"BeIR","avg_retrieval_precision":avg,"cases":logs}

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 3 — FRAMES
# ══════════════════════════════════════════════════════════════════════════════
def run_frames(cfg, verbose):
    print(head("3 / 7  —  FRAMES: Multi-hop Factual Reasoning"))
    print(info("Integrates facts from 2+ documents to answer"))

    qa = load_qa(type_filter="multi_fact") or []
    tests = [
        {"q":"What drone weight threshold triggers Remote ID AND what platform handles registration?",
         "facts":["250","Digital Sky"],"hops":2},
        {"q":"What is CDAC CINE's location and which department does Harshverdhan Soni work in?",
         "facts":["Guwahati","Quantum"],"hops":2},
        {"q":"How does GAT work in GCP-GraphRAG and what problem does it solve?",
         "facts":["attention","evidence","importance","pruning"],"hops":3},
    ]
    # Merge QA multi_fact items
    for item in qa[:3]:
        tests.append({"q":item["question"],"facts":item["answer"].split(". "),"hops":2})

    scores = []; logs = []
    for t in tests[:6]:
        t0 = time.time()
        r  = query(t["q"], cfg); lat = time.time()-t0
        resp = (r.get("response","") if r else "").strip()
        ev   = r.get("pruned_evidence",[]) if r else []
        found = [f for f in t["facts"] if f.lower() in resp.lower()]
        prec  = len(found)/max(len(t["facts"]),1); scores.append(prec)
        faith = faithfulness(resp,[e.get("content","") for e in ev])
        status = ok(f"{len(found)}/{len(t['facts'])} facts") if prec>=0.5 else fail(f"{len(found)}/{len(t['facts'])}")
        print(f"  [hops={t['hops']}] {status}")
        if verbose: print(f"    Faith={faith:.3f} | {lat:.1f}s | {resp[:100]}...")
        logs.append({"query":t["q"],"hops":t["hops"],"prec":prec,"faith":faith,"latency":lat})

    avg = sum(scores)/max(len(scores),1)
    print(f"\n  Avg Multi-hop Precision: {avg*100:.1f}%")
    return {"benchmark":"FRAMES","avg_multihop_precision":avg,"cases":logs}

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 4 — RAGTruth
# ══════════════════════════════════════════════════════════════════════════════
def run_ragtruth(cfg, verbose):
    print(head("4 / 7  —  RAGTruth: Hallucination Detection"))
    print(info("Faithfulness score — lower hallucination = better"))

    tests = [
        {"q":"What are the exact drone weight categories in India?",
         "traps":["10kg","50kg","blue card","annual fee"],
         "grounded":["micro","250","small","medium","large"]},
        {"q":"What does AI help nurses detect early?",
         "traps":["surgery robot","FDA approved","clinical trial 2022"],
         "grounded":["sepsis","patient","diagnostic","AI"]},
        {"q":"What quantum research does CDAC CINE do?",
         "traps":["quantum phone","quantum internet","space station"],
         "grounded":["Quantum","algorithm","computing","cryptography"]},
        {"q":"Explain how GAT assigns importance in GCP-GraphRAG",
         "traps":["random forest","SQL database","blockchain"],
         "grounded":["attention","graph","node","importance","evidence"]},
    ]
    faith_scores = []; logs = []
    for t in tests:
        t0 = time.time()
        r  = query(t["q"], cfg); lat = time.time()-t0
        resp = (r.get("response","") if r else "").strip()
        ev   = r.get("pruned_evidence",[]) if r else []
        ev_texts = [e.get("content","") for e in ev]
        faith = faithfulness(resp, ev_texts)
        traps = [x for x in t["traps"] if x.lower() in resp.lower()]
        faith_scores.append(faith)
        status = ok(f"Faithful {faith*100:.0f}%") if faith>=0.5 else fail(f"Hallucinating {(1-faith)*100:.0f}%")
        print(f"  {status} | traps triggered: {len(traps)}/{len(t['traps'])}")
        if verbose: print(f"    {lat:.1f}s | {resp[:100]}...")
        logs.append({"query":t["q"],"faithfulness":faith,"traps":traps,"latency":lat})

    avg_f = sum(faith_scores)/max(len(faith_scores),1)
    print(f"\n  Avg Faithfulness: {avg_f*100:.1f}%  |  Avg Hallucination: {(1-avg_f)*100:.1f}%")
    return {"benchmark":"RAGTruth","avg_faithfulness":avg_f,"avg_hallucination":1-avg_f,"cases":logs}

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 5 — RULER
# ══════════════════════════════════════════════════════════════════════════════
def run_ruler(cfg, verbose):
    print(head("5 / 7  —  RULER: Multi-needle Retrieval"))
    print(info("Recall of multiple facts from a single query"))

    high_k_cfg = {**cfg, "top_k": min(cfg.get("top_k",8)+4, 15),
                  "context_length": min(cfg.get("context_length",4096)*2, 8192)}
    tests = [
        {"q":"List all drone weight categories and their ranges in India",
         "needles":["nano","250","micro","2 kg","small","25","medium","150","large"],"task":"aggregation"},
        {"q":"What are CDAC CINE research areas and their applications?",
         "needles":["Quantum","AI","Biometric","IoT","HPC"],"task":"multi_retrieval"},
        {"q":"What are all the no-fly zone distances from airports and borders?",
         "needles":["5 km","3 km","25 km"],"task":"numerical_aggregation"},
    ]
    scores = []; logs = []
    for t in tests:
        t0 = time.time()
        r  = query(t["q"], high_k_cfg); lat = time.time()-t0
        resp = (r.get("response","") if r else "").strip()
        ev   = r.get("pruned_evidence",[]) if r else []
        found = [n for n in t["needles"] if n.lower() in resp.lower()]
        recall = len(found)/max(len(t["needles"]),1); scores.append(recall)
        status = ok(f"{len(found)}/{len(t['needles'])} needles") if recall>=0.5 else fail(f"{len(found)}/{len(t['needles'])}")
        print(f"  [{t['task']:22}] {status}")
        if verbose: print(f"    Ctx={ctx_rel(ev,t['q']):.3f} | {lat:.1f}s")
        logs.append({"query":t["q"],"task":t["task"],"recall":recall,"latency":lat})

    avg = sum(scores)/max(len(scores),1)
    print(f"\n  Avg Multi-needle Recall: {avg*100:.1f}%")
    return {"benchmark":"RULER","avg_recall":avg,"cases":logs}

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 6 — MMNeedle
# ══════════════════════════════════════════════════════════════════════════════
def run_mmneedle(cfg, verbose):
    print(head("6 / 7  —  MMNeedle: Multimodal Retrieval"))
    print(info("Retrieves image OCR facts via text queries"))

    tests = [
        {"q":"What organisation's name appears on the visiting card?",
         "expected":["CDAC","Centre"],"modality":"image"},
        {"q":"What technology domain is listed on the visiting card?",
         "expected":["Quantum","AI"],"modality":"image"},
        {"q":"What contact information is on the front of the visiting card?",
         "expected":["6000398339","harshverdhans","cdac.in"],"modality":"image"},
    ]
    scores = []; logs = []
    for t in tests:
        t0 = time.time()
        r  = query(t["q"], cfg); lat = time.time()-t0
        resp = (r.get("response","") if r else "").strip()
        ev   = r.get("pruned_evidence",[]) if r else []
        mm_ev = [e for e in ev if e.get("modality")=="image" or "IMAGE:" in e.get("content","")]
        found = [f for f in t["expected"] if f.lower() in resp.lower()]
        prec  = len(found)/max(len(t["expected"]),1); scores.append(prec)
        status = ok(f"{len(found)}/{len(t['expected'])} | mm_chunks={len(mm_ev)}") \
                 if prec>0 else fail("No multimodal facts found")
        print(f"  [{t['modality']:8}] {status}")
        if verbose: print(f"    {lat:.1f}s | {resp[:100]}...")
        logs.append({"query":t["q"],"prec":prec,"mm_chunks":len(mm_ev),"latency":lat})

    avg = sum(scores)/max(len(scores),1)
    print(f"\n  Avg Multimodal Precision: {avg*100:.1f}%")
    if avg == 0:
        print(f"  {Y}Tip: Upload visiting card images via Corpus Manager for better scores{E}")
    return {"benchmark":"MMNeedle","avg_mm_precision":avg,"cases":logs}

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 7 — FEVER
# ══════════════════════════════════════════════════════════════════════════════
def run_fever(cfg, verbose):
    print(head("7 / 7  —  FEVER: Fact Extraction and Verification"))
    print(info("Correctly labels claims as SUPPORTED / REFUTED"))

    claims = load_fever() or [
        {"claim":"Drones below 250g require Remote ID in India","label":"REFUTED"},
        {"claim":"UAOP is required for all commercial drone operations","label":"SUPPORTED"},
        {"claim":"Agricultural drones can fly in Green Zones without permission","label":"SUPPORTED"},
        {"claim":"CDAC CINE is located in Mumbai","label":"REFUTED"},
        {"claim":"The minimum age for commercial drone pilots is 18 years","label":"SUPPORTED"},
        {"claim":"AI can predict sepsis 12 hours before clinical signs","label":"SUPPORTED"},
        {"claim":"GAT stands for Graph Attention Network","label":"SUPPORTED"},
        {"claim":"BGE-M3 produces 512-dimensional embeddings","label":"REFUTED"},
    ]

    correct = 0; logs = []
    sup_words = {"yes","true","correct","supported","confirmed","indeed","does","accurate"}
    ref_words = {"no","false","incorrect","refuted","not","wrong","cannot","opposite","below"}

    for item in claims:
        q = f"True or false: {item['claim']}. What does the evidence say?"
        t0 = time.time()
        r  = query(q, cfg); lat = time.time()-t0
        resp = (r.get("response","") if r else "").lower()
        ev   = r.get("pruned_evidence",[]) if r else []

        sc = sum(1 for w in sup_words if w in resp)
        rc = sum(1 for w in ref_words if w in resp)
        pred = "SUPPORTED" if sc>rc else "REFUTED" if rc>sc else "NEI"
        is_correct = pred == item["label"]
        if is_correct: correct += 1

        faith = faithfulness(resp,[e.get("content","") for e in ev])
        status = ok(f"Correct ({pred})") if is_correct else fail(f"Wrong: pred={pred} true={item['label']}")
        print(f"  [{item['label']:9}] {status}")
        if verbose: print(f"    Faith={faith:.3f} | {lat:.1f}s | {resp[:80]}...")
        logs.append({"claim":item["claim"],"true":item["label"],"pred":pred,
                     "correct":is_correct,"faith":faith,"latency":lat})

    acc = correct/len(claims)
    print(f"\n  Fact Verification Accuracy: {acc*100:.1f}% ({correct}/{len(claims)})")
    return {"benchmark":"FEVER","accuracy":acc,"correct":correct,"total":len(claims),"cases":logs}

# ══════════════════════════════════════════════════════════════════════════════
# GCP-Specific metrics
# ══════════════════════════════════════════════════════════════════════════════
def run_gcp(cfg, verbose):
    print(head("GCP-GraphRAG Specific Metrics"))
    print(info("Token reduction, budget adherence, graph density"))

    queries = [
        "What are drone regulations in India?",
        "Explain machine learning and its types",
        "What does CDAC CINE research?",
    ]
    stats = {"budget_adherence":[],"context_reduction":[],"graph_density":[]}
    for q in queries:
        r = query(q, cfg)
        if not r or "error" in r: continue
        ts = r.get("token_stats",{}); gs = r.get("graph_stats",{})
        b = ts.get("token_budget",1); u = ts.get("tokens_used",0)
        stats["budget_adherence"].append(min(u/b,1) if b else 0)
        stats["context_reduction"].append(ts.get("reduction_ratio",0))
        stats["graph_density"].append(gs.get("density",0))
        if verbose:
            print(f"  {q[:50]}...")
            print(f"    Budget={b} Used={u} Reduction={ts.get('reduction_ratio',0)*100:.1f}% Density={gs.get('density',0):.3f}")

    avgs = {k: sum(v)/len(v) if v else 0 for k,v in stats.items()}
    print(f"  Budget adherence: {avgs['budget_adherence']*100:.1f}%  "
          f"Context reduction: {avgs['context_reduction']*100:.1f}%  "
          f"Graph density: {avgs['graph_density']:.3f}")
    return {"benchmark":"GCP_Metrics",**{f"avg_{k}":v for k,v in avgs.items()}}

# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
def print_summary(all_results, cfg, elapsed):
    print(head("BENCHMARK SUMMARY"))
    print(f"  Embedding : {B}{cfg['embedding_model']}{E}  |  "
          f"Generator : {B}{cfg['generator_model']}{E}  |  "
          f"Device : {B}{cfg['device']}{E}  |  "
          f"Corpus : {B}{cfg['corpus_size']} docs{E}\n")

    metric_map = {
        "NIAH":       ("Needle Accuracy",        "overall_accuracy"),
        "BeIR":       ("Retrieval Precision",    "avg_retrieval_precision"),
        "FRAMES":     ("Multi-hop Precision",    "avg_multihop_precision"),
        "RAGTruth":   ("Faithfulness",           "avg_faithfulness"),
        "RULER":      ("Multi-needle Recall",    "avg_recall"),
        "MMNeedle":   ("Multimodal Precision",   "avg_mm_precision"),
        "FEVER":      ("Fact Verif. Accuracy",   "accuracy"),
        "GCP_Metrics":("Context Reduction",      "avg_context_reduction"),
    }
    scores = []
    for r in all_results:
        bm = r.get("benchmark","?")
        name, key = metric_map.get(bm, ("Score","score"))
        val = r.get(key, 0.0)
        scores.append(val)
        bl = int(val*28); color = G if val>=0.7 else Y if val>=0.4 else R
        bar = "█"*bl + "░"*(28-bl)
        print(f"  {bm:12} {name:24} {color}{bar}{E} {val*100:5.1f}%")

    overall = sum(scores)/max(len(scores),1)
    bl = int(overall*28); color = G if overall>=0.7 else Y if overall>=0.4 else R
    print(f"  {'─'*68}")
    print(f"  {'OVERALL':12} {'Composite Score':24} {color}{'█'*bl}{'░'*(28-bl)}{E} {overall*100:5.1f}%")
    grade = "A+" if overall>=0.9 else "A" if overall>=0.8 else "B" if overall>=0.7 else "C" if overall>=0.6 else "D" if overall>=0.4 else "F"
    print(f"\n  {B}Grade: {grade}  |  Score: {overall*100:.1f}%  |  Time: {elapsed:.0f}s{E}")
    return overall

# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="GCP-GraphRAG Benchmark Suite v2")
    ap.add_argument("--test", default="all",
        choices=["all","niah","beir","frames","ragtruth","ruler","mmneedle","fever","gcp"])
    ap.add_argument("--verbose","-v", action="store_true")
    ap.add_argument("--save","-s",    action="store_true", help="Save JSON results")
    ap.add_argument("--api-url",      default="http://localhost:8000")
    args = ap.parse_args()

    global BASE_URL; BASE_URL = args.api_url

    # Check server
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        cfg = get_active_config()
        print(f"\n{ok('Server online')} | Corpus: {cfg['corpus_size']} docs")
        print(f"  Model stack: {B}{cfg['embedding_model']}{E} + {B}{cfg['generator_model']}{E} on {B}{cfg['device']}{E}")
        if cfg["corpus_size"] < 20:
            print(f"\n  {Y}Warning: Only {cfg['corpus_size']} docs. Run build_test_corpus.py first for best results.{E}")
    except Exception as e:
        print(f"{fail('Server not reachable:')} {e}"); sys.exit(1)

    BENCHMARKS = {
        "niah": run_niah, "beir": run_beir, "frames": run_frames,
        "ragtruth": run_ragtruth, "ruler": run_ruler,
        "mmneedle": run_mmneedle, "fever": run_fever, "gcp": run_gcp,
    }
    to_run = list(BENCHMARKS.keys()) if args.test=="all" else [args.test]

    all_results = []; t0 = time.time()
    for name in to_run:
        res = BENCHMARKS[name](cfg, args.verbose)
        all_results.append(res)

    elapsed = time.time()-t0
    overall = print_summary(all_results, cfg, elapsed)

    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = RESULTS_DIR / f"bench_{cfg['embedding_model'].replace('/','_')}_{cfg['generator_model']}_{ts}.json"
        out.write_text(json.dumps({
            "timestamp": ts, "config": cfg,
            "benchmarks": to_run, "elapsed_s": elapsed,
            "overall_score": overall, "results": all_results,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n  {ok('Saved:')} {out}")

if __name__ == "__main__":
    main()
