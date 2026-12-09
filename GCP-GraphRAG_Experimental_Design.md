# GCP-GraphRAG — Experimental Design for TKDE Extension

**Purpose:** Turn the GCON conference paper's proposed evaluation framework (Section VI) into an actual, reproducible experiment section for the TKDE submission.

**Status of inputs:** The conference paper itself contains no reported dataset, no baseline numbers, and no ablations — Section VI is a *plan*, and Section VII explicitly defers empirical validation to future work. The numbers in the business-briefing guide (F1 68.1, ROUGE-L 63.4, Recall@5 75.2, 31% context reduction) are attributed there to "the GCP-GraphRAG research evaluation (lab validation, TRL-4)" — confirm with your backend logs/scripts whether these came from a real run with a documented dataset/split before reusing them in the paper. If they did, this document tells you how to make that run reproducible and citable; if they didn't, treat this as the plan to generate real ones.

---

## 1. Research Questions to Answer Empirically

| RQ | Question | Why TKDE cares |
|----|----------|-----------------|
| RQ1 | Does GCP pruning improve F1/ROUGE-L over flat RAG and un-pruned GraphRAG at the *same* token budget? | This is the core claim of the paper — must be shown, not asserted |
| RQ2 | How much does context/token reduction trade off against answer quality, across budget levels? | Reviewers will ask "what if you just used a smaller Top-K instead of GCP?" |
| RQ3 | Does the GAT relevance propagation add value over raw cosine similarity ranking (ablate it out)? | Isolates the graph's actual contribution vs. just "using a graph" |
| RQ4 | How do the α (relevance) / β (coherence) / γ (provenance) weights affect performance — is there a stable operating region? | Turns three tunable knobs into a defensible sensitivity analysis |
| RQ5 | Does performance hold across languages (not just English), and across modalities (not just text)? | This is your headline differentiator — must be demonstrated, not just claimed |
| RQ6 | How does the greedy O(\|V\|log\|V\|) pruning solver compare to an exact/near-exact solver on smaller graphs, in both quality and runtime? | Justifies the approximation choice with evidence, not just complexity argument |

---

## 2. Datasets

Pick datasets that let you test multilingual, multimodal, and multi-hop claims separately — don't rely on one dataset to prove everything.

| Dataset | Tests | Notes |
|---|---|---|
| **HotpotQA** or **MuSiQue** | Multi-hop reasoning (RQ1, RQ3) | English-only; use as the primary quantitative baseline since most competing papers (GraphRAG, GRAPE) report on these — enables direct comparison |
| **XQuAD** or **IndicQA** | Multilingual retrieval/generation (RQ5) | IndicQA is closer to your stated audience (Hindi, Bengali, Tamil, Telugu — matches your platform's supported languages) |
| **DocVQA** or a small self-constructed multimodal set | Multimodal/cross-modal claims (RQ5) | If DocVQA licensing/scope doesn't fit, a small in-house corpus (scanned circulars + OCR + a few audio clips, similar to your platform demo) is defensible for TKDE *if* you're explicit it's a constructed evaluation set, not a public benchmark — disclose construction methodology |
| **A held-out slice of your own government/agriculture corpus** | Real-world grounding, ties back to your sector claims | Strengthens the "deployed for India" narrative but must not include sensitive/PII data — synthetic or public-domain circulars only |

**Practical sizing:** for a TRL-4 lab validation, you don't need web-scale corpora. A few hundred to low-thousands of QA pairs per dataset, evaluated properly with confidence intervals, is more convincing to TKDE reviewers than a huge but noisy run.

---

## 3. Baselines to Actually Implement (not just cite)

Table I in your conference paper is qualitative (Yes/No/Limited). TKDE will expect at least 3–4 of these run *quantitatively* on the same data/splits:

1. **Naive RAG** — dense retrieval (Sentence-Transformers or DPR) + flat Top-K, no graph. (You likely already have this — it's your "stub"/baseline pipeline.)
2. **Dense RAG (ColBERT-style)** — stronger retriever, still flat.
3. **Vanilla GraphRAG** — your own graph construction + GAT, but *without* GCP pruning (just Top-K nodes by importance score). This isolates the pruning contribution specifically (RQ1, RQ3).
4. **GCP-GraphRAG (proposed)** — full pipeline.
5. *(Optional, strengthens the paper a lot)* One external baseline reimplementation — even a simplified MMGraphRAG or GRAPE-style pipeline — if time allows. Even a partial/simplified version, clearly labeled as such, is better than table-only comparison.

---

## 4. Metrics (mapped to your own Section VI framework)

**Retrieval effectiveness**
- Recall@5, Recall@10
- MRR
- Evidence relevance density

**Context efficiency (GCP-specific — your differentiator)**
- Token budget adherence (% of runs within T_max)
- Redundancy ratio
- Context reduction (%) vs. naive injection
- Relevance-per-token

**Generation quality**
- F1, Exact Match
- ROUGE-L
- BERTScore (use the multilingual variant for non-English sets)

**Report all of these with mean ± std over multiple runs/seeds**, not single-run point estimates — this is one of the easiest wins for credibility with a TKDE reviewer.

---

## 5. Ablation Grid

| Ablation | Values to sweep | What it isolates |
|---|---|---|
| GCP weights (α, β, γ) | e.g. (1,0,0), (0,1,0), (0,0,1), (0.5,0.3,0.2) [current default], (0.33,0.33,0.33) | Whether the composite objective actually beats any single term alone |
| Token budget T_max | 1024 / 2048 / 4096 / 8192 | Quality-vs-budget curve — shows GCP's advantage grows as budget shrinks |
| GAT depth (layers) | 1, 2 (default), 3 | Diminishing returns / oversmoothing check |
| GAT attention heads | 2, 4 (default), 8 | Sensitivity to this hyperparameter |
| Top-K initial retrieval | 5, 8 (platform default), 15, 30 | Shows GCP isn't just "a fancy way of picking a smaller K" |
| Pruning solver | Greedy vs. exact (on small graphs only, e.g. <50 nodes) | Directly answers RQ6 — quantifies the approximation gap |
| Language | Per-language breakdown on IndicQA | Shows whether "native Indic support" claim holds uniformly or has weak spots (report honestly either way — TKDE respects honest limitations more than uniform overclaiming) |

---

## 6. Protocol Details to Document (reviewers will ask)

- **Train/val/test split** — even if there's no "training" per se (GAT here seems to use fixed/learned attention — clarify if it's trained end-to-end or frozen/pretrained), define your test protocol clearly.
- **Random seeds** — run each configuration ≥3 seeds, report variance.
- **Hardware** — you already have this for the platform (workstation-class, 64GB RAM, mid-range GPU) — reuse it, note LLM used per run (Mistral 7B vs phi3:mini — pick one as primary and note if results differ).
- **Statistical significance** — a paired t-test or bootstrap CI between GCP-GraphRAG and the strongest baseline on the primary metric is a small addition that meaningfully raises rigor.

---

## 7. What This Means for Your Timeline

Realistically, for a TKDE-quality experiments section:

1. **Week 1–2:** Confirm what's already implemented vs. needs building (this is the first Cowork task from before). Stand up the 3 baselines.
2. **Week 3–4:** Run the primary comparison (Section 3 baselines × datasets in Section 2) at default settings.
3. **Week 5–6:** Run the ablation grid (Section 5) — this can be heavily parallelized (sub-agents, or just parallel script runs).
4. **Week 7:** Statistical analysis, table/figure generation, write-up.

This is compatible with the low-risk "Discover → Pilot → Validate" arc from your own engagement model — you're essentially running your own Pilot phase on yourself.

---

## Open Questions to Resolve With Your Co-Authors Before Starting

1. Are Dr. Soni / Dr. Saikia expecting to also target *Expert Systems with Applications* in parallel, as mentioned in the business guide — if so, does the experimental design need to differ for the two venues, or can one experiment section serve both?
2. Is there IRB/ethics clearance needed for any real government/health data used in the "real-world corpus" evaluation, even if anonymized?
3. Confirm whether the GAT in the current implementation uses learned/trained weights or a fixed initialization — this materially changes what "training" means in the protocol section.
