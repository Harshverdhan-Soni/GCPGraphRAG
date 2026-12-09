# GCP-GraphRAG++ — Revision Plan (V5.3 → next version)

**Paper:** *Token-Budget-Constrained Graph Retrieval for Multimodal and Multilingual Retrieval-Augmented Generation* (Soni, Saikia, Soni, Choudhary)
**Source reviewed:** `GCP_GraphRAG___V5_3.pdf` (11 pages)
**Purpose:** every gap found in the roadmap review, with where it is, why it matters, and a concrete fix (replacement text, LaTeX, experiment design or table skeleton).

All numbers below were recomputed from the paper's own tables.

---

## How to use this file

1. Do **Part A** first. These are text-only correctness fixes; a reviewer can reject on them alone.
2. Do **Part B** next. These are method details that are missing; most need only a decision and a paragraph.
3. Plan **Part C** as the experiment sprint. The table skeletons show exactly what to fill.
4. **Part D** is polish; **Part E** is material for the next paper, not this revision.
5. Use **Part F** as the final checklist before resubmission.

Effort: **S** = under an hour of writing, **M** = a day or a small experiment, **L** = multi-day experiment or new data.

---

## Summary of all gaps

| ID | Gap | Section(s) | Type | Priority | Effort |
|----|-----|-----------|------|----------|--------|
| A1 | "Less than half the context" contradicts Table IV | §VII-A | Wrong claim | Critical | S |
| A2 | "Smallest margin on Assamese" is a tie with Tamil | §VII-C | Wrong claim | Low | S |
| A3 | (1−1/e) guarantee paired with the c = 0 cost | Abstract, §I-D, §IX | Overclaim | Critical | S |
| A4 | Objective defined two ways (Def. 1 vs Lemma 1) | §III, §V-A, App. A | Math inconsistency | High | S |
| A5 | Two different retrieval stacks described | §IV-B, Fig. 1, §VI-D | Contradiction | High | S |
| A6 | Abstract claims results on datasets not reported | Abstract, §I-D, Table III | Overclaim | Critical | S or L |
| A7 | Reference years / venues / citation targets | Refs [7], [8], [11], [16], [25] | References | Medium | S |
| B1 | Prov(e) and λ never defined | §IV-E, §VI-D | Missing detail | Critical | S–M |
| B2 | GAT weights "frozen pretrained" but never trained | §IV-E, §VI-D | Missing detail | Critical | M–L |
| B3 | C_i, readout, cross-lingual edge rule undefined | §IV-D, §IV-E, §IV-F | Missing detail | High | S |
| B4 | No hyperparameter table (τ_s, τ_m, λ, decoding…) | §VI-D | Reproducibility | High | S |
| B5 | "Mean ± std over ≥ 3 seeds" but no std shown | §VI-C, Tables IV–IX | Reproducibility | High | M |
| C1 | No MuSiQue results | §VII | Missing experiment | High | M |
| C2 | No XQuAD results | §VII | Missing experiment | Medium | M |
| C3 | No results or description for the held-out corpus | §VI-A, §VII | Missing experiment | High | L |
| C4 | No external GraphRAG / compression baseline | §VI-B, §VII | Missing experiment | Critical | L |
| C5 | Cosine-only variant for RQ3 not reported | §VI-B, §VII-A | Missing experiment | High | S–M |
| C6 | Ablations missing: leave-one-out, λ = 0, edge types | §VII-D | Missing experiment | High | M |
| C7 | Defined metrics never reported | §VI-C | Missing experiment | Medium | M |
| C8 | Latency only for the full system | §VII-F | Missing experiment | Medium | S–M |
| C9 | Table VI compares only against Naive RAG | §VII-C | Missing experiment | Medium | S–M |
| C10 | Budget sweep stops at 1024 | §VII-B | Optional experiment | Low | S |
| C11 | c = 0 vs c = 3 untested on non-uniform costs | §VII-E | Missing experiment | Medium | M |
| C12 | Explainability claimed, never evaluated | Table I, §IV-E | Missing experiment | Medium | M |
| D1 | Appendix B is a sketch | App. B | Writing | Medium | S |
| D2 | Case studies are descriptive only | §VIII | Writing | Low | M |
| D3 | Top-K = 15 beats the default but isn't discussed | §VII-D | Writing | Low | S |
| D4 | Limitations must be updated after fixes | §VII-G | Writing | Medium | S |

---

## Part A — Correctness fixes (do first)

### A1. "Less than half the context" contradicts Table IV — Critical

**Where:** §VII-A, last sentences of the first paragraph.

**Current claim:** the full model reaches 72.5 F1 "a 3.6-point F1 gain over Vanilla GraphRAG with less than half the context."

**Why it's wrong:** context reduction is measured against naive injection.

| Method | Reduction vs naive | Context kept (% of naive) |
|---|---|---|
| Vanilla GraphRAG | 18.6% | 81.4% |
| GCP-GraphRAG++ | 41.3% | 58.7% |

58.7 / 81.4 = **0.721**, so GCP-GraphRAG++ injects about **72%** of Vanilla GraphRAG's context (28% less), not under 50%. What is true: its reduction is **2.2×** Vanilla's (41.3 / 18.6 = 2.22).

**Replacement text:**
> The full model reaches 72.5 F1 at a 41.3% context reduction, a 3.6-point F1 gain over Vanilla GraphRAG while injecting 28% less context (58.7% vs. 81.4% of the naive context), i.e. more than twice Vanilla GraphRAG's reduction.

Also check the same phrasing anywhere else (abstract, conclusion, cover letter).

---

### A2. Smallest per-language margin is a tie — Low

**Where:** §VII-C.

Recomputed gains (Table VI): Hi +11.2, Bn +10.9, **Ta +10.3**, Te +10.9, **As +10.3**, DocVQA +14.4.

**Replacement text:**
> GCP-GraphRAG++ improves over Naive RAG in every language, with the smallest margins on Tamil and Assamese (+10.3 F1 each) and the largest gain on DocVQA (+14.4 F1), where cross-modal edges connect OCR text to the source image.

---

### A3. The (1−1/e) guarantee is paired with the c = 0 cost — Critical

**Where:** Abstract; Contribution 4 (§I-D); Conclusion (§IX).

**Problem:** these sentences pair the (1−1/e) guarantee with O(|V| log |V|). The two properties belong to different variants of Algorithm 1:

| Variant | Guarantee | Selection cost | Used in experiments |
|---|---|---|---|
| c = 0 (single density-greedy pass) | ½(1−1/e) ≈ 0.316 | O(\|V\| log \|V\|) | Yes (deployed) |
| c = 3 (Sviridenko partial enumeration) | (1−1/e) ≈ 0.632 | O(\|V\|⁴ log \|V\|) | No |

§IV-F and §VII-G already state this correctly; only the headline claims overreach.

**Replacement text — Abstract:**
> We show that the resulting selection problem is a monotone submodular maximization under a knapsack constraint: a single density-greedy pass runs in O(|V| log |V|) with a ½(1 − 1/e) guarantee, and partial enumeration raises the guarantee to the optimal (1 − 1/e); on our benchmarks the two coincide and greedy retains 98.6% of the exact optimum.

**Replacement text — Contribution 4:**
> We show that the QGCP objective is monotone and submodular under a knapsack constraint, so a density-greedy solver attains a ½(1 − 1/e) approximation in O(|V| log |V|) time and a partial-enumeration variant attains the best-possible (1 − 1/e) approximation.

**Replacement text — Conclusion:** use the same split. If you run c = 3 on the full benchmarks (see C11), you may instead say "with a (1 − 1/e) guarantee in our c = 3 configuration" and report its runtime.

---

### A4. The objective is defined two ways — High

**Where:** Definition 1 / Eq. (4) in §III; Lemma 1 / Eq. (10) in §V-A; Appendix A.

**Problem:** Definition 1 writes the set utility as a sum of per-node utilities, U(S) = Σ_{i∈S} U_i, where each U_i contains a per-node term δ·D_i(S). Lemma 1 and Appendix A prove submodularity for a **set-level** facility-location term D(S) = Σ_{u∈V} max_{v∈S} sim(u, v). Summing a per-node D_i(S) over S is not the same function, so the proof covers Eq. (10), not Eq. (4) as written. Algorithm 1 uses marginal gains U(S∪{v}) − U(S), which is the set-level view.

**Fix:** define the objective once, at set level, and derive the marginal gain from it.

```latex
% Replace Definition 1 / Eq. (4) with:
U(S, q) \;=\; \alpha \sum_{v_i \in S} R_i \;+\; \beta \sum_{v_i \in S} C_i
        \;+\; \gamma \sum_{v_i \in S} P_i \;+\; \delta\, D(S),
\qquad D(S) = \sum_{u \in V} \max_{v_i \in S} \operatorname{sim}(u, v_i),
\qquad \alpha,\beta,\gamma,\delta \ge 0,\ \alpha+\beta+\gamma+\delta = 1.

% Marginal utility of v given S (used by Algorithm 1):
\Delta(v \mid S) \;=\; \alpha R_v + \beta C_v + \gamma P_v
  \;+\; \delta \sum_{u \in V} \max\!\big(0,\ \operatorname{sim}(u,v) - \max_{v_i \in S}\operatorname{sim}(u,v_i)\big).
```

Then state in the text that Δ(v | S) is what the paper previously called U_i, and that D_i(S) is the last term. Keep the non-negativity assumption for sim (rectified or [0,1]-shifted cosine) in the main text, not only in Appendix A, because it is required for monotonicity.

**Scale note:** D(S) sums over all |V| candidates and so can be up to |V| times larger than the modular terms. Either normalize it (divide by |V|) or say that δ absorbs the scale. Otherwise the weights (0.4, 0.3, 0.2, 0.1) are not comparable across graph sizes.

---

### A5. Two different retrieval stacks are described — High

**Where:** §IV-B and Fig. 1 vs. §VI-D.

| Item | §IV-B / Fig. 1 | §VI-D |
|---|---|---|
| Text encoder | mDeBERTa-V3 / XLM-R | mDeBERTa-V3 / XLM-R (768-d) **and** BGE-M3 (1024-d) for the index |
| Index | FAISS IVF + HNSW, O(log N) | FAISS **flat** index |
| Shared space dimension | d (unspecified) | 768 (text) vs 1024 (BGE-M3, CLIP projected) |

**Fix:** state the system you actually ran, in one place, and make Fig. 1, Table II and Table IX agree with it.
- If the index was flat, retrieval is O(N·d) per query, not O(log N). Either change Table II and the scalability text, or re-run Table IX with IVF+HNSW.
- Say which encoder produces h_i for text in the graph (mDeBERTa/XLM-R or BGE-M3), and how 768-d and 1024-d vectors share one space (projection layer? trained how?).

**Suggested text (if BGE-M3 + flat index is what ran):**
> In the reference deployment, all text (including OCR output and ASR transcripts) is embedded with BGE-M3 (1024-d) and image regions with CLIP ViT-B/32 projected to 1024-d; vectors are stored in a FAISS flat (exact) index, which is sufficient at our corpus sizes (≤ 10⁵ documents). IVF+HNSW indexing is supported for larger corpora and gives O(log N) retrieval.

---

### A6. The abstract claims results that are not reported — Critical

**Where:** Abstract ("Across multilingual (IndicQA, XQuAD), multimodal (DocVQA), and multi-hop (HotpotQA, MuSiQue) benchmarks…"), Contribution 5, Table III.

**Problem:** Section VII reports HotpotQA (Tables IV, V, VII, VIII), IndicQA and DocVQA (Table VI) only. There are no numbers for **MuSiQue**, **XQuAD** or the **held-out corpus**.

**Fix (pick one):**
- **Preferred:** run them (C1, C2, C3) and add the results.
- **Minimum:** remove MuSiQue, XQuAD and the held-out corpus from the abstract, Contribution 5 and Table III until results exist.

---

### A7. Reference issues — Medium

| Ref | Issue | Fix |
|---|---|---|
| [7] GRAPE | arXiv:2409.13731 listed with year 2023; a 2409 ID means September 2024 | Verify the paper behind this ID and correct the year (and the first author if needed) |
| [8] MMGraphRAG | arXiv:2507.20804 listed as 2024; a 2507 ID means July 2025 | Correct the year to 2025 |
| [11] Xu et al. | arXiv:2508.05318 listed as 2024; a 2508 ID means August 2025 | Verify the title and authors, then correct the year |
| [16] mDeBERTa-V3 | Cites the original DeBERTa paper (arXiv:2006.03654) | Cite the DeBERTaV3 paper (He, Gao, Chen; arXiv:2111.09543, ICLR 2023). Verify the ID and venue before submitting |
| [25] Sviridenko | Venue missing | *Operations Research Letters*, vol. 32, no. 1, pp. 41–43, 2004 |
| [18], [19] | Websites cited with a year only | Add an access date if the venue's style requires it |

Also check that [6] (Microsoft GraphRAG) and [7] are actually the systems you describe in §II-B; mismatched arXiv IDs are easy for reviewers to spot.

---

## Part B — Missing method details

### B1. Define Prov(e) and report λ — Critical

**Where:** §IV-E (Eq. 8), §VI-D.

**Problem:** provenance is the headline novelty of PA-HGAT, yet there is no formula for Prov(e), no value for λ, and no description of which provenance metadata HotpotQA, IndicQA or DocVQA provide. Public QA benchmarks largely lack authority or recency metadata, so a reviewer will ask what Prov(e) was in these experiments.

**Fix:** add a short subsection "Provenance score" with a definition and say how each dataset populates it.

```latex
\operatorname{Prov}(e) \;=\; w_a\, A(e) \;+\; w_r\, \exp\!\Big(-\tfrac{\Delta t(e)}{\tau_r}\Big) \;+\; w_c\, \operatorname{Corr}(e),
\qquad w_a + w_r + w_c = 1,
```

where A(e) ∈ [0,1] is source authority (e.g. 1.0 for a government/ICAR circular, 0.5 for an unknown web source), Δt(e) is document age, τ_r a recency scale, and Corr(e) the fraction of other candidates from **different** sources whose similarity to e exceeds τ_s (corroboration).

Then state plainly, per dataset:
- what A(e) and Δt(e) were (for HotpotQA/Wikipedia these may be constant → only Corr(e) varies), and
- the value of λ and how it was chosen (grid search on a dev split?).

If Prov(e) was constant in the benchmark experiments, say so. In that case the benchmark gains are not due to provenance, and the λ = 0 ablation (C6) is the honest way to show where it helps (e.g. the held-out government corpus).

---

### B2. Where do the GAT weights come from? — Critical

**Where:** §IV-E (W_r, a, readout are "learnable"), §VI-D ("All encoder and graph weights are frozen pretrained checkpoints… no end-to-end fine-tuning").

**Problem:** there is no public pretrained checkpoint for a relation-typed GAT over your evidence graph. As written, W_r, a and the readout are either random or undefined, which undermines RQ3 and the PA-HGAT contribution.

**Fix — option 1 (recommended): train PA-HGAT, keep encoders frozen.**
- Supervision: HotpotQA (and MuSiQue) supporting-fact labels. A node is positive if its passage contains a supporting fact.
- Loss: binary cross-entropy on the readout.

```latex
\mathcal{L} = -\frac{1}{|V|}\sum_{i \in V} \Big[ y_i \log \sigma(R_i) + (1-y_i)\log\big(1-\sigma(R_i)\big) \Big],
\qquad R_i = \operatorname{readout}(h_i^{(L)}) = w^\top h_i^{(L)} + b
```

- Train on the HotpotQA train split, select on a held-out part of train, report on dev-distractor. Report epochs, optimizer, learning rate, and training time on the Quadro P4000.
- λ can be learned jointly (parameterize λ = softplus(λ̃) to keep it ≥ 0) or grid-searched.

**Fix — option 2 (if no training was done): describe a parameter-free attention honestly.**
- e.g. W_r = I, a chosen so that the content term reduces to cosine similarity, plus λ·Prov(e_j).
- Then rename the component (e.g. "provenance-aware attention propagation") and drop "learnable" from the text, since nothing is learned.

Either way, remove the phrase "frozen pretrained checkpoints" for the graph weights unless you can name the checkpoint.

---

### B3. Define C_i, the readout and the cross-lingual edge rule — High

**Where:** §IV-D, §IV-E, §IV-F.

- **Coherence C_i** is described only as "aggregated neighbour attention". Give the formula, e.g.

```latex
C_i = \frac{1}{|N(i)|} \sum_{j \in N(i)} \bar{\alpha}_{ji}\, W_{ij},
\qquad \bar{\alpha}_{ji} = \text{last-layer attention averaged over heads}
```

  Also say whether C_i is computed on the full graph (modular, as Lemma 1 assumes) or relative to the selected set S, which would make it non-modular and break the proof.
- **Readout:** state it (a linear layer? cosine between h_i^{(L)} and h_q?).
- **Cross-lingual / cross-script edges:** how is "semantically equivalent across languages" decided — the same cosine threshold, a separate τ_x, or transliteration matching? How do cross-modal edges use τ_m (value?).

---

### B4. Add a hyperparameter table — High

**Where:** new Table in §VI-D (or the appendix).

| Parameter | Symbol | Value | How chosen |
|---|---|---|---|
| Candidates retrieved | K | 8 | Table VII |
| Semantic edge threshold | τ_s | ? | ? |
| Cross-modal edge threshold | τ_m | ? | ? |
| Cross-lingual edge threshold | τ_x | ? | ? |
| GAT layers / heads | L / H | 2 / 4 | Table VII |
| Hidden size | d′ | ? | |
| LeakyReLU slope | — | ? | |
| Provenance weight | λ | ? | ? |
| Provenance components | w_a, w_r, w_c, τ_r | ? | |
| Utility weights | α, β, γ, δ | 0.4, 0.3, 0.2, 0.1 | Table VII |
| Enumeration size | c | 0 | §IV-F |
| Token budgets | T_max | 1024 / 2048 / 4096 / 8192 | |
| Tokenizer for t(v) | — | ? (Mistral tokenizer?) | |
| Generator decoding | temp., top-p, max new tokens | ? | |
| Prompt template | — | appendix | |
| Seeds | — | ? (list them) | |
| Training (if B2 option 1) | optimizer, LR, epochs, batch | ? | |

Also state which tokenizer defines t(v_i), since budget adherence depends on it.

---

### B5. Report standard deviations, and say what varies across seeds — High

**Where:** §VI-C promises "mean ± standard deviation over ≥ 3 seeds"; Tables IV–IX show means only.

**Problem:** with frozen weights, a deterministic flat index and greedy decoding, three runs would be identical, so a std of 0 or an unexplained std would both raise questions.

**Fix:**
- State what the seed controls: GAT initialization/training (if B2 option 1), sampled decoding temperature, or bootstrap resampling of questions.
- Report `mean ± std` in Tables IV, V, VI, VII (format: `72.5 ± 0.4`).
- Name the exact test for p < 0.01 (paired t-test over per-question F1, n = number of dev questions) and give n.

---

## Part C — Experiments to add

### C1. MuSiQue — High, M

Add MuSiQue (answerable dev set) to Table IV and Table V. It is the harder multi-hop set and is listed in Table III and the abstract.

| Method | R@5 | MRR | F1 | ROUGE-L | Ctx↓% |
|---|---|---|---|---|---|
| Naive RAG | | | | | — |
| Dense RAG | | | | | |
| Vanilla GraphRAG | | | | | |
| *External GraphRAG (C4)* | | | | | |
| GCP-GraphRAG++ | | | | | |

### C2. XQuAD — Medium, M

Add a few XQuAD languages (at minimum Hindi, plus one non-Indic such as Spanish or Arabic) to Table VI, to show the method works beyond Indic languages.

### C3. Held-out government/agriculture corpus — High, L

This is the paper's most distinctive asset and supports the "real-world" claim. Add:
- a dataset description: number of documents, number of questions, languages, modalities (text/image/audio counts), how questions were written and verified, inter-annotator agreement if more than one annotator;
- a results table on it (all methods, T_max = 4096 and 1024);
- a statement on availability (release plan, licence, or why not).

Because this corpus has real source metadata, it is also where the λ = 0 vs λ > 0 ablation (C6) is most meaningful.

### C4. External baselines — Critical, L

Table I positions the paper against Microsoft GraphRAG, GRAPE and MMGraphRAG, but every quantitative baseline is an internal variant. Add at least:
- **one published GraphRAG system** at the same T_max (e.g. Microsoft GraphRAG local search, or GRAPE on HotpotQA), truncated to T_max by its own ranking;
- **one context-compression baseline** (dense top-K + an extractive or LLM-based compressor matched to the same budget), which tests the claim that pruning on the graph beats flat compression (§II-C);
- for DocVQA, MMGraphRAG or a multimodal RAG baseline if feasible.

If a system cannot be run (code unavailable, compute), say so explicitly and explain why.

### C5. Cosine-only variant for RQ3 — High, S–M

§VI-B promises "comparing the full model against a cosine-only variant isolates graph attention propagation (RQ3)", but no such row exists. Currently RQ3 is answered by Naive → Vanilla GraphRAG, which changes the graph and the attention at once.

Add to Table IV:

| Variant | F1 | Ctx↓% |
|---|---|---|
| Graph + QGCP, R_i = cosine only (no PA-HGAT) | | |
| Graph + QGCP, PA-HGAT (full) | 72.5 | 41.3 |

### C6. Ablations — High, M

Extend Table VII with:

| Configuration | F1 | Ctx↓% |
|---|---|---|
| Diversity only (0, 0, 0, 1) | | |
| − Relevance (drop α, renormalize) | | |
| − Coherence | | |
| − Provenance | | |
| − Diversity | | |
| Provenance prior off (λ = 0) | | |
| − Cross-modal edges (DocVQA) | | |
| − Cross-lingual edges (IndicQA) | | |
| − Structural edges | | |

The λ = 0 row is the single most important addition: it is the only direct evidence for the PA-HGAT novelty.

### C7. Report the metrics you define — Medium, M

§VI-C lists metrics that never appear: Recall@10, EM, multilingual BERTScore, redundancy ratio, relevance-per-token, budget adherence. Either add them (a compact appendix table is fine) or remove them from §VI-C.

Suggested definitions to state explicitly:
- **Redundancy ratio** = tokens of injected evidence whose fact duplicates another injected unit / total injected tokens. This is the natural metric for cross-lingual dedup (C3 challenge).
- **Budget adherence** = % of queries where Σ t(v) ≤ T_max (should be 100% for QGCP; show that truncation baselines also satisfy it, or not).

### C8. Latency per method — Medium, S–M

Table IX reports latency only for GCP-GraphRAG++. Add a column per baseline at T_max = 4096, split into retrieval + graph, pruning, and generation. Shorter context should reduce generation time; showing that turns "41% less context" into a measurable cost saving, which is your strongest argument for sovereign/on-prem deployment.

### C9. Vanilla GraphRAG in Table VI — Medium, S–M

Table VI compares only against Naive RAG. Adding Vanilla GraphRAG separates how much of the multilingual/multimodal gain comes from the graph and how much from QGCP.

### C10. Smaller budgets — Low, S

Extend Table V / Fig. 2 to T_max ∈ {256, 512}. The gap is widest at 1024 and the trend is your strongest result; small budgets also match phi3:mini and on-device use.

### C11. c = 0 vs c = 3 under non-uniform token costs — Medium, M

§VII-G says the two variants coincide "only because token costs are near-uniform". Fig. 1 shows mixed costs (text 128t, image 256t, audio 96t). Run both variants on DocVQA or the held-out multimodal corpus, where costs vary, and report utility, F1 and runtime. This either justifies deploying c = 0 or shows when c = 3 is worth its cost.

### C12. Evaluate explainability — Medium, M

Table I marks the method "Explainable", and §IV-E says the attention weights give an interpretable trace, but nothing measures this. Options:
- **Citation precision** = cited sources that actually support the answer / all cited sources (manual check on 100 answers);
- **Supporting-fact recall** on HotpotQA = selected nodes containing gold supporting facts / all gold supporting facts;
- one qualitative figure showing the attention trace for a multi-hop question.

---

## Part D — Writing and presentation

### D1. Tighten Appendix B — Medium, S
Appendix B is a proof sketch that defers the full case analysis to Sviridenko. For a journal, either:
- cite precisely ("Theorem 1 follows directly from Sviridenko [25, Thm. 1] and Khuller et al. for the single-pass bound") and present it as a corollary, or
- give the full argument.

Also cite the original source for the ½(1−1/e) single-pass bound (Khuller, Moss & Naor, 1999, for budgeted maximum coverage; verify) instead of attributing it to Nemhauser–Wolsey–Fisher [26], which covers the cardinality constraint.

### D2. Make one case study measured — Low, M
§VIII's three case studies are descriptive. Convert one (governance, using the held-out corpus from C3) into a measured case: 10–20 real queries, outputs with citations, and a short error analysis.

### D3. Mention Top-K = 15 — Low, S
In Table VII, Top-K = 15 gives 72.7 F1, slightly above the default (72.5), at a lower reduction (39.1%). Add one sentence: K = 8 was kept because it gives nearly the same F1 at a higher reduction and lower cost.

### D4. Update Limitations after the fixes — Medium, S
After Parts A–C, revise §VII-G so it matches what was actually done: whether Prov(e) was informative on public benchmarks, whether PA-HGAT is trained, which guarantee the deployed system carries, and which datasets remain unevaluated.

---

## Part E — Ideas for the next paper (not this revision)

1. **Adaptive token budgets.** Learn T_max per query or per modality instead of fixing it. A policy π(T | q, G) chooses the budget, QGCP fills it, and the reward is F1 − μ·tokens. Table V already shows that the value of pruning depends strongly on T_max.
2. **End-to-end PA-HGAT with learned provenance.** Train attention and λ jointly with supporting-fact supervision (builds on B2).
3. **Query-weighted coverage.** Replace D(S) with D_q(S) = Σ_u R_u · max_{v∈S} sim(u, v). It stays monotone submodular for R_u ≥ 0 and ties diversity to relevance.
4. **Non-uniform cost regimes.** A study of when partial enumeration matters in mixed-modality retrieval (extends C11).
5. **An Indic multimodal RAG benchmark under token budgets.** Release the held-out corpus (C3) as a dataset contribution.
6. **Budget-aware context packing for agents.** The density-greedy rule is model-agnostic and fits agent memory or multi-agent context sharing, which connects to agentic and multi-agent AI research.

---

## Part F — Pre-submission checklist

**Correctness (Part A)**
- [ ] A1 "less than half the context" replaced (§VII-A, and anywhere else it appears)
- [ ] A2 Tamil/Assamese tie stated
- [ ] A3 Abstract, Contribution 4 and Conclusion state the guarantee per variant
- [ ] A4 Objective defined once at set level; marginal gain derived; sim ≥ 0 stated in main text; D(S) scale handled
- [ ] A5 One retrieval stack described consistently in §IV-B, Fig. 1, Table II, §VI-D, Table IX
- [ ] A6 Abstract and Table III list only datasets with reported results
- [ ] A7 References [7], [8], [11], [16], [25] corrected and verified

**Method details (Part B)**
- [ ] B1 Prov(e) formula, per-dataset metadata, and λ value reported
- [ ] B2 GAT weights trained (with details) or attention described as parameter-free
- [ ] B3 C_i, readout and cross-lingual/cross-modal edge rules defined
- [ ] B4 Hyperparameter table added, including tokenizer and decoding settings
- [ ] B5 ± std in all result tables; seed source and test sample size stated

**Experiments (Part C)**
- [ ] C1 MuSiQue in Tables IV and V
- [ ] C2 XQuAD in Table VI
- [ ] C3 Held-out corpus described and evaluated
- [ ] C4 At least one external GraphRAG and one compression baseline
- [ ] C5 Cosine-only variant for RQ3
- [ ] C6 Leave-one-out, λ = 0 and edge-type ablations
- [ ] C7 All metrics in §VI-C reported or removed
- [ ] C8 Per-method latency breakdown
- [ ] C9 Vanilla GraphRAG row in Table VI
- [ ] C10 (optional) T_max = 256 and 512
- [ ] C11 c = 0 vs c = 3 on non-uniform costs
- [ ] C12 Explainability metric or qualitative trace

**Writing (Part D)**
- [ ] D1 Appendix B cited precisely or completed; single-pass bound attributed correctly
- [ ] D2 (optional) One measured case study
- [ ] D3 Top-K = 15 sentence added
- [ ] D4 Limitations updated to match the final experiments

**Final consistency pass**
- [ ] Every number in the abstract and conclusion appears in a table
- [ ] Every RQ in §I-C is answered by a named table or figure in §VII
- [ ] Fig. 1 labels (K = 8–30, 98.6% of ILP, models) match §VI-D and the tables
- [ ] Every dataset in Table III has results; every baseline in §VI-B appears in a table
