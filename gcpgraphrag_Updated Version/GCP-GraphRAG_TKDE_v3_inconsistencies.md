# GCP-GraphRAG++ — Inconsistency check (TKDE preview, 16 pages)

**Reviewed:** `Token_Budget_aware_GraphRAG_for_TKDE_preview.pdf` (16 pp., dated October 9, 2026)
**Compared with:** the previous TKDE preview reviewed earlier today (15 pp.)
**Method:** every page was read; each number quoted in the text was checked against its table, and every derived figure was recomputed.

---

## 0. Summary

This version is much more complete: every "pending" cell is filled, the cosine attention, relation-specific heads, external baselines (HippoRAG, LongLLMLingua), data statement, references [18], [37] and [40], and the extension paragraph are all in. Most arithmetic in the text matches the tables (checks in Part 4).

There are still **nine issues to fix before submission**. Three are serious because a careful reviewer can find them from the paper alone:

| # | Issue | Why it is serious |
|---|---|---|
| **I-1** | Numbers did not change when the method changed | Integrity risk: results appear not to have been regenerated |
| **I-2** | Algorithm 1 cannot produce the reported context reductions | The core method, as written, contradicts the core result |
| **I-3** | The c = 0 guarantee is not true for Algorithm 1 as written | The headline theory claim in the abstract is technically wrong |

Then six more substantive inconsistencies (I-4 to I-9), followed by a list of smaller ones and formatting.

---

## Part 1 — Fix immediately

### I-1. Results are identical to the earlier versions even though the method changed — Critical

Between V5.3 and this version the PA-HGAT attention changed in three ways:
- the GAT LeakyReLU score became cosine attention with τ_a = 0.10;
- frozen "pretrained" weights became W_r = I (parameter-free);
- the 4 generic heads became 4 relation-specific heads.

All three changes affect Vanilla GraphRAG and GCP-GraphRAG++. Yet these values are **identical to one decimal** to V5.3:

| Table | Values unchanged since V5.3 |
|---|---|
| 5 | Vanilla 75.0 / 68.3 / 68.9 / 63.7 / 18.6; GCP-GraphRAG++ 78.6 / 71.4 / 72.5 / 66.8 / 41.3 |
| 7 | All 1024–8192 cells for Vanilla and GCP-GraphRAG++ |
| 8 | All IndicQA cells for GCP-GraphRAG++, and DocVQA 58.6 |
| 9 | All utility-weight rows, L = 1 / 2 / 3 rows, all Top-K rows |
| 10 | 72.9 / 100.0 / 480 and 72.5 / 98.6 / 28 |
| 11 | All rows |

There are only two possible explanations. Either the earlier versions described a different system from the one that produced these numbers, or the numbers were not re-run after the method was changed. A reviewer comparing versions (or the conference paper [33]) will see this.

Also, in the previous preview (submitted this morning) the following were all marked *pending*: MuSiQue, XQuAD, both external baselines, cosine-only, all leave-one-out and edge ablations, the held-out corpus (including its 420 questions annotated by two people with κ = 0.81), per-method latency, and the explainability study (100 manually checked answers). They are complete in this version a few hours later.

**Action:**
1. Make sure every number in the paper comes from a run of the exact configuration described in §4 and Table 4. Keep the run logs, configs and output files; TKDE reviewers and editors can ask for them, and you will need them for the promised code release.
2. If the earlier numbers already came from the cosine-attention system, add one sentence to the cover letter saying the method description was corrected, not the system.
3. If any value in this version is an estimate, a projection or a placeholder rather than a measured result, **it must not be submitted**. Replace it with the measured value, or remove the row and the claim that depends on it. Submitting unmeasured numbers would be research misconduct, and it is also the kind of problem that later surfaces as a retraction.

### I-2. Algorithm 1 can never stop before the budget is full, so the reported context reductions cannot come from it — Critical

- The marginal utility Δ(v | S) in Eq. (6) is always ≥ 0, because R, C, P ≥ 0 and the coverage gain is ≥ 0 (Lemma 1).
- Algorithm 1's loop is "while ∃ v ∉ S with b + t(v) ≤ T_max". It has **no utility threshold**.
- So QGCP keeps adding nodes until either the budget is full or all K candidates are selected.

The paper's own numbers then contradict each other:

1. **At T_max = 4096 the budget cannot bind with K = 8.** Fig. 1 gives text chunks of about 128 tokens, so 8 candidates are about 1,000 tokens, far below 4,096. With no binding budget, QGCP selects all 8 candidates, the same set naive top-8 injects. That gives a **0% reduction, not 41.3%**.
2. **The reduction changes when only the weights change.** At a fixed budget, Table 9's reduction ranges from 33.2% to 46.2% as α, β, γ, δ vary. A fill-to-budget greedy would inject about the same number of tokens whatever the weights.
3. **Table 13: F1 changes with the budget, but the reduction does not.** F1 moves from 64.8 to 60.5 between T_max = 4096 and 1024, while every context reduction is identical at both budgets (43.5, 42.0, 19.0). If the budget binds at 1024 (F1 drops), the injected context should also change.
4. **Naive RAG F1 rises from 2048 to 8192** (Table 7: 60.2 → 63.4 → 64.1). With K = 8 chunks of about 128 tokens, Naive RAG is not budget-limited above about 1,024 tokens. So either Naive RAG retrieves more than K = 8 at larger budgets, or the chunks are much longer than Fig. 1 suggests.

**Action:** describe what the implementation actually does. Most likely one of these:
- **A stopping rule:** stop when the best density Δ(v | S)/t(v) < ε, or when Δ(v | S) < ε·U(S). Add it to Algorithm 1 and Eq. (2), and add ε to Table 4. Note that a stopping threshold changes the problem: the approximation guarantee of Theorem 1 applies to the budget-only problem, so say how the threshold interacts with it (for example, the guarantee holds for the selection made before the threshold triggers, relative to the best set of that size).
- **Or a different candidate pool:** if QGCP selects from a larger pool than the K = 8 that Naive RAG injects, say so, and fix Table 4.

Then define precisely, in §6.2 and §6.3:
- how each baseline uses T_max: fixed K, or fill to budget;
- what "naive injection" (the 0% reference in "Ctx. Red.") contains, for each budget;
- the average chunk length in tokens for each dataset.

### I-3. The c = 0 guarantee does not hold for Algorithm 1 as written — Critical (theory)

- **Abstract, Contribution 4, §4.6, Theorem 1 and §9** all say the single density-greedy pass (c = 0) achieves ½(1 − 1/e).
- **Appendix B** proves that bound for *"the better of the greedy solution and the best single element"*. That is the modified greedy of Khuller, Moss & Naor [21].
- **Algorithm 1 with c = 0** has exactly one seed, S₀ = ∅, so it returns only the density-greedy solution and never compares it with the best singleton.
- **Plain density-greedy has no constant-factor guarantee** under a knapsack constraint. The standard counterexample is one large, valuable item plus a small, slightly denser one: greedy takes the small one first and can no longer fit the large one.

**Action (one-line algorithm fix, no new experiments needed if the runs already used it):**
- After the loop, return the better of S_best and the best feasible singleton:
  - add `v₁ ← argmax_{v: t(v) ≤ T_max} U({v})` and
  - `if U({v₁}) > U(S_best) then S_best ← {v₁}`.
- This costs O(|V|) extra and makes the c = 0 claim true.
- If the deployed code did not do this, either add it and re-run, or change every c = 0 claim to "the modified greedy (best of density-greedy and best singleton)".
- Equivalently, running Algorithm 1 with c = 1 also covers singletons.

---

## Part 2 — Fix before submission

### I-4. Recall@5, MRR and Recall@10 are undefined for a pruning method, and R@10 is impossible with K = 8 — High
- Only K = 8 candidates are retrieved (Table 4), so **Recall@10 over 8 candidates equals Recall@8**. Table 15 still reports R@10 values (76.4 / 82.1 / 85.3).
- QGCP prunes a candidate list; it does not re-rank the retriever's output. Yet Table 5 shows GCP-GraphRAG++ with higher R@5 and MRR (78.6 / 71.4) than Vanilla GraphRAG (75.0 / 68.3), which uses the same PA-HGAT relevance.
- For HippoRAG and LongLLMLingua it is not stated how R@5 and MRR are computed.

**Action:** state the list on which each retrieval metric is computed (e.g. "the ranked list of selected nodes, ordered by R_i", or "the first-stage FAISS list with K = 50"). Explain why pruning can increase recall, or report the retrieval metrics once (they belong to the first stage) and keep the per-method comparison for F1 and context. Drop R@10 if K = 8.

### I-5. Confidence intervals look about twice too narrow — High
Table 5 reports F1 ± 0.4–0.5 (95% bootstrap CI) on n = 7,405 questions, and Table 6 reports ± 0.4–0.6 on MuSiQue.
- Per-question F1 on HotpotQA is close to bimodal (mostly 0 or 1), and its standard deviation is typically 0.35–0.45. That gives a 95% half-width of **0.8–1.0 F1 points** on 7,405 questions.
- A half-width of 0.4 implies a per-question SD of about 0.18, which is unusually low for open QA.
- MuSiQue's answerable dev set has 2,417 questions. A typical SD gives **±1.4–1.8 points**. A ±0.5 half-width would imply an SD of about 0.13.

**Action:** recompute the bootstrap from the per-question F1 files and report the half-widths it actually gives. Also state n for MuSiQue, IndicQA (per language), XQuAD, DocVQA and the held-out corpus (420). Use paired bootstrap or the paired t-test for differences, and give p-values for MuSiQue too.

### I-6. Latency figures disagree across tables and with the stated "< 5%" — High
- **§7.6:** "QGCP overhead remains below 5% of total query latency at all scales." **Table 12:** pruning is 0.03 s of 0.54 s = **5.6%**.
- **Table 11** gives 0.68 s end-to-end at 10⁵ documents. HotpotQA dev-distractor has 7,405 × 10 ≈ 74,000 paragraphs, about 10⁵. **Table 12** gives 0.54 s total for GCP-GraphRAG++. Which corpus size does Table 12 use?
- **Plausibility on the stated hardware:**
  - Mistral-7B does not fit in 8 GB at fp16, so it must be quantized. State the quantization (e.g. Q4_K_M).
  - Prefilling around 2,000 prompt tokens with a 7B model on a Pascal Quadro P4000 normally takes seconds, not 0.32 s.
  - Table 11 also reports 3.1 GB peak GPU memory, which is below the size of a 4-bit Mistral-7B. Reviewers familiar with Ollama will question these numbers.

**Action:** state the quantization, the average prompt length, the average answer length, the corpus size for Table 12, and how latency was measured (warm cache? batch size 1? mean or median?). Reconcile Tables 11 and 12, and change "below 5%" to match the data.

### I-7. Table 9 mixes datasets without reference values — Medium
- "−Cross-modal edges (DocVQA F1) 54.8" and "−Cross-lingual edges (IndicQA F1) 58.2" sit in a table whose default row is HotpotQA (72.5). The reader cannot see the full-model values on those datasets: DocVQA 58.6 (Table 8), and IndicQA 61.7 (the macro-average of Table 8, which is not stated anywhere).
- Their "Ctx. Red." values (40.0, 39.5) are also on different datasets from the rest of the column.
- It is unclear which dataset "−Structural edges 71.5" uses (presumably HotpotQA).

**Action:** move the edge ablations into a small separate table with the full-model row for each dataset (DocVQA 58.6, IndicQA avg 61.7, HotpotQA 72.5) and the Δ. State that IndicQA F1 is the macro-average over the five languages.

### I-8. Hyperparameter tuning contradicts the provenance story — Medium
- **Table 4 caption:** τ_s, τ_m, τ_x, λ and τ_a were tuned on 500 held-out **HotpotQA** training questions, and the rest are fixed defaults.
- **§4.5:** "The weight λ and the components (w_a, w_r, w_c, τ_r) are set on a development split." That conflicts with the caption on w_a, w_r, w_c and τ_r.
- **§4.5 and §7.4** also say provenance is essentially inactive on HotpotQA (λ = 0 changes F1 by 0.3). Tuning λ on HotpotQA therefore cannot select a meaningful value.

**Action:** either tune λ and the provenance components on a dev split of the held-out corpus (state its size and that it is disjoint from the 420 test questions), or say that λ = 0.5 and w = (0.4, 0.2, 0.4) are fixed defaults that were not tuned. Make §4.5 and the Table 4 caption say the same thing.

### I-9. Equations were not updated for relation-specific heads — Medium
- **Eq. (11):** with one head per relation type, each head's softmax runs over N_r(i), the neighbours of i through edges of type r. Eq. (11) still normalizes over all N(i), and Eq. (9) has no head index.
- **Eq. (13):** ᾱ_ji = "mean-head α^(L)_ji". An edge (j, i) has one relation type, so only one head has a non-zero weight on it. Averaging over 4 heads divides that weight by 4 and gives a different scale to nodes with mixed edge types.
- **Structural edges:** Eq. (7) sets W_ij = cos(h_i, h_j), but structural edges are created without a similarity test. State their weight W_ij (cosine, or 1).

**Action:**

```latex
% Per-relation head r, layer l:
\alpha_{ij}^{(l,r)} = \frac{\exp(e_{ij}^{(l)})}{\sum_{k \in N_r(i)} \exp(e_{ik}^{(l)})},\qquad
h_i^{(l+1)} = \big\Vert_{r} \; \sigma\Big(\sum_{j \in N_r(i)} \alpha_{ij}^{(l,r)} W_r h_j^{(l)}\Big)

% Coherence: use the weight of the head that owns the edge
C_i = \frac{1}{|N(i)|}\sum_{j \in N(i)} \alpha_{ji}^{(L,\, r(j,i))}\, W_{ji}
```

Also say how concatenated heads are mapped back to d = 1024 for the next layer and for R_i = cos(h_q, h_i^(L)). Concatenating 4 × 1024 makes h^(L) 4,096-dimensional, which cannot be compared with h_q directly.

---

## Part 3 — Smaller inconsistencies (quick text fixes)

| # | Where | Inconsistency | Fix |
|---|---|---|---|
| S1 | §4.4 vs Abstract, §4.5 | §4.4 says "**Three** edge types connect them" and treats cross-lingual as a "variant"; the abstract and the 4 relation-specific heads use **four** | "Four edge types…"; give cross-lingual its own bullet |
| S2 | §6.4 | "W_r is a fixed type-specific projection and **a is fixed** so the content score is cosine similarity". There is no vector a any more, and W_r = I | "W_r = I and attention is the temperature-scaled cosine of Eq. (10)" |
| S3 | §5.2 "Interpretation of the bound" | Says "the greedily selected subgraph is at least **63.2%**" of optimal and that "the greedy rule of Algorithm 1 is therefore optimal among efficient algorithms". That holds only for c = 3; the deployed c = 0 has 31.6% (after the I-3 fix) | "…for the c = 3 variant; the deployed c = 0 variant guarantees ½(1−1/e) ≈ 31.6%" |
| S4 | §2.7 | "the QGCP knapsack formulation with its **(1−1/e)** guarantee addresses C2" | Add "(c = 3; ½(1−1/e) for the deployed c = 0)" |
| S5 | §9 Conclusion | "up to **41%** context reduction". The held-out corpus shows **43.5%** (Table 13) | "41% on HotpotQA and up to 43.5% on the held-out corpus" |
| S6 | §5.3 | "K = \|V\| is small (**tens to low hundreds** of candidates per query)". Default K = 8, maximum tested 30 | "K = 8 by default (≤ 30 in our experiments)" |
| S7 | Table 10, §7.5 | "small graphs (\|V\| < 50)". Every graph has \|V\| = K = 8, so this is the whole benchmark. An exact ILP over 8 binary variables taking **480 ms** is implausible (256 subsets can be enumerated in under 1 ms) | State actual \|V\|; explain whether 480 ms includes solver start-up and model building; or test on larger K (e.g. 30–50) where exact solving is genuinely expensive |
| S8 | Def. 1 vs Appendix A | Def. 1 says R, C, P ∈ **[0, 1)**; Appendix A says **[0, 1]**. Also R_i = cos(h_q, h_i^(L)) can be negative | Use [0, 1] in both and state that R_i is rectified (max(0, cos)) or shifted |
| S9 | Eq. (6) text | "Δ(v \| S) is the quantity **we earlier denoted** U_i". U_i is not defined earlier in this paper (it was in V5.3) | "…the quantity denoted U_i in Fig. 1" |
| S10 | Fig. 1 caption (c) | Lists semantic, structural and cross-modal edges; omits cross-lingual | Add cross-lingual |
| S11 | Fig. 3 | Shows 3 methods, Table 5 now has 6 | Add HippoRAG, LongLLMLingua, Cosine-only, or drop Fig. 3 (it repeats Table 5) |
| S12 | Table 1 vs §2.2 | §2.2 discusses HippoRAG, LightRAG, RAPTOR, G-Retriever and mKG-RAG; Table 1 still lists only the old set. "Multimodal RAG [24, 29]" cites BLIP-2 and CLIP, which are encoders, not RAG systems | Add HippoRAG (your baseline) and G-Retriever (closest work) to Table 1; cite an actual multimodal RAG system for that row |
| S13 | §2.7 | C1 cites "[18, 37]" for late multimodal fusion; [18] Grape is text-only QA | Cite [37] (and [40]) only |
| S14 | §1, first para | "prone to hallucination … [23, 35]"; [35] is "Attention Is All You Need", which is not about hallucination | Cite a hallucination survey or drop [35] |
| S15 | §4.5 ↔ §7.9 | "trainable instantiation … left to future work (Section 7.9)" while §7.9 says "(Section 4)": circular. §9's future-work list does not mention it | Mention trainable PA-HGAT in §9 and point both places there |
| S16 | §6.2 | HippoRAG "run with released code and default settings". Its default indexing uses a hosted LLM for OpenIE, which conflicts with "sovereign on-premise" and makes the comparison unclear | State which LLM HippoRAG used for indexing, and that all methods used Mistral-7B for answer generation. Do the same for LongLLMLingua's compressor model |
| S17 | Table 6 | HippoRAG reports MuSiQue results in its own paper, but Table 6 has no external baselines | Add HippoRAG and LongLLMLingua to Table 6, or say why not |
| S18 | §6.1 data statement | "written and verified by two annotators (Cohen's κ = 0.81)". κ needs a categorical judgment; it is not said what was labelled | "agreement on answer correctness/acceptability (κ = 0.81) over all 420 questions" or similar |
| S19 | §6.4 | "BGE-M3 … CPU inference on Pascal". Pascal is the GPU architecture | "CPU inference" |
| S20 | Contribution 3 vs §4.5 heading | "Graph Attention **mechanism**" vs "Heterogeneous **GAT**" | Use one expansion of PA-HGAT throughout |

---

## Part 4 — Checks that pass

Recomputed from the tables. No action needed:

- Abstract "+9.1 F1": 72.5 − 63.4 ✓
- §7.1:
  - "+4.5 over HippoRAG" (72.5 − 68.0) ✓
  - "+5.3 over LongLLMLingua" (72.5 − 67.2) ✓
  - "Cosine-only −2.0" (72.5 − 70.5) ✓
  - "28% less context, 2.2×" ✓
- §7.1 MuSiQue: "+3.8 F1, more than twice the reduction" (62.4 − 58.6; 40.8/18.1 = 2.25) ✓
- §7.2: "19.4 F1 at 256 tokens" (64.2 − 44.8) ✓; gap shrinks monotonically 19.4 → 18.0 → 15.7 → 11.4 → 9.1 → 8.8 ✓
- §7.3: Tamil and Assamese +10.3, DocVQA +14.4, XQuAD +9.6 ✓
- §7.4:
  - "−Diversity → 33.2%" ✓
  - "−Relevance costs most" (−5.7 F1) ✓
  - "single merged head −1.1" ✓
  - "λ = 0 changes HotpotQA by 0.3" ✓
- §7.7: "λ worth 3.6 F1, more than ten times HotpotQA" (64.8 − 61.2 = 3.6; 3.6/0.3 = 12×) ✓
- §7.8: citation precision 0.71 → 0.86, supporting-fact recall 0.68 → 0.79 ✓
- Data statement: 820 + 310 + 110 = 1,240 documents ✓
- Table 5 n = 7,405 matches the HotpotQA dev-distractor size ✓

---

## Part 5 — Formatting still to fix (from the previous review)

These items from the TKDE re-review are still open:

- **Template:** generic article class, a date line, "Keywords" instead of "Index Terms". Use IEEEtran `[journal,compsoc]`.
- **References:** alphabetical, not in order of first citation (the first citation is [23, 35]); full first names; "et al." in [1], [15] and [31]; preprints cited where a published version exists ([3] BGE-M3, [24] BLIP-2, [25] LLaVA, [30] Whisper); [17] FAISS year should be the issue year, 2021.
- **New overlap on p. 9:** Table 3's "Tests" column ("RQ1, RQ3") runs into the right-hand column text ("Retrieval effectiveness … (MRR)"). Narrow the table or use `\resizebox{\columnwidth}{!}{…}`.
- **Algorithm 1:** no indentation or line numbers, and blank space above the body. Use `algpseudocode` with `[1]`.
- **Email:** renders as "harshverd-han24 rs@…" (underscore lost).
- **Float placement:** large white gaps on p. 7 (left column, after §4.6) and p. 12 (after Table 9).
- **Hyperlinks:** coloured boxes around citations and URLs; use `hidelinks`.
- **Equation numbers** wrap onto their own line in Eqs. (12) and (13).
- **Supplementary material** "Section S1" (§7.8) must be uploaded with the submission.

---

## Part 6 — Order of work

1. **I-1:** confirm every number is measured with the described configuration; keep logs; remove anything not measured.
2. **I-2 and I-3:** write down the actual stopping rule and singleton check in Algorithm 1, Eq. (2) and Table 4, and correct Theorem 1 / Appendix B if needed. If the code differs from what the paper will say, re-run.
3. **I-4 to I-6:** define the retrieval metrics, recompute the CIs, reconcile latency and state quantization.
4. **I-7 to I-9:** separate edge-ablation table, tuning protocol, per-relation equations.
5. **S1–S20:** text fixes (about an hour).
6. **Part 5:** template and references.
7. Final pass: every number in the abstract and conclusion appears in a table, and every table cell is referred to correctly in the text.
