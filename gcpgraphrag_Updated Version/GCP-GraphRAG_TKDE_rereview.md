# GCP-GraphRAG++ — Re-review of the TKDE preview

**Reviewed:** `Token_Budget_aware_GraphRAG_for_TKDE_preview.pdf` (15 pages, dated October 9, 2026)
**Compared against:** `GCP-GraphRAG++_revision_plan.md` (29 gaps, from V5.3)
**Scope:** (1) status of every earlier gap, (2) new gaps found in this version, (3) formatting and presentation for IEEE TKDE, (4) whether the paper can be accepted, and (5) what to do next.

Arithmetic was recomputed from the tables. Three of the references were checked against their arXiv records (Part 2, N6).

---

## 0. Verdict

**In its current form the paper is not ready to submit, and would very likely be desk-rejected.** The text fixes were done well: 13 of the 16 writing and method items from the plan are fully or largely resolved. But the paper now ships with:
- a visible placeholder sentence ("[Fill corpus statistics and results once the run completes.]", §6.1);
- 9 tables that are partly or fully empty (Tables 5, 6, 7, 8, 9, 10, 12, 13, 14, 15), and the word "pending" 17 times;
- sentences that state results the tables do not contain (N2);
- three references that point to the wrong papers (N6).

Editors at TKDE screen for completeness. An unfinished manuscript is normally returned without review.

**If the pending runs are completed, the attention formula is fixed (N3), and the references are corrected, the paper becomes a credible TKDE submission.** The most likely first-round outcome is then *major revision*, not acceptance. The reasons reviewers will push on are:

1. **Novelty.**
   - Budgeted monotone-submodular selection with greedy guarantees is classical (Khuller 1999; Sviridenko 2004).
   - With the attention now parameter-free, PA-HGAT is cosine-based propagation plus an additive provenance prior.
   - The contribution has to be argued as the *formulation and system* for multilingual/multimodal RAG under a hard budget. That case needs the external baselines and the held-out corpus results to be convincing.
2. **Closest prior work is missing.** G-Retriever already selects a subgraph for RAG under a size constraint (prize-collecting Steiner tree). Reviewers in this area will know it (N7).
3. **Experimental scope is narrow for a journal.**
   - There is one 7B generator.
   - The main and ablation results come from HotpotQA only.
   - Every number must be regenerated with the configuration the paper now describes (N4).

Acceptance cannot be guaranteed. Completing Parts 1–3 below removes the reasons for rejection that are within your control.

---

## 1. Status of the 29 gaps from the revision plan

Legend: ✅ done · ◐ partly done · ⏳ set up but results pending · ❌ not done

| ID | Gap | Status | Evidence in TKDE preview | What remains |
|----|-----|--------|--------------------------|--------------|
| A1 | "Less than half the context" | ✅ | §7.1 now says 28% less, 58.7% vs 81.4%, 2.2× | — |
| A2 | Ta/As tie | ✅ | §7.3 "Tamil and Assamese (+10.3 F1 each)" | — |
| A3 | Guarantee vs cost in headline claims | ◐ | Abstract, Contribution 4, Conclusion fixed | §2.3 still credits QGCP with a (1−1/e) guarantee without the c = 3 qualifier; Fig. 1(e) says "(1−1/e) bound" for the deployed greedy (N9, N10) |
| A4 | Objective defined two ways | ✅ | Def. 1 at set level, Eq. (5) normalized by 1/\|V\|, Eq. (6) marginal gain, sim ≥ 0 stated | — |
| A5 | Two retrieval stacks | ◐ | §4.2, §6.4, Table 2, Table 11 consistent (BGE-M3, flat index, O(Nd)) | Fig. 1(a) still shows "FAISS Vector Index IVF+HNSW, O(log N)/query" (N9) |
| A6 | Abstract claims unreported datasets | ❌ | Abstract and Contribution 5 still claim MuSiQue and XQuAD; Tables 6 and 8 are empty | Run them, or remove them from the abstract until results exist |
| A7 | Reference years/venues | ◐ | [11] DeBERTaV3 ✅, [28] venue ✅, [16] Khuller added ✅, years updated | [26], [32], [33] point to the wrong papers (N6); IEEE style not applied (F3) |
| B1 | Define Prov(e), λ | ✅ | Eq. (12), λ = 0.5, w = (0.4, 0.2, 0.4), τ_r = 365 d; states provenance is inactive on public benchmarks | — |
| B2 | GAT weights | ◐ | Chose the parameter-free option and said so in §4.5, §6.4, §7.9 | The formula given cannot produce cosine similarity (N3); the heads ablation contradicts parameter-free (N4); naming still implies learning (N5) |
| B3 | Define C_i, readout, edge rules | ✅ | Eq. (13) C_i on full graph; R_i = cos(h_q, h_i^(L)); τ_m, τ_x defined | — |
| B4 | Hyperparameter table | ✅ | Table 4 | Caption still refers to "–" values that do not appear (N11) |
| B5 | ± std and seed source | ◐ | §6.3 explains determinism and bootstrap variance (1000 resamples) | §7 still says "mean over ≥ 3 seeds" (contradiction); no table shows ± values (N8) |
| C1 | MuSiQue | ⏳ | Table 6 empty | Run |
| C2 | XQuAD | ⏳ | Table 8 XQuAD column empty | Run |
| C3 | Held-out corpus | ⏳ | §6.1 has a placeholder sentence; Table 13 empty | Run, describe the corpus, remove the placeholder (N1) |
| C4 | External baselines | ⏳ | Rows in Table 5 empty; systems named only with "e.g." | Name the exact systems and run them (N13) |
| C5 | Cosine-only for RQ3 | ⏳ | Row in Table 5 empty, but §7.1 already claims it "drops F1" (N2) | Run, or delete the claim |
| C6 | Ablations | ⏳ | Table 9 leave-one-out, λ = 0, edge rows empty | Run |
| C7 | Defined metrics | ⏳ | Appendix Table 15 empty except budget adherence | Run |
| C8 | Per-method latency | ⏳ | Table 12 empty, but §7.6 already describes the outcome (N2) | Run |
| C9 | Vanilla in Table VI | ⏳ | Table 8 Vanilla row empty | Run |
| C10 | Budgets 256/512 | ⏳ | Table 7 columns empty | Run, or drop the columns |
| C11 | c = 0 vs c = 3 mixed costs | ⏳ | Table 10 lower block empty | Run |
| C12 | Explainability metrics | ⏳ | §7.8 and Table 14 empty; trace "in supplementary material" | Run; upload the supplementary file |
| D1 | Appendix B | ✅ | Corollary of Sviridenko [28, Thm. 1] and Khuller [16] | — |
| D2 | Measured case study | ❌ | §8 still descriptive | Measure one case study, or shorten §8 (N15) |
| D3 | Top-K = 15 sentence | ✅ | §7.4 | — |
| D4 | Limitations updated | ✅ | §7.9 is candid and accurate | Remove its last sentence about pending runs once results are in |

**Summary:** text items 13 of 16 ✅ or ◐; experiment items 0 of 12 complete.

---

## 2. New gaps in this version

### N1. Placeholder text and empty tables — Critical
- §6.1 ends with "[Fill corpus statistics and results once the run completes.]" in grey italics.
- "pending" appears 17 times.
- Tables 5, 6, 7, 8, 9, 10, 12, 13, 14, 15 contain "–" cells.
- Table captions say "– = pending run".

**Fix:** a submitted manuscript cannot contain pending cells.
- Complete the runs.
- For any run you cannot complete, **delete the row, column or table and the sentences that refer to it**. Do not leave a dash.
- If you drop MuSiQue, XQuAD or the held-out corpus, also drop them from the abstract, Contribution 5 and Table 3.

### N2. Text states results that the tables do not contain — Critical
Each of these sentences claims an outcome for a run that is still empty. A reviewer will read them as unsupported, or worse.

| Location | Sentence (paraphrased) | Problem |
|---|---|---|
| §4.5 | "the λ = 0 ablation (Table 9) quantifies this" | λ = 0 row is empty |
| §6.2 | external systems are "e.g." GraphRAG local search / GRAPE | Not decided which system |
| §7.1 | cosine-only variant "drops F1 while leaving the pruning mechanism intact" | Row empty |
| §7.1 | "External-baseline rows … are included for the direct comparison" | Rows empty |
| §7.6 | GCP-GraphRAG++'s "generation time is correspondingly lower" | Table 12 empty |
| §7.8 | "We quantify this with (i) citation precision … (ii) supporting-fact recall" | Table 14 empty |
| §7.9, §9 | evaluations "are reported as pending runs and will be completed in the final version" | Not acceptable in a submission |

**Fix:** rewrite each sentence from the actual numbers after the runs, or delete it.

### N3. The parameter-free attention formula cannot equal cosine similarity — Critical (technical)
**Where:** §4.5, Eq. (10) and the paragraph after it ("a ∈ R^{2d′} is a fixed attention vector chosen so the content score reduces to the cosine similarity cos(h_i^(l), h_j^(l))").

**Why it fails:**
- The GAT score is a^⊤[W_r h_i ‖ W_r h_j] = a_1^⊤ W_r h_i + a_2^⊤ W_r h_j. That is a **sum of two linear terms**, one depending only on i and one only on j.
- Cosine similarity is a **bilinear** function of both vectors (a normalized dot product). No fixed vector a makes the first equal the second.
- In addition, the a_1^⊤ W_r h_i term is the same for every neighbour j of node i, so it cancels in the softmax of Eq. (11). The remaining ranking depends only on h_j. This is the "static attention" limitation of the original GAT, analysed in Brody, Alon & Yahav, *How Attentive are Graph Attention Networks?* (ICLR 2022, GATv2).

A reviewer who knows GATs will spot this immediately.

**Fix (recommended): use cosine (dot-product) attention, which is what you describe in words.**

```latex
% Replace Eq. (10):
e_{ij}^{(l)} \;=\; \frac{1}{\tau_a}\,
\frac{(W_r h_i^{(l)})^{\top}(W_r h_j^{(l)})}{\lVert W_r h_i^{(l)}\rVert\,\lVert W_r h_j^{(l)}\rVert}
\;+\; \lambda\,\operatorname{Prov}(e_j),
\qquad \tau_a > 0 \text{ (temperature)}
```

With W_r = I for same-type edges, the first term is exactly cos(h_i, h_j)/τ_a.
- Add τ_a to Table 4.
- Delete LeakyReLU, the attention vector a, and the concatenation operator from Eq. (10), the paragraph explaining it, Fig. 1(d) and §2.6.
- Keep Eq. (11) unchanged.
- Say "cosine attention with a provenance prior" instead of "GAT attention".

Also define the "modality/script alignment projection" W_r for cross-modal and cross-lingual edges. BGE-M3 and the projected CLIP vectors already share the 1024-d space, so W_r = I for every edge type may be the honest statement. If not, state which projection is used and where it comes from.

### N4. The heads ablation contradicts a parameter-free model, and the numbers must be regenerated — Critical
- Table 9 reports Heads ∈ {2, 4, 8} → F1 71.2 / 72.5 / 72.4.
- With fixed, parameter-free attention every head computes the same thing. Changing the number of heads cannot change the output.
- These numbers appear to be carried over from the earlier configuration ("frozen pretrained checkpoints", V5.3).

**Fix:**
1. **Re-run every reported number** (Tables 5, 7, 8, 9, 10, 11) with the configuration the paper now describes, and say so.
2. Either remove multi-head attention entirely, or make heads genuinely different. For example, **one head per relation type**: semantic, structural, cross-modal and cross-lingual heads, each attending only over its own edge type. That gives "multiple relevance views" a real meaning. Then replace the "Heads ∈ {2, 4, 8}" row with "relation-specific heads vs. single merged head".
3. Replace "≈41.3" in the heads row with exact values.

### N5. Naming and wording still imply learning — High
- §2.6 ends with "the **learned** attention doubles as a relevance proxy".
- Contribution 3 and the name "Provenance-Aware Heterogeneous Graph Attention **Network**" suggest a trained network. §4.5 and §7.9 say it is parameter-free.
- Fig. 1(d) shows the GAT LeakyReLU form.

**Fix (pick one):**
- Rename to e.g. **PA-HGP (Provenance-Aware Heterogeneous Graph Propagation)** or "provenance-aware attention propagation" and keep the acronym change consistent everywhere.
- Or keep "PA-HGAT" but add one sentence in Contribution 3: "used here in a parameter-free configuration; a trainable variant is left to future work."

Either way, delete "learned" in §2.6.

### N6. Three references point to the wrong papers — Critical
Checked against the arXiv records:

| Ref | As cited | What the ID/paper actually is | Action |
|---|---|---|---|
| [26] | S. Singh et al., "GRAPE: Graph-based retrieval and augmentation for passage enrichment in QA systems", arXiv:2409.13731, 2024 | arXiv:2409.13731 is **"KAG: Boosting LLMs in Professional Domains via Knowledge Augmented Generation"** (Liang et al., Sept 2024). The only "Grape" QA paper found is **Ju et al., "Grape: Knowledge Graph Enhanced Passage Reader for Open-domain Question Answering", Findings of EMNLP 2022** | Decide which paper you mean. If it is Ju et al., cite it correctly and check that §2.2's description ("constructs passage graphs and propagates relevance for multi-hop QA") matches it. If no such paper exists, remove GRAPE from §2.2, Table 1 and the baseline list |
| [32] | H. Xu et al., "Graph neural networks for cross-modal and multilingual retrieval", arXiv:2508.05318, 2025 | arXiv:2508.05318 is **"mKG-RAG: Leveraging Multimodal Knowledge Graphs in Retrieval-Augmented Generation for Knowledge-intensive VQA"** (Xu Yuan, Liangbo Ning, Qingqing Ye, Wenqi Fan, Qing Li, Aug 2025) | Replace with the correct title and authors. mKG-RAG is a relevant multimodal-KG RAG paper, so update §2.2 to describe it accurately |
| [33] | Y. Zhang et al., "MMGraphRAG: Multimodal graph retrieval-augmented generation", arXiv:2507.20804, 2025 | arXiv:2507.20804 is **"MMGraphRAG: Bridging Vision and Language with Interpretable Multimodal Knowledge Graphs"** by **Xueyao Wan and Hang Yu** (July 2025) | Correct the title and authors |

References that look invented are one of the fastest ways to lose reviewer trust. **Re-verify every reference against its source (DOI or arXiv page)**, not only these three.

### N7. Closest related work and stronger baselines are missing — High
For a TKDE reviewer in RAG/graph retrieval, these are the obvious omissions:

- **G-Retriever** (He et al., NeurIPS 2024): retrieves a subgraph for graph-based RAG by solving a prize-collecting Steiner tree problem, i.e. a size-constrained subgraph selection. This is the closest prior work to "budget-constrained subgraph selection". It must be discussed in §2.2 and §2.7, and ideally compared against.
- **HippoRAG** (NeurIPS 2024), **LightRAG** (2024) and **RAPTOR** (ICLR 2024): widely used graph or hierarchical RAG systems with public code and HotpotQA/MuSiQue results. Any one of them is a stronger and more reproducible external baseline than Microsoft GraphRAG local search.
- **Context compression:** LongLLMLingua (ACL 2024) or RECOMP (ICLR 2024) as the named "context-compression baseline" in §6.2.
- **"Lost in the middle":** the effect is named in the abstract and §1.1 but not cited. Cite Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, TACL 2024.
- **Submodular / budgeted context selection for RAG:** search for prior work that applies submodular or knapsack selection to retrieved passages, and position against it. A reviewer will ask whether QGCP's objective is new or a known recipe applied to a graph.

Verify the venue and year of each before citing.

### N8. Variance reporting is internally inconsistent — Medium
- §6.3 says the system is deterministic and variance comes from 1000 bootstrap resamples. §7's opening sentence still says results are "the mean over ≥ 3 seeds". Delete the seeds sentence.
- No table shows ± values. Add bootstrap 95% CIs or ± std to Tables 5, 6, 7, 8, 9.
- State n, the number of evaluation questions, for each dataset. For HotpotQA dev-distractor, say whether you used the full dev set or a sample.

### N9. Figure 1 is out of date — High
Fig. 1 still shows:
- (a) "FAISS Vector Index, IVF+HNSW, O(log N)/query". The text says flat index, O(Nd).
- (d) "e_ij = LReLU(a^⊤[W_r h_i ‖ W_r h_j]) + λ Prov(e_j)", "L=2 layers, 4 heads", and "U_i = αR_i + βC_i + γP_i + δD_i(S)". These should follow N3, N4 and the set-level Δ(v | S) of Eq. (6).
- (e) "(1−1/e) bound; 98.6% of ILP" for the deployed greedy. The deployed c = 0 carries ½(1−1/e); write "½(1−1/e) bound (c = 0); 98.6% of ILP".

Also, much of the text in Fig. 1 is very small. Ensure the smallest text is at least about 7–8 pt at final printed width.

### N10. Residual over-claims about the guarantee — Medium
- **§2.3 (end):** "enforces T_max as an explicit knapsack constraint with a (1−1/e) approximation guarantee". Change to: "…with a ½(1−1/e) guarantee for the density-greedy solver and the optimal (1−1/e) with partial enumeration."
- **§7.5:** "The greedy solver stays well within the (1−1/e) bound of Theorem 1". The deployed greedy is c = 0, whose bound is ½(1−1/e). Say "far above its ½(1−1/e) worst-case bound (and above the (1−1/e) bound of the c = 3 variant)".

### N11. Table 4 caption is stale — Low
The caption says "Values marked – are set on a development split and reported with the final runs", but no value is "–". Either remove the sentence, or mark which values were tuned and on which split (e.g. "λ, τ_s, τ_m, τ_x tuned on 500 held-out HotpotQA train questions").

### N12. Experimental scope is narrow for a journal — High (for acceptance)
- Only one generator (Mistral-7B) is evaluated, and phi3:mini is described but not evaluated. Add at least a second generator from a different family, or report phi3:mini, to show that the gains are not specific to one LLM.
- All main, budget, ablation and solver results are on HotpotQA. MuSiQue (Table 6) is essential to show the result holds on a harder multi-hop set.
- Report the number of evaluation questions and the compute time per run, so reviewers can judge feasibility and reproducibility.

### N13. External baselines are not specified — High
§6.2 says the external systems are "e.g. Microsoft GraphRAG local search or GRAPE". Name exactly which systems were run, which code or version, how each was truncated to T_max, and which settings were used. Given N6, GRAPE may not be a valid choice; see N7 for alternatives with public code.

### N14. The held-out corpus needs a data statement — Medium
When the corpus results are in, §6.1 should state:
- the number of documents and questions, languages, and modality counts;
- the annotation protocol, annotator background, and agreement;
- the licence of the source material and whether you will release the corpus (with a link or a statement on availability);
- any personal data in audio recordings, and how it was handled (relevant to the DPDP Act, which the paper itself cites).

### N15. The case studies read as filler — Medium
§8 is three paragraphs of scenarios without measurements. In a TKDE paper this space is better used for results. Either:
- measure one case study (e.g. governance, on the held-out corpus: 10–20 real queries, outputs with citations, error analysis), or
- shorten §8 to one paragraph inside the Discussion.

### N16. Extension of the GCON 2026 paper — High
The paper builds on your GCON 2026 conference paper [27].
- IEEE Computer Society journals generally require an extended conference paper to contain substantial new material and to state clearly what is new. Check TKDE's current author information for the exact rule.
- Add a short paragraph at the end of §1.4 listing what is new relative to [27]: QGCP formulation, provenance prior, theory, new datasets and baselines.
- Repeat that list in the cover letter.
- Make sure no figures or text are reused verbatim without acknowledgement.

---

## 3. Formatting and presentation (IEEE TKDE)

| # | Issue | Where | Fix |
|---|---|---|---|
| F1 | Generic article template, not IEEE | Whole paper | Use `IEEEtran` with `[10pt,journal,compsoc]`. This gives the TKDE title block, abstract/Index Terms layout and heading style. Remove the date line "October 9, 2026" |
| F2 | "Keywords" | p. 1 | IEEE uses **Index Terms**, ideally from the IEEE taxonomy |
| F3 | Abstract is **302 words** | p. 1 | IEEE journals typically limit abstracts to about 250 words; check TKDE's current rule. A trimmed version is below |
| F4 | References are alphabetical (natbib/plain style), with full first names | References | IEEE style numbers references **in order of first citation**, abbreviates first names ("A. Vaswani"), and abbreviates journal names. Use `IEEEtran.bst`. Currently the first citation in the paper is [18, 29] |
| F5 | Preprints cited where a published version exists | [3], [19], [20], [24], [13] | Cite the published versions and verify each: BGE-M3 (Findings of ACL 2024), BLIP-2 (ICML 2023), LLaVA (NeurIPS 2023), Whisper (ICML 2023). The FAISS paper [13] appeared in IEEE Trans. Big Data vol. 7 no. 3 in **2021** (online 2019); use the issue year |
| F6 | "et al." in reference author lists | [1], [25], [26], [32], [33] | IEEE lists all authors up to six, then "et al." Write full author lists after fixing N6 |
| F7 | **Tables overlap on p. 12** | Tables 10, 12, 13 | Table 10 is wider than its column: its "Time/query (ms)" column (480, 28) runs into Table 12, and Table 13's caption collides with Table 10. Use `\resizebox{\columnwidth}{!}{…}` or `table*`, shorten headers, and fix float placement |
| F8 | Algorithm 1 has no indentation or line numbers, and a large blank area at the top of the box | p. 7 | Use `algorithm` + `algpseudocode` with `\State`, `\For … \EndFor`, `\While … \EndWhile`, and `[1]` for line numbers. Remove the blank space |
| F9 | Email renders as "harshverd-han24 rs@…" (underscore lost) | p. 1 footnote | Write `harshverdhan24\_rs@cse.nits.ac.in` or wrap it in `\texttt{}` / `\url{}` |
| F10 | Coloured hyperlink boxes around citations and URLs | Throughout | `\usepackage[hidelinks]{hyperref}` for submission |
| F11 | Undefined abbreviations in Table 1 | Table 1 | Add a note: "Ltd. = limited, Part. = partial" |
| F12 | Inexact value "≈41.3" | Table 9 | Report exact numbers (and see N4) |
| F13 | Equation numbers wrap to their own line | Eqs. (10), (12) | Use `\begin{split}`/`multline`, or shorten the equation, so the number sits on the equation line |
| F14 | Fig. 3 rotated x-labels; small text in Fig. 1 | pp. 5, 11 | Horizontal labels (abbreviate names); keep fonts ≥ 7–8 pt at print size; export as vector PDF |
| F15 | Mixed reference to "Section 7.9" for the trainable PA-HGAT | §4.5 | Point to the future-work sentence in §9, or to §7.9 consistently |
| F16 | No author biographies or photos | End of paper | TKDE final versions include IEEE-style biographies; check whether they are required at first submission |
| F17 | No data/code availability statement | — | Add one (repository link or availability statement) |
| F18 | Supplementary material referred to | §7.8 | Upload it with the submission and refer to it as "Supplementary Material, Section S1" |

### Suggested abstract (≈ 200 words)
Fill the bracketed numbers only once the runs are complete, and drop any dataset you do not report.

> Retrieval-Augmented Generation (RAG) grounds Large Language Models (LLMs) in external knowledge, and graph-based RAG (GraphRAG) improves retrieval by reasoning over connected evidence. Existing systems, however, ignore the generator's token budget: they inject long, redundant contexts that raise latency and cost and degrade answers, problems that worsen in multilingual and multimodal settings where transliteration, code-switching and cross-modal evidence add redundancy. We present GCP-GraphRAG++, a token-budget-constrained graph retrieval framework. Retrieved text, image and speech evidence forms a heterogeneous graph with semantic, structural, cross-modal and cross-lingual edges. Query relevance is propagated with provenance-aware attention, and Query-Aware Graph Context Pruning (QGCP) selects evidence by maximizing a monotone submodular utility (relevance, coherence, provenance and coverage) under a hard knapsack budget. A density-greedy solver runs in O(|V| log |V|) with a ½(1−1/e) guarantee, and partial enumeration attains the optimal (1−1/e). On HotpotQA, GCP-GraphRAG++ injects 41% less context than naive RAG while improving F1 by [9.1] points, with gains that widen as the budget shrinks. [Results on MuSiQue, IndicQA, XQuAD, DocVQA and a held-out Indic government corpus] confirm gains across languages and modalities.

---

## 4. Recommended order of work

1. **Fix the method text** (no runs needed): N3, N4 (design), N5, N10, N11, B5 seeds sentence (N8), A3 residuals.
2. **Fix the references**: N6 and F4–F6. Add the N7 related work.
3. **Freeze the configuration**, then **re-run everything** already reported (Tables 5, 7, 8, 9, 10, 11) so every number comes from the described system (N4).
4. **Run the missing experiments, highest value first:**
   1. cosine-only and λ = 0 (cheap; they test both components);
   2. MuSiQue;
   3. one external GraphRAG baseline (HippoRAG, LightRAG or G-Retriever) and one compression baseline (LongLLMLingua or RECOMP);
   4. the held-out corpus with its data statement;
   5. leave-one-out and edge ablations;
   6. per-method latency;
   7. XQuAD, mixed-cost c = 0/3, and the explainability metrics;
   8. a second generator.
5. **Rewrite results text from the actual numbers** (N2). Delete every "pending" and any row or column you could not run.
6. **Move to the IEEEtran compsoc template** and fix F1–F18.
7. **Add the GCON extension paragraph and cover letter** (N16).
8. Final consistency pass (checklist below).

---

## 5. Pre-submission checklist

**Completeness**
- [ ] No "pending", "–" placeholder cells, or bracketed notes anywhere (N1)
- [ ] Every sentence describing a result points to a filled table cell (N2)
- [ ] Abstract, Contribution 5 and Table 3 list only datasets with reported results (A6)
- [ ] All numbers regenerated with the final parameter-free configuration (N4)

**Method correctness**
- [ ] Eq. (10) replaced by cosine (dot-product) attention with temperature τ_a; LeakyReLU, a and the concatenation removed (N3)
- [ ] W_r for cross-modal and cross-lingual edges defined, or stated as identity (N3)
- [ ] Heads either removed or made relation-specific; heads ablation updated (N4)
- [ ] "Learned" removed from §2.6; component name consistent with parameter-free design (N5)
- [ ] §2.3 and §7.5 state the guarantee per variant (N10)
- [ ] Fig. 1 updated: flat index, Eq. (10) form, Δ(v \| S), ½(1−1/e) for c = 0 (N9)

**Evaluation**
- [ ] Cosine-only and λ = 0 rows filled (C5, C6)
- [ ] MuSiQue table filled (C1)
- [ ] At least one named external GraphRAG and one named compression baseline (C4, N7, N13)
- [ ] Held-out corpus described and evaluated, with a data statement (C3, N14)
- [ ] Bootstrap CIs or ± std in the main tables; n stated per dataset; "≥ 3 seeds" removed (N8)
- [ ] Second generator or phi3:mini results (N12)

**Related work and references**
- [ ] [26], [32], [33] corrected (N6); every reference verified against its DOI or arXiv page
- [ ] G-Retriever, at least one of HippoRAG/LightRAG/RAPTOR, LongLLMLingua or RECOMP, and Liu et al. (lost in the middle) cited and positioned (N7)
- [ ] Published versions cited instead of preprints where available (F5)

**Format (TKDE)**
- [ ] IEEEtran `[journal,compsoc]`; no date line; "Index Terms" (F1, F2)
- [ ] Abstract within the word limit (F3)
- [ ] IEEE reference style, numbered by first citation, full author lists up to six (F4, F6)
- [ ] Table 10/12/13 overlap fixed; all tables fit their columns (F7)
- [ ] Algorithm 1 indented with line numbers (F8)
- [ ] Email underscore, hyperlink boxes, Table 1 legend, exact values, equation-number wrapping, figure fonts (F9–F14)
- [ ] Data/code availability statement; supplementary material uploaded (F17, F18)
- [ ] GCON 2026 extension paragraph in §1.4 and in the cover letter (N16)
- [ ] Biographies, if required at submission (F16)

---

### Sources used to verify references
- arXiv:2409.13731 — https://arxiv.org/abs/2409.13731
- arXiv:2508.05318 — https://arxiv.org/abs/2508.05318
- arXiv:2507.20804 — https://arxiv.org/abs/2507.20804
- Grape (Ju et al., Findings of EMNLP 2022) — https://preview.aclanthology.org/watermark/2022.findings-emnlp.13
