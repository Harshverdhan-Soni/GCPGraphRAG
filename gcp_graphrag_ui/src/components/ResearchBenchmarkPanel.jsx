// src/components/ResearchBenchmarkPanel.jsx
//
// Journal-grade evaluation harness UI — companion to the 7-test quick-check
// BenchmarkPanel. Drives the /research/* endpoints: dataset prep (HotpotQA,
// MuSiQue, IndicQA, DocVQA, own corpus), baseline comparison (Naive RAG,
// Dense RAG, Vanilla GraphRAG, GCP-GraphRAG), and the Section-5 ablation grid.
// Results are reported as mean +/- std over seeds with significance stars,
// per GCP-GraphRAG_Experimental_Design.md.
import { useState, useEffect, useRef, useCallback } from "react";

const BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

const DATASET_LABELS = {
  hotpotqa:    "HotpotQA (multi-hop, EN)",
  musique:     "MuSiQue (harder multi-hop, EN)",
  indicqa_hi:  "IndicQA — Hindi",
  indicqa_bn:  "IndicQA — Bengali",
  indicqa_ta:  "IndicQA — Tamil",
  indicqa_te:  "IndicQA — Telugu",
  indicqa_as:  "IndicQA — Assamese",
  docvqa:      "DocVQA (multimodal)",
  own_corpus:  "Own held-out corpus",
};

const BASELINE_ICONS = {
  naive_rag: "🔹", dense_rag: "🔷", vanilla_graphrag: "⬡", gcp_graphrag: "⭐",
};

const PCT_METRICS = new Set([
  "exact_match","f1","rouge_l","bertscore_f1","recall@5","recall@10","mrr",
  "evidence_density","redundancy_ratio","budget_adherence","context_reduction",
]);

async function getJSON(path) {
  const r = await fetch(`${BASE}${path}`);
  if (!r.ok) throw new Error((await r.json().catch(()=>({}))).detail || r.statusText);
  return r.json();
}
async function postJSON(path, body) {
  const r = await fetch(`${BASE}${path}`, {
    method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(()=>({}))).detail || r.statusText);
  return r.json();
}

function fmtCell(agg, key) {
  const d = agg?.[key];
  if (!d || d.mean === null || d.mean === undefined) return "—";
  const mean = d.mean, std = d.std || 0;
  if (PCT_METRICS.has(key)) return `${(mean*100).toFixed(1)} ± ${(std*100).toFixed(1)}`;
  return `${mean.toFixed(3)} ± ${std.toFixed(3)}`;
}

export default function ResearchBenchmarkPanel({ onClose }) {
  const [datasets, setDatasets] = useState({});
  const [datasetKey, setDatasetKey] = useState("hotpotqa");
  const [indicqaLang, setIndicqaLang] = useState("hi");
  const [prepLimit, setPrepLimit] = useState(200);
  const [docvqaImageDir, setDocvqaImageDir]   = useState("");
  const [docvqaJsonPath, setDocvqaJsonPath]   = useState("");
  const [ownCorpusPath,  setOwnCorpusPath]    = useState("");
  const [sourceFile, setSourceFile]           = useState(""); // manual override: hotpotqa / musique

  const [baselines, setBaselines] = useState(["naive_rag","dense_rag","vanilla_graphrag","gcp_graphrag"]);
  const [seeds, setSeeds] = useState(3);
  const [runLimit, setRunLimit] = useState(20);

  const [ablationOn, setAblationOn] = useState(false);
  const [ablationDim, setAblationDim] = useState("gcp_weights");
  const [ablationGrid, setAblationGrid] = useState({});

  const [prepJob, setPrepJob] = useState(null);
  const [runJob, setRunJob]   = useState(null);
  const [ablJob, setAblJob]   = useState(null);

  const [results, setResults]       = useState(null);
  const [ablResults, setAblResults] = useState(null);
  const [error, setError] = useState(null);
  const pollRef = useRef({});

  const baseDatasetName = datasetKey.startsWith("indicqa") ? "indicqa" : datasetKey;
  const langArg = datasetKey.startsWith("indicqa") ? datasetKey.split("_")[1] : null;

  const refreshDatasets = useCallback(() => {
    getJSON("/research/datasets").then(setDatasets).catch(() => {});
  }, []);

  useEffect(() => {
    refreshDatasets();
    getJSON("/research/ablation-grid").then(setAblationGrid).catch(() => {});
  }, [refreshDatasets]);

  useEffect(() => () => {
    Object.values(pollRef.current).forEach(id => clearInterval(id));
  }, []);

  function poll(jobId, setJob, onDone) {
    const key = jobId;
    pollRef.current[key] = setInterval(async () => {
      try {
        const job = await getJSON(`/research/jobs/${jobId}`);
        setJob(job);
        if (job.status === "done" || job.status === "error") {
          clearInterval(pollRef.current[key]);
          delete pollRef.current[key];
          if (job.status === "done" && onDone) onDone(job.result);
          if (job.status === "error") setError(job.error);
        }
      } catch (e) { /* transient network hiccup — keep polling */ }
    }, 1200);
  }

  async function prepareDataset() {
    setError(null); setPrepJob(null);
    if (baseDatasetName === "docvqa" && (!docvqaImageDir.trim() || !docvqaJsonPath.trim())) {
      setError("DocVQA needs a local Image folder and Annotations JSON path (registration-gated dataset — no auto-download). Fill both fields above.");
      return;
    }
    if (baseDatasetName === "own_corpus" && !ownCorpusPath.trim()) {
      setError("Own Corpus needs a local queries.jsonl path (hand-written questions against your existing corpus/files/).");
      return;
    }
    try {
      const body = {
        dataset: baseDatasetName, limit: prepLimit,
        lang: langArg || indicqaLang,
        push_to_corpus: true, trigger_ingest: true,
        ...((baseDatasetName === "hotpotqa" || baseDatasetName === "musique") && sourceFile.trim() ? {
          source_file: sourceFile.trim(),
        } : {}),
        ...(baseDatasetName === "docvqa" ? {
          image_dir: docvqaImageDir.trim(), json_path: docvqaJsonPath.trim(),
        } : {}),
        ...(baseDatasetName === "own_corpus" ? {
          queries_jsonl_path: ownCorpusPath.trim(),
        } : {}),
      };
      const { job_id } = await postJSON("/research/datasets/prepare", body);
      setPrepJob({ id: job_id, status: "queued", progress: 0 });
      poll(job_id, setPrepJob, () => refreshDatasets());
    } catch (e) { setError(e.message); }
  }

  async function runExperiment() {
    setError(null); setRunJob(null); setResults(null);
    try {
      const body = {
        dataset: datasetKey, baselines, seeds, limit: runLimit,
        lang: langArg, base_config: {},
      };
      const { job_id } = await postJSON("/research/run", body);
      setRunJob({ id: job_id, status: "queued", progress: 0 });
      poll(job_id, setRunJob, (result) => setResults(result));
    } catch (e) { setError(e.message); }
  }

  async function runAblation() {
    setError(null); setAblJob(null); setAblResults(null);
    try {
      const body = {
        dataset: datasetKey, dimension: ablationDim, baseline: "gcp_graphrag",
        seeds, limit: Math.min(runLimit, 15), lang: langArg, base_config: {},
      };
      const { job_id } = await postJSON("/research/ablation", body);
      setAblJob({ id: job_id, status: "queued", progress: 0 });
      poll(job_id, setAblJob, (result) => setAblResults(result));
    } catch (e) { setError(e.message); }
  }

  function toggleBaseline(id) {
    setBaselines(prev => prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]);
  }

  function download(jobId, fmt) {
    if (!jobId) return;
    window.open(`${BASE}/research/jobs/${jobId}/download/${fmt}`, "_blank");
  }

  const dsStatus = datasets[datasetKey];
  const running = runJob && runJob.status !== "done" && runJob.status !== "error";
  const preparing = prepJob && prepJob.status !== "done" && prepJob.status !== "error";
  const ablationRunning = ablJob && ablJob.status !== "done" && ablJob.status !== "error";

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal bm-modal rb-modal" onClick={e => e.stopPropagation()}>

        <div className="modal-header">
          <span className="modal-title">📑 Research Benchmark Suite</span>
          <span className="modal-badge">TKDE / ESWA-grade</span>
          <button className="modal-close" style={{marginLeft:"auto"}} onClick={onClose}>✕</button>
        </div>

        <div className="bm-layout rb-layout">
          {/* ── Left: controls ── */}
          <div className="bm-sidebar rb-sidebar">

            <div className="rb-section-title">1. Dataset</div>
            <select className="select-input rb-select" value={datasetKey}
              onChange={e => setDatasetKey(e.target.value)}>
              {Object.keys(DATASET_LABELS).map(k => (
                <option key={k} value={k}>{DATASET_LABELS[k]}</option>
              ))}
            </select>
            {datasetKey.startsWith("indicqa") && (
              <div className="rb-hint">IndicQA config: indicqa.{langArg}</div>
            )}
            <div className="rb-status-row">
              {dsStatus ? (
                <span className={"rb-chip " + (dsStatus.prepared ? "rb-chip-ok" : "rb-chip-warn")}>
                  {dsStatus.prepared ? `✓ ${dsStatus.num_queries} queries ready` : "not prepared"}
                </span>
              ) : <span className="rb-chip">checking…</span>}
            </div>
            <div className="range-row">
              <label className="range-label">Prep limit</label>
              <input type="number" className="select-input" style={{width:70}} min={10} max={5000}
                value={prepLimit} onChange={e => setPrepLimit(parseInt(e.target.value)||100)} />
            </div>

            {(baseDatasetName === "hotpotqa" || baseDatasetName === "musique") && (
              <>
                <input type="text" className="select-input rb-select"
                  placeholder={baseDatasetName === "hotpotqa"
                    ? "Optional: local hotpot_dev_distractor_v1.json path"
                    : "Optional: local musique_ans_v1.0_dev.jsonl path"}
                  value={sourceFile} onChange={e => setSourceFile(e.target.value)} />
                <div className="rb-hint">
                  {baseDatasetName === "musique"
                    ? "MuSiQue has no single reliable auto-download mirror — if the automatic HF download fails, download musique_ans_v1.0_dev.jsonl from https://github.com/StonyBrookNLP/musique and paste its local path above."
                    : "Leave blank to auto-download from the pinned HotpotQA mirror; only needed if that download fails."}
                </div>
              </>
            )}
            {baseDatasetName === "docvqa" && (
              <>
                <input type="text" className="select-input rb-select" placeholder="Image folder path (local)"
                  value={docvqaImageDir} onChange={e => setDocvqaImageDir(e.target.value)} />
                <input type="text" className="select-input rb-select" placeholder="Annotations JSON path (local)"
                  value={docvqaJsonPath} onChange={e => setDocvqaJsonPath(e.target.value)} />
                <div className="rb-hint rb-hint-warn">
                  DocVQA is registration-gated (docvqa.org) — download the images + QA JSON
                  yourself and point both fields at the local paths.
                </div>
              </>
            )}
            {baseDatasetName === "own_corpus" && (
              <>
                <input type="text" className="select-input rb-select" placeholder="queries.jsonl path (local)"
                  value={ownCorpusPath} onChange={e => setOwnCorpusPath(e.target.value)} />
                <div className="rb-hint rb-hint-warn">
                  Own Corpus needs a hand-written queries.jsonl (one row per line:
                  question / gold_answer / optional gold_sources) — contexts must already
                  be in corpus/files/.
                </div>
              </>
            )}

            <button className="bm-run-btn rb-btn-secondary" onClick={prepareDataset} disabled={preparing}>
              {preparing ? <><span className="spinner-sm"/> {prepJob?.message || "Preparing…"}</> : "⬇ Prepare / Ingest Dataset"}
            </button>
            <div className="rb-hint">
              HotpotQA/MuSiQue/IndicQA download automatically (Parquet mirrors) on first
              use; DocVQA and Own Corpus need the local paths above (see Data Guide).
            </div>

            <hr className="divider"/>

            <div className="rb-section-title">2. Baselines</div>
            {["naive_rag","dense_rag","vanilla_graphrag","gcp_graphrag"].map(id => (
              <label key={id} className={"bm-item" + (baselines.includes(id) ? " bm-item-selected" : "")}>
                <input type="checkbox" checked={baselines.includes(id)} style={{display:"none"}}
                  onChange={() => toggleBaseline(id)} />
                <span className="bm-item-icon">{BASELINE_ICONS[id]}</span>
                <span className="bm-item-body">
                  <span className="bm-item-label">{id.replace(/_/g," ")}</span>
                </span>
                <span className={"bm-check" + (baselines.includes(id) ? " bm-check-on" : "")}>
                  {baselines.includes(id) ? "✓" : "○"}
                </span>
              </label>
            ))}

            <hr className="divider"/>

            <div className="rb-section-title">3. Protocol</div>
            <div className="range-row">
              <label className="range-label">Seeds</label>
              <input type="range" min={1} max={10} step={1} value={seeds}
                onChange={e => setSeeds(parseInt(e.target.value))} className="range-input" />
              <span className="range-val">{seeds}</span>
            </div>
            <div className="range-row">
              <label className="range-label">Max queries</label>
              <input type="range" min={5} max={200} step={5} value={runLimit}
                onChange={e => setRunLimit(parseInt(e.target.value))} className="range-input" />
              <span className="range-val">{runLimit}</span>
            </div>

            <button className="bm-run-btn" onClick={runExperiment}
              disabled={running || baselines.length === 0 || !dsStatus?.prepared}>
              {running
                ? <><span className="spinner-sm"/> {runJob?.message || "Running…"} {runJob?.progress ?? 0}%</>
                : `▶ Run Experiment (${baselines.length} baselines × ${seeds} seeds)`}
            </button>
            {!dsStatus?.prepared && (
              <div className="rb-hint rb-hint-warn">Prepare the dataset above first.</div>
            )}

            <hr className="divider"/>

            <div className="rb-section-title">4. Ablation grid (Section 5)</div>
            <label className="bm-item">
              <input type="checkbox" checked={ablationOn} style={{display:"none"}}
                onChange={() => setAblationOn(v => !v)} />
              <span className="bm-item-body"><span className="bm-item-label">Enable ablation sweep</span></span>
              <span className={"bm-check" + (ablationOn ? " bm-check-on" : "")}>{ablationOn ? "✓" : "○"}</span>
            </label>
            {ablationOn && (
              <>
                <select className="select-input rb-select" value={ablationDim}
                  onChange={e => setAblationDim(e.target.value)}>
                  {Object.keys(ablationGrid).map(k => (
                    <option key={k} value={k}>{k.replace(/_/g," ")}</option>
                  ))}
                </select>
                {ablationGrid[ablationDim] && (
                  <div className="rb-hint">{ablationGrid[ablationDim].isolates}</div>
                )}
                <button className="bm-run-btn rb-btn-secondary" onClick={runAblation}
                  disabled={ablationRunning || !dsStatus?.prepared}>
                  {ablationRunning
                    ? <><span className="spinner-sm"/> {ablJob?.message || "Sweeping…"} {ablJob?.progress ?? 0}%</>
                    : "▶ Run Ablation Sweep"}
                </button>
              </>
            )}
          </div>

          {/* ── Right: results ── */}
          <div className="bm-results-area rb-results-area">
            {error && <div className="error-bar">⚠ {error}</div>}

            {!results && !ablResults && !error && (
              <div className="bm-log-empty">
                Prepare a dataset, choose baselines, then Run Experiment.
                Results are reported as mean ± std over seeds with significance
                stars vs. the strongest baseline (paired t-test on F1).
              </div>
            )}

            {results && (
              <div className="rb-results-block">
                <div className="rb-results-header">
                  <div>
                    <div className="bm-overall-title">Experiment results — {results.dataset}</div>
                    <div className="bm-overall-sub">
                      {results.n_queries} queries · {results.seeds} seeds · {results.baselines.length} baselines
                    </div>
                  </div>
                  <div className="rb-export-btns">
                    <button className="bm-sel-btn" onClick={() => download(runJob?.id, "csv")}>⬇ CSV</button>
                    <button className="bm-sel-btn" onClick={() => download(runJob?.id, "markdown")}>⬇ MD</button>
                    <button className="bm-sel-btn" onClick={() => download(runJob?.id, "json")}>⬇ JSON</button>
                  </div>
                </div>

                <div className="rb-table-wrap">
                  <table className="rb-table">
                    <thead>
                      <tr>
                        <th>Baseline</th><th>F1</th><th>EM</th><th>ROUGE-L</th>
                        <th>Recall@5</th><th>Recall@10</th><th>MRR</th>
                        <th>Ctx Reduction%</th><th>Budget Adh.%</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(results.aggregated).map(([bid, agg]) => {
                        const sig = results.significance?.[bid];
                        return (
                          <tr key={bid} className={bid === "gcp_graphrag" ? "rb-row-highlight" : ""}>
                            <td>{BASELINE_ICONS[bid]} {agg.label}</td>
                            <td>{fmtCell(agg,"f1")}{sig?.stars}</td>
                            <td>{fmtCell(agg,"exact_match")}</td>
                            <td>{fmtCell(agg,"rouge_l")}</td>
                            <td>{fmtCell(agg,"recall@5")}</td>
                            <td>{fmtCell(agg,"recall@10")}</td>
                            <td>{fmtCell(agg,"mrr")}</td>
                            <td>{fmtCell(agg,"context_reduction")}</td>
                            <td>{fmtCell(agg,"budget_adherence")}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <div className="rb-hint">
                  * p&lt;0.05, ** p&lt;0.01, *** p&lt;0.001 — paired t-test on F1 vs. the strongest baseline.
                </div>
              </div>
            )}

            {ablResults && (
              <div className="rb-results-block">
                <div className="rb-results-header">
                  <div>
                    <div className="bm-overall-title">Ablation — {ablResults.dimension}</div>
                    <div className="bm-overall-sub">{ablResults.isolates}</div>
                  </div>
                  <div className="rb-export-btns">
                    <button className="bm-sel-btn" onClick={() => download(ablJob?.id, "csv")}>⬇ CSV</button>
                    <button className="bm-sel-btn" onClick={() => download(ablJob?.id, "markdown")}>⬇ MD</button>
                  </div>
                </div>
                <div className="rb-table-wrap">
                  <table className="rb-table">
                    <thead>
                      <tr><th>Value</th><th>F1</th><th>ROUGE-L</th><th>Recall@5</th><th>Ctx Reduction%</th></tr>
                    </thead>
                    <tbody>
                      {Object.entries(ablResults.aggregated).map(([val, agg]) => (
                        <tr key={val}>
                          <td>{val}</td>
                          <td>{fmtCell(agg,"f1")}</td>
                          <td>{fmtCell(agg,"rouge_l")}</td>
                          <td>{fmtCell(agg,"recall@5")}</td>
                          <td>{fmtCell(agg,"context_reduction")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
