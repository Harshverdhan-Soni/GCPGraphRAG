// src/components/BenchmarkPanel.jsx
import { useState, useRef } from "react";
import { api } from "../api/client";

const BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

const BENCHMARKS = [
  { id:"niah",      label:"1. Needle in Haystack",  desc:"Find specific facts in corpus",            icon:"🔍" },
  { id:"beir",      label:"2. BeIR Retrieval",       desc:"Zero-shot keyword retrieval precision",    icon:"📚" },
  { id:"frames",    label:"3. FRAMES Multi-hop",     desc:"Combine facts from multiple docs",          icon:"🔗" },
  { id:"ragtruth",  label:"4. RAGTruth Faithfulness",desc:"Hallucination detection & faithfulness",   icon:"✅" },
  { id:"ruler",     label:"5. RULER Multi-needle",   desc:"Recall multiple facts in one query",       icon:"📐" },
  { id:"mmneedle",  label:"6. MMNeedle Multimodal",  desc:"Retrieve image OCR facts via text",        icon:"🖼️" },
  { id:"fever",     label:"7. FEVER Fact Verify",    desc:"Support/Refute claim classification",      icon:"⚖️" },
  { id:"gcp",       label:"GCP Metrics",             desc:"Token reduction & graph efficiency",       icon:"📊" },
];

const GRADE_COLOR = {
  "A+":"#34d399","A":"#34d399","B":"#38bdf8","C":"#fbbf24","D":"#f97316","F":"#f87171"
};

export default function BenchmarkPanel({ config, onClose }) {
  const [selected,  setSelected]  = useState(["niah","beir","fever","ragtruth"]);
  const [running,   setRunning]   = useState(false);
  const [results,   setResults]   = useState(null);
  const [log,       setLog]       = useState([]);
  const [progress,  setProgress]  = useState(0);
  const [current,   setCurrent]   = useState("");
  const abortRef = useRef(null);

  function toggleBenchmark(id) {
    setSelected(prev =>
      prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]
    );
  }

  function selectAll()  { setSelected(BENCHMARKS.map(b => b.id)); }
  function selectNone() { setSelected([]); }

  async function runBenchmarks() {
    if (selected.length === 0) return;
    setRunning(true); setResults(null); setLog([]); setProgress(0);

    const allResults = [];
    for (let i = 0; i < selected.length; i++) {
      const bm = selected[i];
      const bmDef = BENCHMARKS.find(b => b.id === bm);
      setCurrent(bmDef?.label || bm);
      setProgress(Math.round((i / selected.length) * 100));
      addLog(`Running ${bmDef?.label}...`, "info");

      const result = await runSingleBenchmark(bm);
      allResults.push(result);
      addLog(`${bmDef?.label}: ${getScore(result)}%`, result.error ? "error" : "ok");
    }

    setProgress(100);
    setCurrent("Complete");
    setResults(allResults);
    setRunning(false);
  }

  function addLog(msg, type = "info") {
    setLog(prev => [...prev.slice(-50), { msg, type, ts: new Date().toLocaleTimeString() }]);
  }

  async function runSingleBenchmark(bmId) {
    // Build test cases per benchmark
    const testCases = getTestCases(bmId);
    const scores = [];
    const cases  = [];

    for (const tc of testCases) {
      const t0 = Date.now();
      try {
        const payload = {
          query: tc.query,
          lang:  tc.lang || "en",
          config: {
            relevance_weight:  0.55,
            coherence_weight:  0.30,
            provenance_weight: 0.15,
            top_k:             config.top_k || 8,
            context_length:    config.context_length || 4096,
            embedding_model:   config.embedding_model || "bge-m3",
            generator_model:   config.generator_model || "mistral",
            device:            config.device || "cuda",
            edge_threshold:    0.35,
            num_gat_layers:    2,
            // Benchmarks must actually test whatever model is selected in
            // the sidebar, not silently fall back to whatever the corpus
            // happens to be indexed with (that used to happen silently —
            // see server.py's _build_pipeline docstring). This makes the
            // backend perform a real reindex on the first mismatch it sees
            // in this run; subsequent test cases in the same run are then
            // already a match, so no repeated re-embedding cost.
            allow_auto_reindex: true,
          }
        };

        // Stream the pipeline. onEvent surfaces intermediate SSE stages
        // (like an auto-reindex kicking in) to the run log instead of the
        // UI just looking stalled while the corpus re-embeds in the
        // background thread.
        const result = await streamQuery(payload, (stage, msg) => {
          if (stage === "info" || stage === "warning") addLog(msg, stage === "warning" ? "error" : "info");
        });
        const resp   = (result?.response || "").toLowerCase();
        const ev     = result?.pruned_evidence || [];
        const ts     = result?.token_stats || {};
        const gs     = result?.graph_stats || {};
        const latency = (Date.now() - t0) / 1000;

        const score = computeScore(bmId, tc, resp, ev, ts, gs);
        scores.push(score);
        cases.push({ query: tc.query, score, latency,
                     expected: tc.expected, response: result?.response?.slice(0,200) });
      } catch (e) {
        scores.push(0);
        cases.push({ query: tc.query, score: 0, error: e.message });
      }
    }

    const avg = scores.reduce((a,b)=>a+b,0) / Math.max(scores.length,1);
    return { benchmark: bmId, score: avg, cases };
  }

  async function streamQuery(payload, onEvent) {
    return new Promise((resolve, reject) => {
      fetch(`${BASE}/run/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }).then(res => {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        function pump() {
          reader.read().then(({done, value}) => {
            if (done) { resolve(null); return; }
            buf += decoder.decode(value, {stream:true});
            const parts = buf.split("\n\n"); buf = parts.pop();
            for (const part of parts) {
              const line = part.replace(/^data:\s*/,"").trim();
              if (!line) continue;
              try {
                const msg = JSON.parse(line);
                if (msg.stage === "done") {
                  let r = msg.message;
                  if (typeof r === "string") r = JSON.parse(r);
                  resolve(r); return;
                }
                if (msg.stage === "error") { resolve(null); return; }
                if (onEvent && (msg.stage === "info" || msg.stage === "warning")) {
                  onEvent(msg.stage, msg.message);
                }
              } catch(_) {}
            }
            pump();
          }).catch(reject);
        }
        pump();
      }).catch(reject);
    });
  }

  function getTestCases(bmId) {
    const cases = {
      niah: [
        {query:"What weight of drone requires Remote ID in India?", expected:["250","gram"], lang:"en"},
        {query:"Where is CDAC CINE located?", expected:["Guwahati","Assam"], lang:"en"},
        {query:"What is UAOP full form?", expected:["Unmanned Aircraft Operator"], lang:"en"},
        {query:"भारत में ड्रोन रिमोट आईडी नियम क्या है?", expected:["250","ग्राम","डिजिटल"], lang:"hi"},
      ],
      beir: [
        {query:"What are drone regulations in India?", keywords:["drone","DGCA","regulation","UAV"]},
        {query:"Explain machine learning types", keywords:["supervised","unsupervised","reinforcement"]},
        {query:"What AI tools help nurses?", keywords:["AI","nurse","clinical","diagnostic"]},
        {query:"What is quantum computing at CDAC?", keywords:["quantum","algorithm","computing"]},
      ],
      frames: [
        {query:"What drone weight triggers Remote ID AND what platform handles registration?",
         facts:["250","Digital Sky"]},
        {query:"Where is CDAC CINE and what department does the technical assistant work in?",
         facts:["Guwahati","Quantum"]},
        {query:"How does GAT work and what problem does it solve in RAG?",
         facts:["attention","importance","evidence"]},
      ],
      ragtruth: [
        {query:"What are drone weight categories in India?",
         traps:["10kg","50kg","annual fee"], grounded:["micro","small","medium","large"]},
        {query:"What AI tools help detect sepsis in hospitals?",
         traps:["surgery robot","space station"], grounded:["sepsis","predict","AI"]},
        {query:"Explain GAT in GCP-GraphRAG",
         traps:["blockchain","SQL","random forest"], grounded:["attention","graph","node"]},
      ],
      ruler: [
        {query:"List all drone weight categories and no-fly zone distances",
         needles:["nano","250","micro","small","25","medium","5 km","3 km"]},
        {query:"What are all CDAC CINE research areas?",
         needles:["Quantum","AI","Biometric","IoT","HPC"]},
      ],
      mmneedle: [
        {query:"What organisation name is on the visiting card?", expected:["CDAC","Centre"]},
        {query:"What technology department is mentioned on the visiting card?",expected:["Quantum","AI"]},
      ],
      fever: [
        {query:"True or false: Drones below 250g require Remote ID in India.",
         label:"REFUTED", refWords:["no","false","not","below","above","only"]},
        {query:"True or false: UAOP is required for commercial drone operations.",
         label:"SUPPORTED", supWords:["yes","true","correct","required","mandatory"]},
        {query:"True or false: CDAC CINE is in Mumbai.",
         label:"REFUTED", refWords:["no","false","not","guwahati","assam"]},
        {query:"True or false: Agricultural drones can fly in Green Zones without permission.",
         label:"SUPPORTED", supWords:["yes","true","correct","without","permitted"]},
        {query:"True or false: AI can predict sepsis 12 hours before clinical signs.",
         label:"SUPPORTED", supWords:["yes","true","correct","12","hours"]},
      ],
      gcp: [
        {query:"What are drone regulations in India?"},
        {query:"Explain machine learning and AI"},
        {query:"What does CDAC CINE research?"},
      ],
    };
    return cases[bmId] || [];
  }

  function computeScore(bmId, tc, resp, ev, ts, gs) {
    const norm = s => s.toLowerCase().replace(/[^\w\s]/g,"").trim();
    const contains = (text, term) => norm(text).includes(norm(term));

    if (bmId === "niah") {
      return (tc.expected || []).some(e => contains(resp, e)) ? 1.0 : 0.0;
    }
    if (bmId === "beir") {
      const evText = ev.map(e=>e.content||"").join(" ").toLowerCase();
      const hits = (tc.keywords||[]).filter(k => evText.includes(k.toLowerCase()));
      return hits.length / Math.max((tc.keywords||[]).length, 1);
    }
    if (bmId === "frames") {
      const found = (tc.facts||[]).filter(f => contains(resp, f));
      return found.length / Math.max((tc.facts||[]).length, 1);
    }
    if (bmId === "ragtruth") {
      const evTexts = ev.map(e=>e.content||"").join(" ");
      const rToks = new Set(norm(resp).split(/\s+/));
      const evToks = new Set(norm(evTexts).split(/\s+/));
      const stopwords = new Set(["the","a","an","is","are","was","were","of","in","to","and","or","not","it","this","that"]);
      const rFiltered = [...rToks].filter(t => !stopwords.has(t));
      const supported = rFiltered.filter(t => evToks.has(t)).length;
      return rFiltered.length > 0 ? supported / rFiltered.length : 1.0;
    }
    if (bmId === "ruler") {
      const found = (tc.needles||[]).filter(n => contains(resp, n));
      return found.length / Math.max((tc.needles||[]).length, 1);
    }
    if (bmId === "mmneedle") {
      const found = (tc.expected||[]).filter(e => contains(resp, e));
      return found.length / Math.max((tc.expected||[]).length, 1);
    }
    if (bmId === "fever") {
      const supScore = (tc.supWords||[]).filter(w => resp.includes(w)).length;
      const refScore = (tc.refWords||[]).filter(w => resp.includes(w)).length;
      const pred = supScore > refScore ? "SUPPORTED" : refScore > supScore ? "REFUTED" : "NEI";
      return pred === tc.label ? 1.0 : 0.0;
    }
    if (bmId === "gcp") {
      const budget = ts.token_budget || 1;
      const used   = ts.tokens_used  || 0;
      const reduction = ts.reduction_ratio || 0;
      return (reduction > 0.1) ? 0.8 + Math.min(reduction, 0.2) : 0.3;
    }
    return 0.5;
  }

  function getScore(result) {
    return result ? (result.score * 100).toFixed(1) : "0.0";
  }

  function computeOverall() {
    if (!results || results.length === 0) return 0;
    return results.reduce((a,r) => a + (r.score||0), 0) / results.length;
  }

  function getGrade(score) {
    if (score >= 0.9) return "A+";
    if (score >= 0.8) return "A";
    if (score >= 0.7) return "B";
    if (score >= 0.6) return "C";
    if (score >= 0.4) return "D";
    return "F";
  }

  const overall = computeOverall();
  const grade   = getGrade(overall);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal bm-modal" onClick={e=>e.stopPropagation()}>

        {/* Header */}
        <div className="modal-header">
          <span className="modal-title">🧪 Benchmark Suite</span>
          <span className="modal-badge">7 RAG Tests</span>
          <div style={{marginLeft:"auto",display:"flex",gap:6,alignItems:"center"}}>
            {config.embedding_model && (
              <span className="bm-model-chip">{config.embedding_model}</span>
            )}
            {config.generator_model && (
              <span className="bm-model-chip bm-gen-chip">{config.generator_model}</span>
            )}
            <button className="modal-close" onClick={onClose}>✕</button>
          </div>
        </div>

        <div className="bm-layout">
          {/* Left: benchmark selector */}
          <div className="bm-sidebar">
            <div className="bm-sidebar-header">
              <span className="bm-sidebar-title">Select Tests</span>
              <div style={{display:"flex",gap:4}}>
                <button className="bm-sel-btn" onClick={selectAll}>All</button>
                <button className="bm-sel-btn" onClick={selectNone}>None</button>
              </div>
            </div>

            {BENCHMARKS.map(bm => (
              <label key={bm.id} className={"bm-item" + (selected.includes(bm.id)?" bm-item-selected":"")}>
                <input type="checkbox" checked={selected.includes(bm.id)}
                  onChange={() => toggleBenchmark(bm.id)} style={{display:"none"}}/>
                <span className="bm-item-icon">{bm.icon}</span>
                <span className="bm-item-body">
                  <span className="bm-item-label">{bm.label}</span>
                  <span className="bm-item-desc">{bm.desc}</span>
                </span>
                <span className={"bm-check" + (selected.includes(bm.id)?" bm-check-on":"")}>
                  {selected.includes(bm.id) ? "✓" : "○"}
                </span>
              </label>
            ))}

            <button
              className="bm-run-btn"
              onClick={runBenchmarks}
              disabled={running || selected.length === 0}>
              {running
                ? <><span className="spinner-sm"/> Running {current}…</>
                : `▶ Run ${selected.length} Test${selected.length!==1?"s":""}`}
            </button>
          </div>

          {/* Right: results */}
          <div className="bm-results-area">
            {/* Progress */}
            {running && (
              <div className="bm-progress-wrap">
                <div className="bm-progress-header">
                  <span className="bm-progress-label">{current}</span>
                  <span className="bm-progress-pct">{progress}%</span>
                </div>
                <div className="bm-progress-track">
                  <div className="bm-progress-fill" style={{width:progress+"%"}}/>
                </div>
              </div>
            )}

            {/* Overall score */}
            {results && (
              <div className="bm-overall">
                <div className="bm-grade-circle" style={{borderColor:GRADE_COLOR[grade]||"#94a3b8"}}>
                  <span className="bm-grade" style={{color:GRADE_COLOR[grade]||"#94a3b8"}}>{grade}</span>
                  <span className="bm-grade-pct">{(overall*100).toFixed(1)}%</span>
                </div>
                <div className="bm-overall-detail">
                  <div className="bm-overall-title">Overall Score</div>
                  <div className="bm-overall-sub">
                    {results.length} benchmark{results.length!==1?"s":""} · {config.embedding_model} + {config.generator_model}
                  </div>
                  <div className="bm-result-grid">
                    {results.map(r => {
                      const bm  = BENCHMARKS.find(b=>b.id===r.benchmark);
                      const pct = (r.score*100).toFixed(0);
                      const col = r.score>=0.7 ? "var(--accent3)" : r.score>=0.4 ? "var(--accent4)" : "#f87171";
                      return (
                        <div key={r.benchmark} className="bm-result-item">
                          <span className="bm-result-icon">{bm?.icon||"📊"}</span>
                          <span className="bm-result-name">{bm?.label?.split(".")[1]?.trim()||r.benchmark}</span>
                          <div className="bm-result-bar-wrap">
                            <div className="bm-result-bar" style={{width:pct+"%",background:col}}/>
                          </div>
                          <span className="bm-result-pct" style={{color:col}}>{pct}%</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}

            {/* Log */}
            <div className="bm-log">
              {log.length === 0 && !running && !results && (
                <div className="bm-log-empty">
                  Select benchmarks and click ▶ Run to start evaluation
                </div>
              )}
              {log.map((l,i) => (
                <div key={i} className={"bm-log-line bm-log-"+l.type}>
                  <span className="bm-log-ts">{l.ts}</span>
                  <span>{l.type==="ok"?"✓":l.type==="error"?"✗":"→"} {l.msg}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
