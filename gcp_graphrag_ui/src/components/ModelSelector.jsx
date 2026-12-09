// src/components/ModelSelector.jsx — High Performance Edition
import { useState, useEffect, useRef } from "react";
import { api } from "../api/client";

// Context windows per generator
const CTX_MAP = {
  "tinyllama":      1020,  "phi3:mini":   3072,  "phi3":         4096,
  "phi3:medium":    4096,  "mistral":     8192,  "llama3":       8192,
  "llama3:70b":    32768,  "gemma2":      8192,  "deepseek-r1":  32768,
  "mixtral":       32768,  "command-r":  131072,  "stub":         4096,
};
const RAM_MAP = {
  "tinyllama": 0.6, "phi3:mini": 5, "phi3": 5.5, "phi3:medium": 9,
  "mistral": 5, "llama3": 6, "llama3:70b": 40, "gemma2": 6,
  "deepseek-r1": 8, "mixtral": 26, "command-r": 35, "stub": 0,
};

// Three presets for 64GB+GPU system
const PRESETS = [
  { id:"hp_gpu",    label:"🚀 High Performance", sublabel:"SOTA — 64GB + 8GB GPU",
    embedding:"bge-m3", generator:"mistral",  ctx:8192, ram:"~12 GB", color:"cyan", gpu:true },
  { id:"balanced",  label:"⚡ Balanced",          sublabel:"Quality + Speed",
    embedding:"bge-m3", generator:"phi3:mini",ctx:3072, ram:"~8 GB",  color:"violet", gpu:true },
  { id:"indian",    label:"🇮🇳 Indian Languages",  sublabel:"MuRIL + Mistral",
    embedding:"muril",  generator:"mistral",  ctx:8192, ram:"~10 GB", color:"green", gpu:true },
  { id:"paper",     label:"📄 Paper Baseline",     sublabel:"mDeBERTa-v3 + mBART",
    embedding:"mdeberta", generator:"mbart",  ctx:1020, ram:"~3.3 GB", color:"amber", gpu:true },
];

// Full embedding model list for 64GB system (used only until the server
// responds — after that, /models/config's list is authoritative).
const EMB_MODELS = [
  { id:"bge-m3",              name:"BAAI/bge-m3",           dim:1024, ram:"~2 GB",
    desc:"SOTA — 100+ langs, 1024-dim, 8192 token context", rec:true,  paper:false, gpu:true },
  { id:"muril",               name:"MuRIL (Google)",         dim:768,  ram:"~0.9 GB",
    desc:"17 Indian languages, cross-script transfers",       rec:false, paper:false, gpu:true },
  { id:"sentence-transformers",name:"mpnet-multilingual",    dim:768,  ram:"~0.4 GB",
    desc:"50+ languages, Windows-reliable fallback",          rec:false, paper:false, gpu:false },
  { id:"mdeberta",            name:"mDeBERTa-v3-base",       dim:768,  ram:"~0.9 GB",
    desc:"Paper proposed — 96 languages",                     rec:false, paper:true,  gpu:true },
  { id:"indic-bert",          name:"IndicBERT",               dim:768,  ram:"~0.5 GB",
    desc:"12 Indian scripts, lightweight",                    rec:false, paper:false, gpu:true },
  { id:"clip",                name:"CLIP ViT-L/14",           dim:768,  ram:"~1.5 GB",
    desc:"Shared text+image embedding space (genuine cross-modal retrieval)", rec:false, paper:false, gpu:true },
];

// Full generation model list for 64GB RAM + 8GB GPU
const GEN_MODELS = [
  { id:"mistral",     name:"Mistral 7B",       ctx:8192,  ram:5,   gpu:true,
    desc:"High quality, fast on GPU, multilingual",         rec:true,  paper:false },
  { id:"llama3",      name:"Llama3 8B",         ctx:8192,  ram:6,   gpu:true,
    desc:"Meta's best open model, excellent quality",       rec:false, paper:false },
  { id:"phi3:medium", name:"Phi3 Medium 14B",   ctx:4096,  ram:9,   gpu:true,
    desc:"Microsoft's 14B — needs ~10GB VRAM",              rec:false, paper:false },
  { id:"phi3:mini",   name:"Phi3 Mini 3.8B",    ctx:3072,  ram:5,   gpu:true,
    desc:"Fast, good Hindi/multilingual support — best for short factual queries", rec:false, paper:false },
  { id:"gemma2",      name:"Gemma2 9B",          ctx:8192,  ram:6,   gpu:true,
    desc:"Google's open model, strong reasoning",           rec:false, paper:false },
  { id:"deepseek-r1", name:"DeepSeek-R1",        ctx:32768, ram:8,   gpu:true,
    desc:"Reasoning model — best for complex/multi-hop queries", rec:false, paper:false },
  { id:"mixtral",     name:"Mixtral 8x7B",       ctx:32768, ram:26,  gpu:false,
    desc:"MOE architecture, massive context — best for complex/multi-hop queries", rec:false, paper:false },
  { id:"mbart",       name:"mBART-large-cc25",   ctx:1020,  ram:2.4, gpu:true,
    desc:"Paper proposed — multilingual seq2seq, runs in-process (no Ollama)", rec:false, paper:true  },
  { id:"stub",        name:"Stub (No LLM)",       ctx:4096,  ram:0,   gpu:false,
    desc:"Returns retrieved chunks — no generation",        rec:false, paper:false },
];

export default function ModelSelector({ config, onConfigChange }) {
  const [serverModels, setServerModels] = useState(null);
  const [device,       setDevice]       = useState(config.device || "cuda");
  const [active,       setActive]       = useState(null);   // { embedding_model, embedding_dim, generation_model }
  const [switching,    setSwitching]    = useState(false);
  const [switchJob,    setSwitchJob]    = useState(null);    // { status, progress, total, message }
  const [switchError,  setSwitchError]  = useState(null);
  const pollRef = useRef(null);

  function refreshModels() {
    api.getModelConfig().then(d => {
      setServerModels(d);
      if (d && d.active) setActive(d.active);
    }).catch(() => {});
  }

  useEffect(() => {
    refreshModels();
    return () => { if (pollRef.current) clearInterval(pollRef.current); };
  }, []);

  function applyPreset(p) {
    onConfigChange("embedding_model", p.embedding);
    onConfigChange("generator_model", p.generator);
    onConfigChange("context_length",  p.ctx);
    onConfigChange("device",          p.gpu ? "cuda" : "cpu");
    setDevice(p.gpu ? "cuda" : "cpu");
  }

  function setGen(id) {
    onConfigChange("generator_model", id);
    onConfigChange("context_length",  CTX_MAP[id] || 4096);
  }

  function setEmb(id) {
    onConfigChange("embedding_model", id);
  }

  function toggleDevice(d) {
    setDevice(d);
    onConfigChange("device", d);
  }

  function toggleAutoSelect() {
    onConfigChange("auto_select", !config.auto_select);
  }

  function applyAndReindex() {
    if (switching) return;
    setSwitchError(null);
    setSwitching(true);
    setSwitchJob({ status: "queued", progress: 0, total: 0, message: "Starting…" });

    api.switchEmbeddingModel(config.embedding_model)
      .then(({ job_id }) => {
        pollRef.current = setInterval(() => {
          api.getModelJob(job_id).then(job => {
            setSwitchJob(job);
            if (job.status === "done" || job.status === "error") {
              clearInterval(pollRef.current);
              setSwitching(false);
              if (job.status === "error") {
                setSwitchError(job.error || "Reindex failed");
              } else {
                refreshModels();
              }
            }
          }).catch(() => {
            clearInterval(pollRef.current);
            setSwitching(false);
            setSwitchError("Lost connection while polling reindex progress");
          });
        }, 1200);
      })
      .catch(e => {
        setSwitching(false);
        setSwitchError(e.message || "Could not start reindex");
      });
  }

  const activePreset = PRESETS.find(
    p => p.embedding === config.embedding_model &&
         p.generator === config.generator_model
  );

  const embList = serverModels?.embedding_models  || EMB_MODELS;
  const genList = serverModels?.generation_models || GEN_MODELS;
  const activeEmbeddingId = active?.embedding_model;
  const embeddingMismatch = activeEmbeddingId && activeEmbeddingId !== config.embedding_model;
  const activeEmbeddingLabel = embList.find(m => m.id === activeEmbeddingId)?.label
    || embList.find(m => m.id === activeEmbeddingId)?.name || activeEmbeddingId;

  return (
    <>
      {/* ── Device toggle ── */}
      <div className="sidebar-section">
        <div className="sidebar-label">Compute Device</div>
        <div className="device-toggle">
          <button
            className={`device-btn ${device === "cuda" ? "device-active-gpu" : ""}`}
            onClick={() => toggleDevice("cuda")}
            title="NVIDIA GPU — faster generation and embedding">
            <span className="device-icon">⚡</span>
            <span className="device-label">GPU  (CUDA)</span>
            <span className="device-sub">8 GB VRAM</span>
          </button>
          <button
            className={`device-btn ${device === "cpu" ? "device-active-cpu" : ""}`}
            onClick={() => toggleDevice("cpu")}
            title="CPU only — slower but always available">
            <span className="device-icon">🖥</span>
            <span className="device-label">CPU  only</span>
            <span className="device-sub">64 GB RAM</span>
          </button>
        </div>
      </div>

      <hr className="divider"/>

      {/* ── Presets ── */}
      <div className="sidebar-section">
        <div className="sidebar-label">Quick Presets</div>
        <div className="preset-grid">
          {PRESETS.map(p => (
            <button key={p.id}
              className={`preset-btn preset-${p.color} ${activePreset?.id === p.id ? "preset-active" : ""}`}
              onClick={() => applyPreset(p)}>
              <span className="preset-label">{p.label}</span>
              <span className="preset-sublabel">{p.sublabel}</span>
              <span className="preset-ram">{p.ram} {p.gpu ? "· GPU" : "· CPU"}</span>
            </button>
          ))}
        </div>
        {activePreset && (
          <div className="preset-active-note">✓ {activePreset.label} preset active</div>
        )}
      </div>

      <hr className="divider"/>

      {/* ── Embedding model ── */}
      <div className="sidebar-section">
        <div className="sidebar-label">Embedding Model</div>
        <div className="rb-hint" style={{marginBottom: 6}}>
          Corpus is currently indexed with: <strong>{activeEmbeddingLabel || "loading…"}</strong>
        </div>
        {embList.map(m => {
          const disabled = m.gpu && device === "cpu" && m.id !== "sentence-transformers";
          return (
            <div key={m.id}
              className={`model-option ${config.embedding_model === m.id ? "model-selected" : ""} ${disabled ? "model-disabled" : ""}`}
              onClick={() => !disabled && setEmb(m.id)}
              title={disabled ? "Requires GPU — switch device to CUDA" : m.desc}>
              <div className="model-option-top">
                <span className="model-name">{m.name || m.label}</span>
                <span className="model-dim">{m.dim}d</span>
                {(m.rec ?? m.recommended)    && <span className="model-badge-rec">✓ rec</span>}
                {m.paper  && <span className="model-badge-paper">paper</span>}
                {m.gpu    && <span className="model-badge-gpu">GPU</span>}
              </div>
              <div className="model-desc">{m.desc}</div>
              <div className="model-ctx">{m.ram || m.ram_gb + " GB"} RAM</div>
            </div>
          );
        })}

        {/* Switching embedding models re-embeds the WHOLE corpus (different
            models produce different-dimension vectors — see
            corpus/reindex.py) — this is deliberately NOT instant, unlike
            the generation model below. */}
        {embeddingMismatch && !switching && (
          <div className="rb-hint-warn" style={{marginTop: 8}}>
            Selected <strong>{config.embedding_model}</strong> but the corpus is still
            indexed with <strong>{activeEmbeddingId}</strong>. Queries will keep using{" "}
            {activeEmbeddingId} until you apply this — it re-embeds every document.
            <button className="rb-btn-secondary" style={{marginTop: 6, width: "100%"}}
              onClick={applyAndReindex}>
              ⟳ Apply &amp; Reindex Corpus
            </button>
          </div>
        )}
        {switching && switchJob && (
          <div className="rb-status-row" style={{marginTop: 8}}>
            <span className="rb-chip">
              Reindexing… {switchJob.progress ?? 0}%
              {switchJob.total ? ` (${switchJob.message || ""})` : ""}
            </span>
          </div>
        )}
        {switchError && (
          <div className="rb-hint-warn" style={{marginTop: 8}}>⚠ {switchError}</div>
        )}
      </div>

      <hr className="divider"/>

      {/* ── Generation model ── */}
      <div className="sidebar-section">
        <div className="sidebar-label">Generation Model</div>

        <label className="rb-hint" style={{display:"flex", alignItems:"center", gap:6, marginBottom: 8, cursor:"pointer"}}>
          <input type="checkbox" checked={!!config.auto_select} onChange={toggleAutoSelect} />
          <span>
            <strong>Auto-select</strong> from query language + complexity
            {config.auto_select && " (overrides the choice below per query)"}
          </span>
        </label>

        {genList.map(m => {
          const needsGpu  = m.gpu && (m.ram > 10 || m.ram_gb > 10);
          const disabled  = needsGpu && device === "cpu";
          return (
            <div key={m.id}
              className={`model-option ${config.generator_model === m.id ? "model-selected" : ""} ${disabled ? "model-disabled" : ""} ${config.auto_select ? "model-auto-dimmed" : ""}`}
              onClick={() => !disabled && setGen(m.id)}
              title={disabled ? `Requires GPU — ${m.ram || m.ram_gb}GB VRAM needed` : m.desc}>
              <div className="model-option-top">
                <span className="model-name">{m.name || m.label}</span>
                {(m.rec ?? m.recommended)   && <span className="model-badge-rec">✓ rec</span>}
                {m.paper && <span className="model-badge-paper">paper</span>}
                {m.gpu   && <span className="model-badge-gpu">GPU</span>}
                <span className="model-ram">{(m.ram ?? m.ram_gb) > 0 ? `${m.ram ?? m.ram_gb}GB` : "free"}</span>
              </div>
              <div className="model-desc">{m.desc}</div>
              <div className="model-ctx">
                ctx: {(m.ctx || m.context || 4096).toLocaleString()} tokens
              </div>
            </div>
          );
        })}

        {/* Context window display + adjuster */}
        <div className="ctx-adjuster">
          <div className="ctx-adjuster-label">
            Context window
            <span className="ctx-value">{(config.context_length || 4096).toLocaleString()}</span>
            tokens
          </div>
          <input type="range" className="ctx-slider"
            min={512} max={CTX_MAP[config.generator_model] || 8192}
            step={256}
            value={config.context_length || 4096}
            onChange={e => onConfigChange("context_length", parseInt(e.target.value))}
          />
          <div className="ctx-marks">
            <span>512</span>
            <span>{Math.round((CTX_MAP[config.generator_model] || 8192) / 2).toLocaleString()}</span>
            <span>{(CTX_MAP[config.generator_model] || 8192).toLocaleString()}</span>
          </div>
        </div>
      </div>
    </>
  );
}
