// src/components/IngestMonitor.jsx
import { useEffect, useState, useRef } from "react";

const BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

export default function IngestMonitor() {
  const [prog,     setProg]     = useState(null);
  const [showErr,  setShowErr]  = useState(false);
  const modalRef = useRef(null);

  useEffect(() => {
    const es = new EventSource(`${BASE}/ingest/stream`);
    es.onmessage = e => setProg(JSON.parse(e.data));
    es.onerror   = () => {};
    return () => es.close();
  }, []);

  // Close error modal on outside click
  useEffect(() => {
    if (!showErr) return;
    const handler = (e) => {
      if (modalRef.current && !modalRef.current.contains(e.target)) {
        setShowErr(false);
      }
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [showErr]);

  if (!prog) return null;

  const total   = (prog.done || 0) + (prog.failed || 0) + (prog.queued || 0);
  const pct     = total > 0 ? Math.round(((prog.done || 0) / total) * 100) : 0;
  const busy    = !!prog.current || (prog.queued > 0);
  const hasErr  = (prog.errors?.length || 0) > 0;

  return (
    <>
      {/* Inline chip in header */}
      <div className="ingest-chip">
        <div className="ingest-pip" title={busy ? "Ingesting…" : "Idle"} style={{
          background: busy ? "var(--accent3)" : "var(--text-faint)",
          boxShadow:  busy ? "0 0 6px var(--accent3)" : "none",
        }}/>
        <div className="ingest-progress-wrap">
          <div className="ingest-progress-fill" style={{ width: pct + "%" }}/>
        </div>
        <span className="ingest-count-text">
          {prog.done || 0}/{total}
          {prog.failed > 0 && (
            <span className="ingest-fail-count"> · {prog.failed} err</span>
          )}
        </span>
        {busy && <span className="ingest-busy-dot"/>}
        {hasErr && (
          <button
            className="ingest-err-pill"
            onClick={() => setShowErr(true)}
            title="Click to view ingestion errors">
            ⚠ {prog.errors.length} error{prog.errors.length !== 1 ? "s" : ""}
          </button>
        )}
      </div>

      {/* Error modal — contained popup, not full-screen overlay */}
      {showErr && hasErr && (
        <div className="ingest-err-backdrop">
          <div className="ingest-err-modal" ref={modalRef}>
            <div className="ingest-err-header">
              <span className="ingest-err-title">
                ⚠ Ingestion Errors ({prog.errors.length})
              </span>
              <button
                className="ingest-err-close"
                onClick={() => setShowErr(false)}>
                ✕
              </button>
            </div>
            <div className="ingest-err-body">
              {prog.errors.map((e, i) => (
                <div key={i} className="ingest-err-row">
                  <div className="ingest-err-file">
                    {String(e.file || "").split(/[/\\]/).pop()}
                  </div>
                  <div className="ingest-err-msg">{e.error}</div>
                </div>
              ))}
            </div>
            <div className="ingest-err-footer">
              <span className="ingest-err-hint">
                Dimension mismatch? Wipe corpus/data/ and re-ingest.
              </span>
              <button
                className="ingest-err-close-btn"
                onClick={() => setShowErr(false)}>
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
