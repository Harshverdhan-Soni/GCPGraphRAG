// src/components/ReportModal.jsx
import { useState } from "react";
import { api } from "../api/client";

export default function ReportModal({ result, query, config, onClose }) {
  const [md,         setMd]         = useState("");
  const [loading,    setLoading]    = useState(false);
  const [pdfLoading, setPdfLoading] = useState(false);
  const [error,      setError]      = useState(null);
  const [generated,  setGenerated]  = useState(false);

  // ── Generate report ───────────────────────────────────────────────
  async function generate() {
    setLoading(true);
    setError(null);
    try {
      // Build payload — handle both flat and nested result formats
      const payload = {
        query:       query || "",
        response:    result?.response    || "",
        metrics:     result?.metrics     || {},
        token_stats: result?.token_stats || {},
        graph_stats: result?.graph_stats || {},
        latency_ms:  result?.latency_ms  || 0,
        corpus_size: result?.corpus_size || 0,
        config:      config              || {},
        result:      result              || {},
      };

      const res = await api.generateReport(payload);

      if (!res || !res.markdown) {
        throw new Error("Server returned empty report. Check server logs.");
      }
      setMd(res.markdown);
      setGenerated(true);
    } catch (e) {
      setError(e.message || "Report generation failed — check server is running");
    } finally {
      setLoading(false);
    }
  }

  // ── Download .md file ─────────────────────────────────────────────
  function downloadMd() {
    try {
      const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
      const url  = URL.createObjectURL(blob);
      const a    = document.createElement("a");
      a.href     = url;
      a.download = "GCPGraphRAG_Report_" + Date.now() + ".md";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (e) {
      setError("Download failed: " + e.message);
    }
  }

  // ── Copy to clipboard ─────────────────────────────────────────────
  function copyToClipboard() {
    navigator.clipboard.writeText(md)
      .then(() => alert("Copied to clipboard!"))
      .catch(() => setError("Clipboard copy failed — try Download .md instead"));
  }

  // ── PDF via print ─────────────────────────────────────────────────
  function downloadPdf() {
    setPdfLoading(true);
    try {
      const html = mdToHtml(md);
      const win  = window.open("", "_blank", "width=900,height=700");
      if (!win) {
        setError("Popup blocked — allow popups for this site to use PDF export");
        setPdfLoading(false);
        return;
      }
      win.document.write(PDF_HTML_TEMPLATE.replace("{{BODY}}", html));
      win.document.close();
      setTimeout(() => {
        win.focus();
        win.print();
        setPdfLoading(false);
      }, 800);
    } catch (e) {
      setError("PDF failed: " + e.message);
      setPdfLoading(false);
    }
  }

  // ── Render ────────────────────────────────────────────────────────
  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal report-modal" onClick={e => e.stopPropagation()}>

        <div className="modal-header">
          <span className="modal-title">Research Report</span>
          <span className="modal-badge">GCP-GraphRAG v2.0</span>
          <button className="modal-close" onClick={onClose}>✕</button>
        </div>

        {error && (
          <div className="modal-error" style={{ padding: "10px 16px", fontSize: "13px" }}>
            ⚠ {error}
            <button
              onClick={() => setError(null)}
              style={{ marginLeft: 10, fontSize: 11, cursor: "pointer",
                       background: "none", border: "none", color: "inherit" }}>
              dismiss ✕
            </button>
          </div>
        )}

        {!generated ? (
          <div className="report-intro">
            <div className="report-intro-icon">📄</div>
            <div className="report-intro-title">Generate Evaluation Report</div>
            <div className="report-intro-desc">Creates a structured report including:</div>
            <div className="report-checklist">
              {[
                "Pipeline configuration (embedding + generation model)",
                "Evaluation metrics — F1, ROUGE-L, Recall@5",
                "Comparison with Naive RAG, Dense RAG, GraphRAG baselines",
                "Token budget and context reduction statistics",
                "Graph density and evidence structure metrics",
                "Generated response and top evidence",
                "Key findings summary",
              ].map((item, i) => (
                <div key={i} className="report-check-item">
                  <span className="report-check-icon">✓</span>
                  <span>{item}</span>
                </div>
              ))}
            </div>
            <button
              className="report-generate-btn"
              onClick={generate}
              disabled={loading}>
              {loading
                ? <><span className="spinner-sm"/> Generating report…</>
                : "Generate Report"}
            </button>
          </div>
        ) : (
          <>
            {/* Action buttons */}
            <div className="report-actions">
              <button className="report-action-btn" onClick={downloadMd}
                title="Download as Markdown file">
                ⬇ Download .md
              </button>
              <button className="report-action-btn report-pdf-btn"
                onClick={downloadPdf} disabled={pdfLoading}
                title="Open print dialog to save as PDF">
                {pdfLoading
                  ? <><span className="spinner-sm"/> Preparing…</>
                  : "🖨 PDF / Print"}
              </button>
              <button className="report-action-btn" onClick={copyToClipboard}
                title="Copy markdown to clipboard">
                ⎘ Copy
              </button>
              <button className="report-action-btn report-regen-btn"
                onClick={() => { setGenerated(false); setMd(""); }}
                title="Regenerate report">
                ↺ Regenerate
              </button>
            </div>

            {/* Report preview */}
            <div className="report-body">
              <pre className="report-content">{md}</pre>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

// ── PDF HTML template ─────────────────────────────────────────────
const PDF_HTML_TEMPLATE = `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>GCP-GraphRAG Research Report</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 12px; line-height: 1.7;
      color: #111827; background: #fff;
      padding: 36px 52px; max-width: 840px; margin: 0 auto;
    }
    h1 { font-size: 24px; color: #0c447c; font-weight: 700;
         border-bottom: 2px solid #0c447c; padding-bottom: 10px;
         margin-bottom: 24px; }
    h2 { font-size: 16px; color: #1e3a5f; font-weight: 600;
         border-bottom: 1px solid #dde1ea; padding-bottom: 5px;
         margin: 28px 0 12px; }
    h3 { font-size: 13px; color: #374151; font-weight: 600;
         margin: 18px 0 8px; }
    p  { margin-bottom: 10px; }
    table { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 11px; }
    th { background: #e6f1fb; color: #0c447c; text-align: left;
         padding: 7px 10px; border: 1px solid #c0d4ea; font-weight: 600; }
    td { padding: 6px 10px; border: 1px solid #dde1ea; }
    tr:nth-child(even) td { background: #f8fafd; }
    code { font-family: 'Consolas', monospace; font-size: 10px;
           background: #f3f4f6; padding: 1px 5px; border-radius: 3px; }
    pre  { font-family: 'Consolas', monospace; font-size: 10px;
           background: #1e1e2e; color: #cdd6f4; padding: 14px;
           border-radius: 6px; margin: 12px 0; white-space: pre-wrap; }
    blockquote { border-left: 3px solid #0c447c; margin: 12px 0;
                 padding: 6px 14px; color: #374151; background: #f0f6ff;
                 border-radius: 0 4px 4px 0; }
    strong { color: #0c447c; }
    hr { border: none; border-top: 1px solid #dde1ea; margin: 24px 0; }
    .footer { margin-top: 36px; font-size: 10px; color: #9ca3af;
              border-top: 1px solid #dde1ea; padding-top: 10px;
              text-align: center; }
    @media print {
      body { padding: 16px 24px; }
      pre  { background: #f3f4f6 !important; color: #111 !important; }
    }
  </style>
</head>
<body>
{{BODY}}
<div class="footer">Generated by GCP-GraphRAG Research Platform &mdash;
Graph Context Pruning for Multilingual Multimodal RAG</div>
</body>
</html>`;

// ── Markdown → HTML ───────────────────────────────────────────────
function mdToHtml(md) {
  const lines = md.split("\n");
  const out   = [];
  let   inPre = false;

  for (const line of lines) {
    if (line.startsWith("```")) {
      inPre = !inPre;
      out.push(inPre ? "<pre>" : "</pre>");
      continue;
    }
    if (inPre) { out.push(esc(line)); continue; }

    if (line.startsWith("# "))  { out.push("<h1>" + esc(line.slice(2))  + "</h1>"); continue; }
    if (line.startsWith("## ")) { out.push("<h2>" + esc(line.slice(3))  + "</h2>"); continue; }
    if (line.startsWith("### ")){ out.push("<h3>" + esc(line.slice(4))  + "</h3>"); continue; }
    if (line.startsWith("---")) { out.push("<hr/>"); continue; }
    if (line.startsWith("> "))  { out.push("<blockquote>" + fmt(line.slice(2)) + "</blockquote>"); continue; }

    if (line.startsWith("|")) {
      if (line.includes("---")) continue;
      const cells = line.split("|").filter((_, i, a) => i > 0 && i < a.length - 1);
      const isHeader = cells.some(c => c.trim().startsWith("**"));
      const tag = isHeader ? "th" : "td";
      out.push("<tr>" + cells.map(c =>
        "<" + tag + ">" + fmt(c.trim()) + "</" + tag + ">"
      ).join("") + "</tr>");
      continue;
    }

    if (line.trim() === "") { out.push("<p></p>"); continue; }
    out.push("<p>" + fmt(line) + "</p>");
  }

  // Wrap consecutive <tr> rows in <table>
  const joined = out.join("\n");
  return joined.replace(/(<tr>[\s\S]*?<\/tr>\n?)+/g, m => "<table>" + m + "</table>");
}

function fmt(s) {
  return esc(s)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`(.+?)`/g,       "<code>$1</code>")
    .replace(/_(.+?)_/g,       "<em>$1</em>");
}

function esc(s) {
  return String(s)
    .replace(/&/g,  "&amp;")
    .replace(/</g,  "&lt;")
    .replace(/>/g,  "&gt;")
    .replace(/"/g,  "&quot;");
}
