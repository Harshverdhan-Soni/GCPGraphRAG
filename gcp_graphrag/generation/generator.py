"""
Grounded multilingual response generation.

Model selection: config.model.decoder (a config/model_registry.py generation
id — "mistral", "phi3:mini", "deepseek-r1", "mixtral", "mbart", "stub", ...)
is now the primary source of truth, set per-request by server.py from the
UI's ModelSelector / the auto-select policy (config/auto_select.py).
OLLAMA_MODEL env var still works as a manual override for anyone running the
server directly, for backward compatibility — but it no longer needs to be
the only way to pick a model (previously it was: this class read a bare env
var and ignored config.model.decoder entirely, so per-request/per-benchmark-
cell model selection silently had no effect on generation).

Backends (see config/model_registry.py GENERATION_MODELS):
  ollama  — mistral / llama3 / phi3:mini / phi3:medium / gemma2 / deepseek-r1 / mixtral
  mbart   — facebook/mbart-large-cc25, run in-process (paper-proposed decoder)
  stub    — no LLM at all, returns the structured evidence summary

Language handling:
  - Auto-detects Hindi/Indian scripts from query text
  - For Hindi queries: translates evidence summary to Hindi via the LLM
"""
import os
import logging
from config.settings import PipelineConfig
from config import model_registry
from config.lang_detect import detect_lang as _detect_lang, INDIAN_SCRIPT_RE as _INDIAN_SCRIPT_RE
from config.model_cache import MODEL_CACHE_DIR

logger = logging.getLogger(__name__)

# mBART-large-cc25 hard position limit (2 reserved = 1022 usable)
MBART_MAX_TOKENS = 1020


class MultilingualGenerator:
    def __init__(self, config: PipelineConfig):
        self.config        = config
        self._ollama_ready = False
        self._mbart_model     = None
        self._mbart_tokenizer = None

    # ── Model resolution ─────────────────────────────────────────────────

    def _decoder_id(self) -> str:
        """OLLAMA_MODEL env var (if set) overrides config.model.decoder — a
        manual escape hatch for local dev. Otherwise use whatever server.py /
        the auto-select policy configured for this request."""
        env_override = os.getenv("OLLAMA_MODEL")
        if env_override:
            # Accept a raw ollama tag too, for anyone setting the env var by
            # hand without going through the registry.
            for mid, info in model_registry.GENERATION_MODELS.items():
                if info.get("ollama_name") == env_override or mid == env_override:
                    return mid
            return env_override  # unregistered tag — pass straight to Ollama
        return getattr(self.config.model, "decoder", None) or "phi3:mini"

    def _use_real(self) -> bool:
        # Global kill-switch retained for back-compat; a decoder of "stub"
        # (explicit, per-request choice) always short-circuits to the stub
        # regardless of this flag.
        return os.getenv("USE_REAL_GENERATOR", "1") == "1"

    def _ollama_url(self) -> str:
        return os.getenv("OLLAMA_URL", "http://localhost:11434")

    # ── Public API ────────────────────────────────────────────────────

    def generate(self, query: str, evidence: list[dict], lang: str = "en") -> str:
        detected_lang = _detect_lang(query, lang)
        if detected_lang != lang:
            logger.info(f"Auto-detected language: {detected_lang} (declared: {lang})")
        lang = detected_lang

        decoder_id = self._decoder_id()
        info = model_registry.GENERATION_MODELS.get(decoder_id)
        backend = info["backend"] if info else "ollama"
        logger.info(f"[generator] decoder={decoder_id} backend={backend}")

        if backend == "stub":
            return self._structured_stub(query, evidence, lang)

        if not self._use_real():
            return self._structured_stub(query, evidence, lang)

        try:
            if backend == "mbart":
                return self._generate_mbart(query, evidence, lang)
            return self._generate_ollama(query, evidence, lang, decoder_id, info)
        except Exception as e:
            logger.error(f"{backend} generation failed: {e}")
            logger.info("Falling back to structured stub.")
            return self._structured_stub(query, evidence, lang)

    # ── Ollama generation ─────────────────────────────────────────────

    def _generate_ollama(self, query: str, evidence: list[dict], lang: str,
                          decoder_id: str, info: dict) -> str:
        import requests

        model = (info or {}).get("ollama_name") or decoder_id

        if not self._ollama_ready:
            logger.info(f"Warming up Ollama model: {model}…")
            try:
                requests.post(
                    f"{self._ollama_url()}/api/generate",
                    json={"model": model, "prompt": " ", "stream": False,
                          "options": {"num_predict": 1}},
                    timeout=120,
                )
                self._ollama_ready = True
                logger.info(f"{model} warmed up ✓")
            except Exception as e:
                logger.warning(f"Warmup failed ({e})")

        is_indian    = lang in ("hi", "bn", "ta", "te", "mr", "gu", "pa", "ur")
        is_tinyllama = "tinyllama" in model.lower()
        is_phi3      = "phi3" in model.lower()

        _short = getattr(self, "answer_style", None) == "short"   # research/benchmark mode only
        context = self._linearise(evidence, max_chars_per_chunk=(800 if _short else 250))

        if is_indian and is_tinyllama:
            prompt = self._build_prompt_hindi_tinyllama(query, context, lang)
        else:
            prompt = self._build_prompt(query, context, lang)

        # Repeated, emphatic language directive (start AND end of the
        # instruction block) — chat models comply with "respond only in
        # Hindi" more reliably when it's stated forcefully and more than
        # once, especially when the evidence context in the prompt is itself
        # in English. This reduces (but doesn't eliminate) how often the
        # translation-based recovery in the caller has to kick in.
        if lang == "hi":
            lang_directive = (
                "IMPORTANT: Write your ENTIRE response in Hindi using Devanagari script "
                "only. Do not use any English words or sentences. "
            )
            lang_directive_end = " Remember: the ENTIRE answer must be in Hindi (Devanagari script)."
        elif is_indian:
            lang_directive = f"IMPORTANT: Write your ENTIRE response in {lang}. Do not use English. "
            lang_directive_end = f" Remember: the ENTIRE answer must be in {lang}."
        else:
            lang_directive = f"Respond in language: {lang}. "
            lang_directive_end = ""

        if is_phi3:
            full_prompt = (
                f"<|system|>\n"
                f"You are a precise multilingual research assistant. "
                f"Answer ONLY from the provided evidence. "
                f"Be concise and factual. "
                f"{lang_directive}\n"
                f"<|end|>\n"
                f"<|user|>\n{prompt}{lang_directive_end}<|end|>\n"
                f"<|assistant|>\n"
            )
        elif is_tinyllama:
            full_prompt = (
                f"<s>[INST] <<SYS>>\n"
                f"You are a helpful assistant. Answer using ONLY the evidence given. "
                f"Be factual. Do NOT add commentary, postscripts, or blog-style text. "
                f"Stop after answering the question.\n"
                f"<</SYS>>\n\n"
                f"{prompt} [/INST]"
            )
        elif _short:
            # Benchmark mode: Ollama already applies the model's chat template on /api/generate;
            # hand-written [INST] markers get double-wrapped and make Mistral echo "[/INST]".
            full_prompt = f"You are a precise research assistant. Answer using ONLY the provided evidence.\n\n{prompt}"
        else:
            full_prompt = (
                f"[INST] You are a precise research assistant. "
                f"Answer using ONLY the provided evidence. "
                f"{lang_directive}\n\n"
                f"{prompt}{lang_directive_end} [/INST]"
            )

        payload = {
            "model":      model,
            "prompt":     full_prompt,
            "stream":     False,
            "keep_alive": "10m",
            "options": {
                "temperature":  0.0 if _short else 0.1,
                "top_p":        1.0 if _short else 0.9,
                "num_predict":  64  if _short else 250,
                "num_ctx":      4096 if _short else 2048,
                "stop": [x for x in ["</s>", "[/INST]", "<|end|>", "<|user|>",
                                     "<|system|>", "Postscript", "Note:", "I hope"]
                         if not (_short and x == "[/INST]")],   # benchmark: model may echo [/INST] before answering
            },
        }
        if _short:
            # Benchmark mode: use the chat endpoint (the model's own template, no "Answer:" completion cue).
            _user = full_prompt.rstrip()
            if _user.endswith("Answer:"):
                _user = _user[: -len("Answer:")].rstrip()
            chat_payload = {"model": model, "stream": False, "keep_alive": "10m",
                            "messages": [{"role": "user", "content": _user}],
                            "options": payload["options"]}
            res = requests.post(f"{self._ollama_url()}/api/chat", json=chat_payload, timeout=600)
        else:
            res = requests.post(f"{self._ollama_url()}/api/generate", json=payload, timeout=600)

        if not res.ok:
            err = res.json().get("error", res.text) if res.content else res.text
            raise RuntimeError(f"Ollama {res.status_code}: {err}")

        _j = res.json()
        response_text = (_j.get("message", {}).get("content", "") if _short else _j.get("response", "")).strip()
        response_text = self._clean_response(response_text, lang)

        if not response_text:
            raise RuntimeError("Ollama returned empty response")

        if is_indian and not _INDIAN_SCRIPT_RE.search(response_text):
            # `model` ignored the "Respond in Hindi" instruction embedded in
            # the prompt — a known failure mode for generic Ollama chat
            # models, especially when the retrieved evidence is itself
            # mostly English. Two-stage automatic recovery:
            #
            #  1. Ask the SAME already-warm Ollama model to translate its own
            #     English answer, via a separate, narrow "translate this
            #     text" prompt. Chat models are far more reliable at an
            #     explicit, mechanical translation instruction than at
            #     spontaneously answering in Hindi mid-RAG — and this needs
            #     no internet access or model download, since Ollama is
            #     already running locally. This is the primary recovery path.
            #  2. Only if that also fails, fall back to mBART's forced-
            #     language-token decoding — a structural guarantee, but one
            #     that needs the model weights available locally or a
            #     working connection to huggingface.co on first use, which
            #     isn't true on every deployment (see _generate_mbart).
            logger.warning(
                f"{model} responded outside the {lang} script for an Indic-language "
                f"query — attempting translation-based recovery."
            )
            try:
                translated = self._translate_to_target_lang(response_text, lang, model)
                if _INDIAN_SCRIPT_RE.search(translated):
                    return translated
                logger.warning(f"Translation via {model} still produced no {lang} script — trying mBART.")
            except Exception as e:
                logger.warning(f"Translation-based recovery failed ({e}) — trying mBART.")

            try:
                return self._generate_mbart(query, evidence, lang)
            except Exception as e:
                logger.error(f"mBART escalation also failed: {e}")
                lang_names = {"hi": "हिंदी", "bn": "বাংলা", "ta": "தமிழ்", "te": "తెలుగు"}
                lang_name = lang_names.get(lang, lang.upper())
                response_text = (
                    f"[Note: Your query was in {lang_name}. {model} responded in English, "
                    f"and both automatic recovery attempts (in-model translation, mBART) "
                    f"failed. mBART needs internet access to huggingface.co the first time "
                    f"it's used ({e}) — once its ~2.4GB of weights are cached locally it "
                    f"works offline. Check the server logs for the translation failure.]\n\n"
                    + response_text
                )

        return response_text

    def _translate_to_target_lang(self, text: str, lang: str, model: str) -> str:
        """Ask an already-running Ollama model to translate `text` into the
        target language, as a narrower/more reliable ask than "answer this
        RAG question in Hindi" — see the call site in _generate_ollama for
        why this is tried before mBART. Requires no model download."""
        import requests

        lang_names = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
                      "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi", "ur": "Urdu"}
        lang_name = lang_names.get(lang, lang)

        prompt = (
            f"Translate the following text into {lang_name}. "
            f"Output ONLY the {lang_name} translation — no English, no explanation, "
            f"no notes, nothing else.\n\n"
            f"Text:\n{text}\n\n{lang_name} translation:"
        )
        payload = {
            "model":      model,
            "prompt":     prompt,
            "stream":     False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.0, "top_p": 0.9,
                "num_predict": 500, "num_ctx": 2048,
            },
        }
        res = requests.post(f"{self._ollama_url()}/api/generate", json=payload, timeout=180)
        if not res.ok:
            err = res.json().get("error", res.text) if res.content else res.text
            raise RuntimeError(f"Translation request failed: {res.status_code} {err}")

        translated = res.json().get("response", "").strip()
        if not translated:
            raise RuntimeError("Translation returned empty response")
        return translated

    # ── mBART generation (paper-proposed decoder) ─────────────────────

    def _generate_mbart(self, query: str, evidence: list[dict], lang: str) -> str:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        import torch

        if self._mbart_model is None:
            name = model_registry.generation_info("mbart")["hf_name"]
            try:
                # Try the default HF cache first — fast, no network call.
                # Most deployments hitting this path from the ollama-failure
                # escalation have no working connection to huggingface.co, so
                # we don't want every request to eat a network timeout only
                # to fail the same way. If it's not cached, this raises
                # immediately (local_files_only doesn't wait on the network).
                self._mbart_tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
                self._mbart_model = AutoModelForSeq2SeqLM.from_pretrained(
                    name, dtype=torch.float32, local_files_only=True)
                logger.info(f"mBART ({name}) loaded from default cache ✓")
            except Exception:
                try:
                    # Second chance: the project-local fallback cache (see
                    # config/model_cache.py) — populated by running
                    # scripts/download_models.py on a machine WITH internet
                    # and copying the resulting folder over. Still no network
                    # call if it's there.
                    self._mbart_tokenizer = AutoTokenizer.from_pretrained(
                        name, cache_dir=str(MODEL_CACHE_DIR), local_files_only=True)
                    self._mbart_model = AutoModelForSeq2SeqLM.from_pretrained(
                        name, dtype=torch.float32, cache_dir=str(MODEL_CACHE_DIR), local_files_only=True)
                    logger.info(f"mBART ({name}) loaded from {MODEL_CACHE_DIR} ✓")
                except Exception:
                    logger.info(f"mBART not cached anywhere locally — attempting download "
                                f"from huggingface.co (~2.4GB, one-time)...")
                    self._mbart_tokenizer = AutoTokenizer.from_pretrained(name)
                    self._mbart_model = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=torch.float32)
                    logger.info("mBART downloaded and loaded ✓")
            self._mbart_model.eval()

        context = self._linearise(evidence, max_chars_per_chunk=400)
        prompt  = self._build_prompt(query, context, lang)

        inputs = self._mbart_tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=MBART_MAX_TOKENS, padding=False,
        )
        seq_len = inputs["input_ids"].shape[1]
        if seq_len > MBART_MAX_TOKENS:
            inputs["input_ids"]      = inputs["input_ids"][:, :MBART_MAX_TOKENS]
            inputs["attention_mask"] = inputs["attention_mask"][:, :MBART_MAX_TOKENS]

        lang_code_map = {
            "en": "en_XX", "hi": "hi_IN", "ta": "ta_IN", "bn": "bn_IN", "te": "te_IN",
            "fr": "fr_XX", "de": "de_DE", "es": "es_XX", "zh": "zh_CN", "ar": "ar_AR",
        }
        lang_code = lang_code_map.get(lang, "en_XX")
        try:
            forced_bos = self._mbart_tokenizer.lang_code_to_id[lang_code]
        except (KeyError, AttributeError):
            forced_bos = self._mbart_tokenizer.bos_token_id

        with torch.no_grad():
            outputs = self._mbart_model.generate(
                **inputs, forced_bos_token_id=forced_bos,
                max_new_tokens=min(self.config.model.max_new_tokens, 256),
                num_beams=4, early_stopping=True,
            )
        text = self._mbart_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        if not text:
            raise RuntimeError("mBART returned empty response")
        return text

    # ── Structured stub ───────────────────────────────────────────────

    def _structured_stub(self, query: str, evidence: list[dict], lang: str) -> str:
        top     = sorted(evidence, key=lambda e: e.get("importance_score", 0), reverse=True)
        sources = list(dict.fromkeys(e["source"] for e in evidence))

        is_indian = lang in ("hi", "bn", "ta", "te", "mr", "gu", "pa", "ur")
        header = "प्रश्न" if lang == "hi" else "Query"
        content_hdr = "प्रासंगिक सामग्री" if lang == "hi" else "Relevant content"

        lines = [f"{header}: {query}\n", "─" * 60]

        text_ev  = [e for e in top if e.get("modality") == "text"]
        image_ev = [e for e in top if e.get("modality") == "image"]
        audio_ev = [e for e in top if e.get("modality") == "audio"]

        if text_ev:
            lines.append(f"{content_hdr} from {len(text_ev)} chunk(s):\n")
            for i, ev in enumerate(text_ev[:5], 1):
                c = str(ev.get("content", "")).strip()
                if len(c) > 500: c = c[:500] + "…"
                lines.append(f"[{i}] {ev['source']} (relevance: {ev.get('importance_score',0):.3f})")
                lines.append(c)
                lines.append("")

        if image_ev:
            lines.append(f"🖼️ Images: {', '.join(e['source'] for e in image_ev)}")
        if audio_ev:
            lines.append(f"🎵 Audio: {', '.join(e['source'] for e in audio_ev)}")

        lines.append("─" * 60)
        lines.append(f"Sources: {', '.join(sources[:8])}")

        if is_indian:
            lines.append(
                f"\n[Hindi/Indian language queries: select mBART for a guaranteed "
                f"same-script response (forced-language decoding), or phi3:mini/mistral "
                f"for a best-effort chat-model response.]"
            )

        return "\n".join(lines)

    # ── Helpers ───────────────────────────────────────────────────────

    def _build_prompt(self, query: str, context: str, lang: str) -> str:
        if getattr(self, "answer_style", None) == "short":
            # Benchmark mode (extractive-QA scoring): the gold answers are short
            # spans, so ask for a span, not an explanation.
            return (
                "Answer the question using ONLY the evidence below.\n"
                "Reply with the shortest possible answer: a name, number, date or short phrase "
                "(for yes/no questions reply only \"yes\" or \"no\"). "
                "Do not explain and do not repeat the question.\n\n"
                "Examples of the expected answer format:\n"
                "Question: Were both directors born in the same country?\nAnswer: yes\n"
                "Question: Which city hosted the 1996 Summer Olympics?\nAnswer: Atlanta\n\n"
                f"--- EVIDENCE ---\n{context}\n--- END EVIDENCE ---\n\n"
                f"Question: {query}\n\nAnswer:"
            )
        return (
            f"Using ONLY the evidence below, answer the question accurately.\n"
            f"If the evidence does not contain the answer, say so clearly.\n"
            f"Do NOT add postscripts, blog comments, or unrelated text.\n"
            f"Response language: {lang}.\n\n"
            f"--- EVIDENCE ---\n{context}\n--- END EVIDENCE ---\n\n"
            f"Question: {query}\n\nAnswer:"
        )

    def _build_prompt_hindi_tinyllama(self, query: str, context: str, lang: str) -> str:
        return (
            f"The following evidence is in Hindi. "
            f"Summarise the key information from the evidence to answer the question.\n"
            f"Give a factual answer. Stop after the answer.\n\n"
            f"EVIDENCE:\n{context}\n\n"
            f"QUESTION: {query}\n\n"
            f"ANSWER (summarise the evidence):"
        )

    def _linearise(self, evidence: list[dict], max_chars_per_chunk: int = 400) -> str:
        sorted_ev = sorted(
            evidence, key=lambda e: e.get("importance_score", 0), reverse=True
        )
        parts = []
        _short = getattr(self, "answer_style", None) == "short"
        for e in sorted_ev:
            c = str(e.get("content", "")).strip()
            if len(c) > max_chars_per_chunk:
                c = c[:max_chars_per_chunk] + "…"
            if _short:
                # Benchmark mode: plain "Title: ... / text" blocks. The bracketed
                # "[source | modality | lang]" header was sometimes copied as the answer.
                import html as _html
                title = _html.unescape(str(e["source"])).replace("_", " ")
                parts.append(f"Title: {title}\nText: {c}")
            else:
                parts.append(f"[{e['source']} | {e['modality']} | {e['lang']}]\n{c}")
        return "\n\n".join(parts)

    def _clean_response(self, text: str, lang: str) -> str:
        if getattr(self, "answer_style", None) == "short":
            # Benchmark mode only: the model sometimes echoes the "Answer:" cue or emits
            # markdown links; strip those so span-based EM/F1 score the answer itself.
            import re as _re
            text = _re.sub(r"\[/?INST\]", "", text).strip()   # echoed template markers
            text = _re.sub(r"^\s*\[[^\]\n]*\|[^\]\n]*\|[^\]\n]*\]\s*","",text)   # echoed chunk header
            text = _re.sub(r"^\s*(title|text)\s*:\s*","",text,flags=_re.I)
            text = _re.sub(r"\[([^\]]*)\]\((?:[^)(]|\([^)]*\))*\)", r"\1", text)
            text = _re.sub(r"^\s*(final\s+)?answer\s*[:\-]\s*", "", text, flags=_re.I)
            text = text.strip().splitlines()[0].strip() if text.strip() else ""
            return text.rstrip(".").strip()
        cutoffs = [
            "Postscript:", "P.S.", "I hope you found",
            "If you have any further", "Feel free to ask",
            "Note: This response", "Disclaimer:",
        ]
        for cutoff in cutoffs:
            idx = text.find(cutoff)
            if idx > 80:
                text = text[:idx].strip()

        lines  = text.splitlines()
        seen   = set()
        unique = []
        for line in lines:
            stripped = line.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                unique.append(line)
            elif not stripped:
                unique.append(line)
        text = "\n".join(unique)

        return text.strip()
