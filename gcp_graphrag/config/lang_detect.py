"""
config/lang_detect.py — shared Indic-script language detection.

Moved out of generation/generator.py so config/auto_select.py can use the
exact same detection logic (for choosing a generation model) without
duplicating the Unicode character-class ranges in two places.
"""
import re

_DEVANAGARI = "ऀ-ॿ"
_BENGALI    = "ঀ-৿"
_GURMUKHI   = "਀-੿"
_GUJARATI   = "઀-૿"
_ORIYA      = "଀-୿"
_TAMIL      = "஀-௿"
_TELUGU     = "ఀ-౿"
_KANNADA    = "ಀ-೿"
_MALAYALAM  = "ഀ-ൿ"
_ARABIC     = "؀-ۿ"

INDIAN_SCRIPT_RE = re.compile(
    "[" + _DEVANAGARI + _BENGALI + _GURMUKHI + _GUJARATI +
    _ORIYA + _TAMIL + _TELUGU + _KANNADA + _MALAYALAM + _ARABIC + "]"
)


def is_indic_script(text: str) -> bool:
    return bool(INDIAN_SCRIPT_RE.search(text or ""))


def detect_lang(text: str, declared_lang: str = "en") -> str:
    """Auto-detect Indian script languages from text; falls back to
    `declared_lang` for Latin-script/other text."""
    text = text or ""
    if INDIAN_SCRIPT_RE.search(text):
        devanagari = len(re.findall("[" + _DEVANAGARI + "]", text))
        bengali    = len(re.findall("[" + _BENGALI + "]", text))
        tamil      = len(re.findall("[" + _TAMIL + "]", text))
        telugu     = len(re.findall("[" + _TELUGU + "]", text))
        if devanagari >= max(bengali, tamil, telugu):
            return "hi"
        if bengali > 0:  return "bn"
        if tamil > 0:    return "ta"
        if telugu > 0:   return "te"
    return declared_lang
