"""
d2_cleaner.py - Modular Vietnamese text cleaning pipeline (D.2):
1. Unicode NFC normalization & whitespace cleanup
2. Vietnamese tone placement normalization (old -> new style, e.g., "hoà" -> "hòa")
3. Regex PII redaction (email, VN phone, contextual CCCD/CMND, IPv4)
4. Language & quality filtering (valid char ratio, Vietnamese diacritics, length, n-gram repetition)
"""
import json
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple


# --- 1. Vietnamese tone normalization rules (old style -> new style) ---
# Maps (vowel_with_tone + following_vowel) -> (plain_vowel + following_vowel_with_tone)
_TONE_PAIRS = [
    # oa -> o + a_toned
    ("òa", "oà"), ("óa", "oá"), ("ỏa", "oả"), ("õa", "oã"), ("ọa", "oạ"),
    # oe -> o + e_toned
    ("òe", "oè"), ("óe", "oé"), ("ỏe", "oẻ"), ("õe", "oẽ"), ("ọe", "oẹ"),
    # uy -> u + y_toned
    ("ùy", "uỳ"), ("úy", "uý"), ("ủy", "uỷ"), ("ũy", "uỹ"), ("ụy", "uỵ"),
]
# Note: In _TONE_PAIRS above, left is NEW style, right is OLD style.
# Build exact lookup from OLD -> NEW across lower, Title, and UPPER cases.
_OLD_TO_NEW_MAP: Dict[str, str] = {}
for new_form, old_form in _TONE_PAIRS:
    _OLD_TO_NEW_MAP[old_form] = new_form
    _OLD_TO_NEW_MAP[old_form.upper()] = new_form.upper()
    _OLD_TO_NEW_MAP[old_form[0].upper() + old_form[1]] = new_form[0].upper() + new_form[1]
    _OLD_TO_NEW_MAP[old_form[0] + old_form[1].upper()] = new_form[0] + new_form[1].upper()

# Also fix malformed tone on 'u' inside onset 'qu' (e.g., "qủa" -> "quả", "qúy" -> "quý")
_QU_TONE_INDEX = {
    "ù": 0, "ú": 1, "ủ": 2, "ũ": 3, "ụ": 4,
    "Ù": 0, "Ú": 1, "Ủ": 2, "Ũ": 3, "Ụ": 4,
}
_VOWEL_TONES = {
    "a": "àáảãạ", "A": "ÀÁẢÃẠ",
    "ă": "ằắẳẵặ", "Ă": "ẰẮẲẴẶ",
    "â": "ầấẩẫậ", "Â": "ẦẤẨẪẬ",
    "e": "èéẻẽẹ", "E": "ÈÉẺẼẸ",
    "ê": "ềếểễệ", "Ê": "ỀẾỂỄỆ",
    "i": "ìíỉĩị", "I": "ÌÍỈĨỊ",
    "y": "ỳýỷỹỵ", "Y": "ỲÝỶỸỴ",
    "o": "òóỏõọ", "O": "ÒÓỎÕỌ",
    "ơ": "ờớởỡợ", "Ơ": "ỜỚỞỠỢ",
}

_RE_OLD_TONE = re.compile(
    r"(?:" + "|".join(re.escape(k) for k in sorted(_OLD_TO_NEW_MAP.keys(), key=len, reverse=True)) + r")(?=\b|[^a-zA-Zà-ỹÀ-Ỹ])"
)
_RE_QU_MALFORMED = re.compile(
    r"([qQ])([ùúủũụÙÚỦŨỤ])([aăâeêiyoơAĂÂEÊIYOƠ])"
)
_RE_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_RE_MULTI_SPACE = re.compile(r"[ \t\r\f\v]+")
_RE_MULTI_NEWLINE = re.compile(r"\n{3,}")

# --- 2. Regex PII patterns ---
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_VN_PHONE = re.compile(
    r"(?<!\d)(?:\+84|0)(?:3[2-9]|5[2689]|7[06-9]|8[1-9]|9\d)(?:[.\-\s]?\d){7}(?!\d)"
)
_RE_CCCD_CONTEXT = re.compile(
    r"(?i)\b((?:CCCD|CMND|căn\s+cước(?:\s+công\s+dân)?|chứng\s+minh\s+nhân\s+dân|số\s+định\s+danh)"
    r"[\s:.\-số]*?)(\d{9}|\d{12})\b"
)
_RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

# --- 3. Character & Vietnamese diacritic sets ---
_VI_DIACRITIC_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"
)
_VALID_EXTRA_CHARS = set(" \n\t.,;:!?\"'()[]{}—–-/\\+%$€₫@#&*_=<>~`^|0123456789")
_RE_WORD = re.compile(r"[A-Za-zÀ-ỹ]+", re.UNICODE)


def normalize_unicode_and_whitespace(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _RE_INVISIBLE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(_RE_MULTI_SPACE.sub(" ", line).strip() for line in text.split("\n"))
    text = _RE_MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def normalize_vietnamese_tone(text: str) -> str:
    """Convert old-style Vietnamese tone placement to modern standard (e.g., hoà -> hòa)."""
    def _fix_qu(match: re.Match) -> str:
        q_char, u_toned, next_v = match.group(1), match.group(2), match.group(3)
        tone_idx = _QU_TONE_INDEX[u_toned]
        plain_u = "U" if u_toned.isupper() else "u"
        return q_char + plain_u + _VOWEL_TONES[next_v][tone_idx]

    text = _RE_QU_MALFORMED.sub(_fix_qu, text)
    text = _RE_OLD_TONE.sub(lambda m: _OLD_TO_NEW_MAP[m.group(0)], text)
    return text


def redact_pii(text: str) -> str:
    text = _RE_EMAIL.sub("<EMAIL>", text)
    text = _RE_VN_PHONE.sub("<PHONE>", text)
    text = _RE_CCCD_CONTEXT.sub(r"\1<ID_NUMBER>", text)
    text = _RE_IPV4.sub("<IP>", text)
    return text


@dataclass
class CleaningConfig:
    min_chars: int = 200
    max_chars: int = 500_000
    min_words: int = 40
    min_valid_char_ratio: float = 0.85
    min_vi_diacritic_ratio: float = 0.05
    min_mean_word_len: float = 2.5
    max_mean_word_len: float = 10.0
    ngram_n: int = 5
    max_ngram_dup_ratio: float = 0.25
    max_dup_line_ratio: float = 0.30


def check_quality(text: str, cfg: CleaningConfig) -> Tuple[bool, str]:
    n_chars = len(text)
    if n_chars < cfg.min_chars:
        return False, "too_short_chars"
    if n_chars > cfg.max_chars:
        return False, "too_long_chars"

    # Valid char ratio & Vietnamese diacritic ratio
    valid_count = 0
    alpha_count = 0
    vi_diacritic_count = 0
    for ch in text:
        if ch in _VI_DIACRITIC_CHARS:
            valid_count += 1
            alpha_count += 1
            vi_diacritic_count += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            valid_count += 1
            alpha_count += 1
        elif ch in _VALID_EXTRA_CHARS:
            valid_count += 1

    if valid_count / n_chars < cfg.min_valid_char_ratio:
        return False, "low_valid_char_ratio"
    if alpha_count == 0 or (vi_diacritic_count / alpha_count) < cfg.min_vi_diacritic_ratio:
        return False, "non_vietnamese"

    # Word statistics
    words = _RE_WORD.findall(text.lower())
    n_words = len(words)
    if n_words < cfg.min_words:
        return False, "too_short_words"

    mean_wlen = sum(len(w) for w in words) / n_words
    if not (cfg.min_mean_word_len <= mean_wlen <= cfg.max_mean_word_len):
        return False, "abnormal_word_length"

    # Duplicate line ratio
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 5:
        dup_lines = len(lines) - len(set(lines))
        if dup_lines / len(lines) > cfg.max_dup_line_ratio:
            return False, "high_line_repetition"

    # Word n-gram repetition ratio (fraction of n-grams that are duplicates)
    if n_words >= cfg.ngram_n * 2:
        ngrams = [tuple(words[i : i + cfg.ngram_n]) for i in range(n_words - cfg.ngram_n + 1)]
        counts = Counter(ngrams)
        dup_ngrams = sum(c - 1 for c in counts.values() if c > 1)
        if dup_ngrams / len(ngrams) > cfg.max_ngram_dup_ratio:
            return False, "high_ngram_repetition"

    return True, "ok"


def clean_document(text: str, cfg: Optional[CleaningConfig] = None) -> Tuple[Optional[str], str]:
    cfg = cfg or CleaningConfig()
    text = normalize_unicode_and_whitespace(text)
    text = normalize_vietnamese_tone(text)
    text = redact_pii(text)
    passed, reason = check_quality(text, cfg)
    return (text if passed else None), reason


def clean_jsonl_corpus(
    input_path: str,
    output_path: str,
    cfg: Optional[CleaningConfig] = None,
) -> Dict:
    cfg = cfg or CleaningConfig()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    reason_counts: Counter = Counter()
    total_in_bytes = 0
    total_out_bytes = 0

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            raw_text = rec.get("text", "")
            total_in_bytes += len(raw_text.encode("utf-8"))
            cleaned, reason = clean_document(raw_text, cfg)
            reason_counts[reason] += 1
            if cleaned is not None:
                rec["text"] = cleaned
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_out_bytes += len(cleaned.encode("utf-8"))

    return {
        "config": asdict(cfg),
        "reason_counts": dict(reason_counts),
        "input_mb": round(total_in_bytes / (1024 * 1024), 2),
        "output_mb": round(total_out_bytes / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    # Quick unit tests for NFC, tone placement, and PII redaction
    nfd_sample = unicodedata.normalize("NFD", "Cộng hoà xã hội chủ nghĩa, thuý kiều, khoẻ mạnh, qủa táo, của cải, mía đường.")
    norm = normalize_vietnamese_tone(normalize_unicode_and_whitespace(nfd_sample))
    assert norm == "Cộng hòa xã hội chủ nghĩa, thúy kiều, khỏe mạnh, quả táo, của cải, mía đường.", f"Got: {norm}"

    pii_sample = "Liên hệ an.nguyen@example.com hoặc 0912.345.678, CCCD: 012345678901, IP 192.168.1.1 năm 2024."
    redacted = redact_pii(pii_sample)
    assert "<EMAIL>" in redacted and "<PHONE>" in redacted and "<ID_NUMBER>" in redacted and "<IP>" in redacted
    assert "2024" in redacted
    print("d2_cleaner.py sanity checks PASSED.")