"""Strict-O(1) Pure-RAM Bounded Identifier Dictionary & 2-Bit Belief State (Zero Disk Spill).

Implements SPEC-O1-TOTAL-V2 §5 with all Carbon pre-implementation audit fixes:
  - CRITICAL-4: 8-Way Set-Associative fixed NumPy table (`N_sets x 8 = V_dict` keys, `M_post = 8` postings/key).
    All lookups, insertions, and priority evictions occur strictly within a single 8-way cache set:
    ZERO probe-chain breakage, ZERO tombstones, ZERO dynamic Python dict/list growth, ZERO PyTorch uint32/64 ops.
  - CRITICAL-6: Direct `(blk_id, block_gen)` registration for Tier-D, continuation-pair pinning metadata,
    and O(1) anchor re-registration on R -> M -> L promotion.
  - MAJOR-2: Date skipping (`skip_dates=True`) and identifier specificity hierarchy (alphanumeric/hyphen code
    > rare multi-char proper noun > katakana > bare token) to prevent Tier-D saturation.
  - MAJOR-3: Safe Active Revision auto-detection (no questions, no bare 'now'/'actually', requires shared
    entity + attribute/predicate stem; history-query detector sets beta_sup = 0.0).
  - ZERO disk / SQLite spill (`disk_spill_enabled = False` hard-enforced).
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

import numpy as np

from o1_engram_retrofit.native.rust_ops import bdict_lookup_way_native, hash_u64_bytes_native

# 2-bit belief states (SPEC §5.1 / RPER v0.3)
STATE_EMPTY: int = 0       # 00
STATE_ACTIVE: int = 1      # 01
STATE_SUPERSEDED: int = 2  # 10
STATE_REVOKED: int = 3     # 11

# 6+1 General-Purpose Typed Dictionary Classes (Conversation x Development MECE Taxonomy)
DICT_DIRECTIVE: int = 0    # Directives / Constraints / Policies (NEVER/MUST/output rules)
DICT_SPEAKER: int = 1      # Speakers / Actors / Subjects (chat participants, reviewers, services)
DICT_CODE: int = 2         # Code / Artifacts / File Paths / Symbols / CLI Flags / Env Vars
DICT_ENTITY: int = 3       # Proper Nouns / Named Entities / Alphanumeric Codes / Hashes
DICT_DECISION: int = 4     # Decisions / State / Numeric+Unit Specifications / Revisions
DICT_ANCHOR: int = 5       # Temporal & Structural Anchors (dates, session/section headers, milestones)
DICT_ELASTIC: int = 6      # Shared Elastic Spillover / Victim-Cache Rescue Pool
N_TYPED_CLASSES: int = 6

# Default Soft Floors for N_D = 256 (sum = 216 guaranteed + 40 shared elastic/rescue = 256 verbatim blocks)
DEFAULT_TIER_D_FLOORS: tuple[int, ...] = (24, 24, 48, 48, 48, 24)


def compute_tier_d_floors(n_dict_blocks: int) -> tuple[int, ...]:
    """Computes proportional per-class Soft Floors for Tier-D (`sum <= n_dict_blocks`)."""
    n_d = int(n_dict_blocks)
    if n_d < 12:
        # Tiny unit-test budgets stay fully elastic so legacy small-N_D tests preserve exact competition
        return (0, 0, 0, 0, 0, 0)
    if n_d == 256:
        return DEFAULT_TIER_D_FLOORS
    floors = [max(1, (n_d * f) // 256) for f in DEFAULT_TIER_D_FLOORS]
    cap = max(6, int(n_d * 0.85))
    while sum(floors) > cap:
        idx_max = max(range(N_TYPED_CLASSES), key=lambda i: floors[i])
        if floors[idx_max] <= 1:
            break
        floors[idx_max] -= 1
    return tuple(floors)

# Deterministic identifier extraction patterns (ported from TBCR-Core v3)
_WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_KATAKANA_RE = re.compile(r"[\u30A0-\u30FF]{2,}")
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}s?$", re.IGNORECASE)
_ORDINAL_OR_UNIT_RE = re.compile(r"^\d+(?:\.\d+)?[A-Za-z]{1,6}$")
_DIGIT_LEAD_HYPHEN_RE = re.compile(r"^\d+(?:st|nd|rd|th)?(?:-[A-Za-z]+)+$", re.IGNORECASE)
_SINGLE_LETTER_HYPHEN_RE = re.compile(r"^[A-Za-z]-[A-Za-z]+$")
_VERSION_TAG_RE = re.compile(r"^v\d+[a-z]?$", re.IGNORECASE)
_PURE_INT_RE = re.compile(r"^\d+$")
_STOP_CAPS = frozenset({
    "I", "I'm", "I've", "I'd", "I'll", "The", "This", "That", "These", "Those",
    "They", "He", "She", "It", "We", "You", "There", "Here",
    "Question", "Answer", "What", "Who", "Where", "When", "Why", "How",
    "Which", "User", "Assistant", "System", "Session", "During", "After", "Before", "While",
    "However", "Also", "Yes", "No", "In", "On", "At", "For", "From", "With",
    "By", "To", "Of", "An", "As", "But", "Or", "And", "Not",
})
_WEEKDAYS = frozenset({
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
})
_CJK_SPAN_RE = re.compile(r"[\u4E00-\u9FFF\u30A0-\u30FF]{2,}")
_ANAPHORA_RE = re.compile(
    r"(?:\b(?:it|its|that|those|they|them|their|he|him|his|she|her|hers|there|"
    r"same|also|again|earlier|previously|before|last\s+time|follow[- ]?up|"
    r"above|mentioned|else|other|another)\b|"
    r"(?:それ|あれ|その|あの|さっき|前回|先ほど|同じ|別の|他には|ちなみに))",
    re.IGNORECASE,
)
_TITLED_ENTITY_RE = re.compile(
    r"\b([A-Z][a-z]{2,15})\s+([A-Z][A-Za-z0-9-]{2,24})\b"
)
_MONTHS = frozenset({
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})
_COMMON_LOWER_STOP = frozenset({
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "by", "with", "from", "as",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "having",
    "do", "does", "did", "doing", "will", "would", "can", "could", "should", "may", "might",
    "that", "this", "these", "those", "it", "its", "and", "or", "but", "not", "no", "if",
    "then", "into", "over", "under", "about", "after", "again", "also", "back", "before",
    "between", "during", "earlier", "here", "just", "more", "most", "much", "only", "other",
    "our", "my", "your", "their", "them", "they", "out", "please", "really", "same", "some",
    "still", "sure", "than", "there", "through", "very", "well", "while",
    "what", "who", "where", "when", "which", "how", "why", "according", "latest",
    "current", "official", "question", "answer", "notice", "update", "report", "note",
    "going", "previous", "conversation", "chat", "wondering", "wonder", "remember",
    "recall", "mention", "mentioned", "discuss", "discussed", "talking", "asked",
    "checking", "check", "looking", "thinking", "think", "trying", "want", "wanted",
    "tell", "told", "know", "said", "give", "gives", "given", "make", "thing",
    # Closed-class 3-letter English function words (Carbon MAJOR-4: enables len>=3 content stems cleanly!)
    "his", "her", "him", "she", "any", "all", "one", "two", "get", "got", "put", "set",
    "let", "use", "try", "see", "saw", "say", "yes", "yet", "too", "far", "few", "own",
    "per", "via", "etc", "day", "way", "now", "new",
})

_PLEASANTRY_RE = re.compile(
    r"(?:\b(?:happy\s+to\s+help|glad\s+to\s+help|sure\s+thing|of\s+course|let\s+me\s+know|"
    r"feel\s+free\s+to|here\s+is\s+the\s+information|anything\s+else|you'?re\s+welcome|"
    r"great\s+question|good\s+question|thanks\s+for\s+asking|thank\s+you)\b|"
    r"(?:お手伝い|お気軽に|何か他に|どういたしまして))",
    re.IGNORECASE,
)
_NUM_LITERAL_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

# Safe Active Revision markers (Carbon MAJOR-3: explicitly excludes bare "now" / "actually"!)
_REVISION_MARKERS_RE = re.compile(
    r"(?:\b(?:supersedes?|superseded|replaced|changed\s+to|updated\s+to|revised\s+to|"
    r"reassigned\s+to|corrected\s+to|no\s+longer|instead\s+of|instead|revoked|cancelled|canceled|"
    r"deprecated|switched|dropped|moved\s+to|shifted\s+to)\b|"
    r"(?:変更|修正|更新|訂正|廃止|差し替え|ではなく|切り替え))",
    re.IGNORECASE,
)

# History-query detector (sets beta_sup = 0.0 when asking about prior/original values)
_HISTORY_QUERY_RE = re.compile(
    r"(?:\b(?:previous|previously|original|originally|former|formerly|old|older|initial|"
    r"earlier|before|prior|v1|first)\b|(?:以前|元々|旧|変更前|最初|かつて))",
    re.IGNORECASE,
)

# --- General-Purpose 6+1 Typed Extractors (Conversation + Software Development, Zero Benchmark Hardcoding) ---
_FILE_PATH_RE = re.compile(
    r"(?:(?:\./|\.\./)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}|"
    r"\b[A-Za-z0-9_-]+\.(?:py|rs|ts|tsx|js|jsx|cpp|cc|cxx|hpp|c|h|go|java|kt|swift|rb|sh|ps1|"
    r"yaml|yml|json|toml|md|sql|css|html|env|lock|ini|cfg|conf|proto|tf|xml)\b)"
)
_SCOPED_SYM_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+\b")
_SNAKE_SYM_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_UPPER_CONST_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
_CAMEL_SYM_RE = re.compile(r"\b(?:[a-z]{2,}[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")
_CLI_FLAG_RE = re.compile(r"(?:^|[\s(`\"'])(--[a-z0-9][a-z0-9-]{2,})\b")
_CODE_DEF_RE = re.compile(
    r"(?:^|\n|\s)(?:async\s+def|def|class|pub\s+(?:async\s+)?fn|fn|struct|enum|trait|impl|"
    r"function|interface|export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|interface|type)|"
    r"const\s+[A-Z_][A-Z0-9_]*\s*=)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)

_DIRECTIVE_STRONG_RE = re.compile(
    r"(?:\b(?:NEVER|MUST\s+NOT|DO\s+NOT|FORBIDDEN|PROHIBITED|STRICTLY\s+(?:REQUIRE|FORBID|PROHIBIT)|"
    r"HARD\s+RULE|POLICY\s*:|CONSTRAINT\s*:|RULE\s*:|REQUIREMENT\s*:|SYSTEM\s+POLICY)\b|"
    r"(?:絶対(?:に)?(?:禁止|しない|使わない|変更しない)|厳禁|厳守|必須制約|ポリシー\s*[:：]|ルール\s*[:：]|制約\s*[:：]))"
)
_DIRECTIVE_MOD_RE = re.compile(
    r"(?:\b(?:must\s+(?:not\s+)?(?:use|keep|follow|output|return|be|stay|preserve|avoid)|"
    r"never\s+(?:use|modify|touch|change|leak|run|call|expose|include)|"
    r"do\s+not\s+(?:use|modify|touch|change|include|output|advance|alter)|"
    r"don'?t\s+(?:use|modify|touch|change|include|output)|"
    r"always\s+(?:respond|reply|format|use|keep|output|preserve|verify|prefer)|"
    r"avoid\s+using|no\s+external\s+dependenc(?:y|ies)|output\s+only|respond\s+only\s+in)\b|"
    r"(?:禁止|必ず|しないでください|使わないで|避けて|出力形式は|簡潔に|のみで(?:回答|出力)|前提として))",
    re.IGNORECASE,
)

_SPEAKER_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:\[?(?:Speaker|Author|Reviewer|From)\s*:\s*)?"
    r"([A-Z][A-Za-z0-9_.-]{1,23}|[\u3040-\u30FF\u4E00-\u9FFF]{2,10})\s*[:：]\s+\S"
)
_CHAT_ROLE_TAG_RE = re.compile(r"<\|im_start\|>(user|assistant|system)\b", re.IGNORECASE)
_NON_SPEAKER_LABELS = frozenset({
    "question", "answer", "note", "notes", "notice", "registry", "directive", "inventory",
    "field", "update", "session", "date", "summary", "result", "results", "error", "warning",
    "fix", "constraint", "policy", "rule", "requirement", "file", "path", "example", "step",
    "case", "status", "output", "input", "config", "option", "param", "metric", "score",
    "total", "log", "info", "debug", "http", "https", "url", "todo", "context", "history",
    "memory", "fact", "topic", "chapter", "section", "title", "reason", "cause", "action",
    "budget", "limit", "threshold", "deadline", "timeout", "port", "target", "version",
    "system", "conversation", "meeting", "schedule", "memo", "report", "bulletin", "alert",
    "decision", "resolution", "background", "objective", "goal", "issue", "problem",
    "solution", "plan", "proposal", "feedback", "rationale", "assumption", "risk", "caveat",
    "task", "next", "ref", "reference", "source", "env", "usage", "syntax", "spec",
    "protocol", "response", "request", "prompt", "query", "reply", "message", "comment", "review",
})
_GENERIC_CHAT_ROLES = frozenset({"user", "assistant", "human", "system", "model", "ai"})

_NUM_UNIT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:GiB|MiB|KiB|TB|GB|MB|KB|ms|sec|secs|seconds?|min|mins|minutes?|"
    r"hrs?|hours?|days?|weeks?|months?|years?|%|px|Hz|kHz|MHz|GHz|Mbps|Gbps|bps|USD|EUR|JPY|GBP|"
    r"tok|tokens?|pt|pts)\b|"
    r"[$€¥£]\s*\d[\d,]*(?:\.\d+)?[kKmMbB]?|"
    r"\b\d+(?:\.\d+)?e[+-]?\d+\b|"
    r"\d+(?:\.\d+)?(?:万円|億円|円|ドル|ユーロ|秒|分|時間|日|週間|か月|ヶ月|年|個|件|人|回|倍|%))",
    re.IGNORECASE,
)
_DECISION_CUE_RE = re.compile(
    r"(?:\b(?:decided\s+to|agreed\s+(?:to|on)|decision\s*:|resolved|root\s+cause|fixed\s+by|fix\s*:|"
    r"switched\s+to|migrated\s+to|selected|chosen\s+(?:approach|option|design|plan)|"
    r"budget\s+(?:is|was|set)|limit\s+(?:is|was|set)|threshold\s+(?:is|was|set)|"
    r"deadline\s+(?:is|was)|timeout\s+(?:is|was)|port\s+(?:is|was)|configured\s+to|set\s+to)\b|"
    r"(?:決定|合意|採用|確定|根本原因|原因は|修正(?:した|済み)|予算は|上限は|閾値は|締切は|タイムアウトは|に設定))",
    re.IGNORECASE,
)

_TEMPORAL_QUERY_RE = re.compile(
    r"(?:\b(?:when|what\s+(?:date|day|month|year|time)|in\s+which\s+(?:date|day|month|year|week|season)|"
    r"which\s+(?:date|day|month|year|week|season)|"
    r"how\s+(?:long|many\s+(?:days|weeks|months|years|hours))|"
    r"before\s+or\s+after|which\s+(?:came|happened|was|occurred)\s+(?:first|earlier|later|last)|"
    r"earlier\s+or\s+later|since\s+when|how\s+long\s+ago|chronological|timeline)\b|"
    r"(?:いつ|何月|何日|何年|どちらが先|何日前|何日後|どのくらい前|順番|時系列))",
    re.IGNORECASE,
)

_FIRST_PERSON_EN_RE = re.compile(r"\b(?:I'm|I've|I'd|I'll|I|my|mine|me)\b")
_FIRST_PERSON_JA_RE = re.compile(r"(?:私の|僕の|俺の|私は|僕は|俺は|私が|僕が|俺が)")

# SplitMix64 constants for fast deterministic 64-bit hashing (0 never returned; reserved for Empty)
_MASK64 = (1 << 64) - 1


def hash_u64_bytes(data: bytes, salt: int = 0x9E3779B97F4A7C15) -> int:
    """Deterministic FNV-1a + SplitMix64 finalizer returning a non-zero uint64."""
    native_h = hash_u64_bytes_native(data, salt)
    if native_h is not None:
        return native_h
    h = (0xCBF29CE484222325 ^ salt) & _MASK64
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & _MASK64
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
    h = (h ^ (h >> 27)) * 0x94D049BB133111EB & _MASK64
    h = (h ^ (h >> 31)) & _MASK64
    return 1 if h == 0 else h


def hash_str_key(text_norm: str, namespace: int = 1) -> int:
    return hash_u64_bytes(text_norm.encode("utf-8", errors="ignore"), salt=0x517CC1B727220A95 ^ (namespace * 0x9E3779B97F4A7C15))


def hash_tok_key(tok_id: int) -> int:
    x = ((int(tok_id) & 0xFFFFFFFF) + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    x = (x ^ (x >> 31)) & _MASK64
    return 1 if x == 0 else x


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm_identifier(w: str) -> str:
    return _strip_accents(re.sub(r"'s$", "", w.strip(), flags=re.IGNORECASE)).lower()


def light_stem(t: str) -> str:
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 5:
        base = t[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if t.endswith("ed") and not t.endswith("eed") and len(t) > 4:
        base = t[:-2]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if t.endswith("s") and not t.endswith(("ss", "us", "is")) and len(t) > 3:
        return t[:-1]
    return t


def identifier_specificity(raw_word: str) -> float:
    """Morphological specificity hierarchy (Carbon CRITICAL-2):
      - Months / weekdays / years: 0.55 (preserves temporal q_dates)
      - Number + alpha unit/ordinal (`3rd`, `5G`, `4K`, `16GB`, `500Mbps`, `1080p`): 0.25
      - Digit-leading hyphenated alpha modifier (`3-bedroom`, `2-week`, `10-year-old`): 0.30
      - Digit-free hyphenated (`T-shirt`, `X-ray`, `Wi-Fi`, `Full-time`): 0.65..1.15 (< 1.25!)
      - Hyphenated alphanumeric code (`ZK-7391-482`, `Aurora-Station-01`, `Nautilus-X7`, `Omega-55`, `Cerulite-9`): 2.00
      - Non-hyphenated alphanumeric code (`len>=4`, e.g., `X7B9`): 1.25; short/version (`PS5`, `v2`): 0.70
      - Multi-char Katakana or uppercase acronym (`len>=3`): 1.15
      - Mid-sentence proper noun (`len>=4`): 1.00; short (`2..3`): 0.70
    """
    w = raw_word.strip()
    if not w:
        return 0.0
    wl = w.lower()
    if wl in _MONTHS or wl in _WEEKDAYS or _YEAR_RE.match(wl):
        return 0.55
    if _ORDINAL_OR_UNIT_RE.fullmatch(w):
        return 0.25
    if _DIGIT_LEAD_HYPHEN_RE.fullmatch(w):
        return 0.30
    has_digit = any(c.isdigit() for c in w)
    has_alpha = any(c.isalpha() for c in w)
    has_hyphen = "-" in w
    if has_hyphen and not has_digit:
        if _SINGLE_LETTER_HYPHEN_RE.fullmatch(w):
            return 0.65
        segs = [s for s in w.split("-") if s]
        if segs and all(s.isupper() and len(s) >= 2 for s in segs):
            return 1.15
        return 1.00
    if has_hyphen and has_digit and has_alpha:
        return 2.00
    if has_digit and has_alpha:
        if len(w) <= 3 or _VERSION_TAG_RE.fullmatch(w):
            return 0.70
        return 1.25
    if _KATAKANA_RE.fullmatch(w):
        return 1.15
    if has_alpha and w.isupper() and len(w) >= 3:
        return 1.15
    if _PURE_INT_RE.fullmatch(w):
        return 0.40 if len(w) >= 4 else 0.15
    if len(w) >= 4:
        return 1.00
    return 0.70


def extract_identifiers_with_spec(
    text: str,
    *,
    skip_dates: bool = True,
) -> list[tuple[str, str, float]]:
    """Deterministic TBCR identifier extractor returning `(raw, norm, specificity)` triples."""
    out: list[tuple[str, str, float]] = []
    seen_norm: set[str] = set()
    for sent in re.split(r"[.!?\n:。！？]+", text.strip()):
        words = _WORD_RE.findall(sent)
        for idx, w in enumerate(words):
            if w in _STOP_CAPS:
                continue
            has_digit = any(c.isdigit() for c in w)
            has_alpha = any(c.isalpha() for c in w)
            has_code = (has_digit and has_alpha) or (idx > 0 and "-" in w and any(c.isupper() for c in w))
            has_long_num = _PURE_INT_RE.fullmatch(w) is not None and len(w) >= 4
            is_mid_cap = idx > 0 and w[0].isupper() and len(w) >= 2
            if is_mid_cap or has_code or has_long_num:
                clean = re.sub(r"'s$", "", w, flags=re.IGNORECASE)
                cn = norm_identifier(clean)
                if not cn:
                    continue
                if skip_dates and (cn in _MONTHS or cn in _WEEKDAYS or _YEAR_RE.match(cn)):
                    continue
                if cn in _COMMON_LOWER_STOP:
                    continue
                spec = identifier_specificity(clean)
                if skip_dates and spec <= 0.35 and not _PURE_INT_RE.fullmatch(clean):
                    continue
                if cn not in seen_norm:
                    seen_norm.add(cn)
                    out.append((clean, cn, spec))
        for kw in _KATAKANA_RE.findall(sent):
            cn = norm_identifier(kw)
            if cn and cn not in seen_norm:
                seen_norm.add(cn)
                out.append((kw, cn, 1.15))
    return out


_ATTR_ROLE_STOP = frozenset({"user", "assistant", "human", "system", "speaker", "session"})


def extract_attribute_stems(text: str, exclude_norms: set[str]) -> list[str]:
    """Extracts non-stop, non-entity content stems for Carbon MAJOR-3 Active Revision matching."""
    stems: list[str] = []
    seen: set[str] = set()
    for w in _WORD_RE.findall(text):
        wn = norm_identifier(w)
        if (
            len(wn) < 4
            or wn in _COMMON_LOWER_STOP
            or wn in _ATTR_ROLE_STOP
            or wn in _WEEKDAYS
            or wn in exclude_norms
            or _PURE_INT_RE.fullmatch(wn)
        ):
            continue
        st = light_stem(wn)
        if st and st not in _COMMON_LOWER_STOP and st not in _ATTR_ROLE_STOP and st not in seen:
            seen.add(st)
            stems.append(st)
    return stems


def extract_content_stems(text: str, exclude_norms: set[str] | None = None) -> list[str]:
    """Extracts general lowercase (len>=3, RustXNG dual-tokenization) & CJK bigram content stems."""
    excl = exclude_norms or set()
    stems: list[str] = []
    seen: set[str] = set()
    for w in _WORD_RE.findall(text):
        parts = [w]
        if "-" in w:
            parts.extend(p for p in w.split("-") if p and p.isalpha())
        for part in parts:
            wn = norm_identifier(part)
            if (
                len(wn) < 3
                or wn in _COMMON_LOWER_STOP
                or wn in _WEEKDAYS
                or wn in _MONTHS
                or wn in excl
                or _PURE_INT_RE.fullmatch(wn)
                or _YEAR_RE.match(wn)
            ):
                continue
            st = light_stem(wn)
            if len(st) >= 3 and st not in _COMMON_LOWER_STOP and st not in seen:
                seen.add(st)
                stems.append(st)
    # RustXNG localindex.rs: index both full CJK runs AND overlapping CJK character bigrams
    for cw in _CJK_SPAN_RE.findall(text):
        cn = norm_identifier(cw)
        if cn and cn not in seen and cn not in excl:
            seen.add(cn)
            stems.append(cn)
        if len(cn) > 2:
            for ci in range(len(cn) - 1):
                bg = cn[ci : ci + 2]
                if bg not in seen and bg not in excl:
                    seen.add(bg)
                    stems.append(bg)
    return stems


def extract_query_coverage_terms(text: str) -> tuple[list[str], list[str]]:
    """RustXNG-style direct candidate coverage terms: `(stems_and_ids, numeric_literals)`."""
    ids = extract_identifiers_with_spec(text, skip_dates=False)
    id_norms = [cn for _, cn, _ in ids]
    stems = extract_content_stems(text, set(id_norms))
    terms: list[str] = []
    seen: set[str] = set()
    for t in id_norms + stems:
        if t and t not in seen:
            seen.add(t)
            terms.append(t)
    nums: list[str] = []
    seen_n: set[str] = set()
    for nm in _NUM_LITERAL_RE.findall(text):
        if nm not in seen_n:
            seen_n.add(nm)
            nums.append(nm)
    return terms, nums


def is_low_info_echo_or_pleasantry(block_text: str, query_terms_set: set[str]) -> bool:
    """Carbon MAJOR-4 safe quality filter (single block ONLY): flags pure question-echo or assistant boilerplate."""
    bt = block_text.strip()
    if not bt:
        return True
    has_pl = _PLEASANTRY_RE.search(bt) is not None
    if not (is_question_text(bt) or has_pl):
        return False
    # Strip matched pleasantry boilerplate before counting novel answer-bearing terms!
    bt_clean = _PLEASANTRY_RE.sub(" ", bt) if has_pl else bt
    # Count novel non-query content stems + numbers + identifiers inside this single block
    novel = 0
    for _, cn, _ in extract_identifiers_with_spec(bt_clean, skip_dates=False):
        if cn not in query_terms_set:
            novel += 1
            if novel >= 2:
                return False
    for st in extract_content_stems(bt_clean):
        if st not in query_terms_set:
            novel += 1
            if novel >= 2:
                return False
    for nm in _NUM_LITERAL_RE.findall(bt_clean):
        if nm not in query_terms_set:
            novel += 1
            if novel >= 2:
                return False
    return novel <= 1


def is_question_text(text: str) -> bool:
    t = text.strip()
    if "?" in t or "？" in t:
        return True
    if re.search(r"\bQuestion\s*:", t, flags=re.IGNORECASE):
        return True
    return False


def has_revision_marker(text: str) -> bool:
    return _REVISION_MARKERS_RE.search(text) is not None


def is_history_query(text: str) -> bool:
    return _HISTORY_QUERY_RE.search(text) is not None


def has_anaphora_or_followup(text: str) -> bool:
    """Detects conversational follow-up / anaphora cues for per-turn TBCR continuity adaptation."""
    return _ANAPHORA_RE.search(text) is not None


def is_temporal_query(text: str) -> bool:
    """Detects general temporal / ordering / duration queries (EN/JA)."""
    return bool(text) and (_TEMPORAL_QUERY_RE.search(text) is not None)


_SPECIAL_CHAT_TOK_RE = re.compile(r"<\|[^|>]{1,40}\|>")
_CHAT_TURN_END_SPLIT_RE = re.compile(r"<\|(?:im_end|eot_id|end_of_turn|endoftext|end|return)\|>", re.IGNORECASE)
_CHAT_ROLE_PREFIX_RE = re.compile(
    r"(?:<\|im_start\|>\s*(?:user|system|assistant)\s*|"
    r"<\|start_header_id\|>\s*(?:user|system|assistant)\s*<\|end_header_id\|>\s*|"
    r"<\|start\|>\s*(?:user|system|developer|assistant)\s*(?:<\|channel\|>\s*\w+\s*)?<\|message\|>\s*|"
    r"</?s>)",
    re.IGNORECASE,
)
_RAW_ANS_TAIL_RE = re.compile(r"\s*\nAnswer\s*:\s*$", re.IGNORECASE)


_CHAT_USER_TURN_RE = re.compile(
    r"(?:<\|im_start\|>\s*user\s*|"
    r"<\|start_header_id\|>\s*user\s*<\|end_header_id\|>\s*|"
    r"<\|start\|>\s*user\s*(?:<\|channel\|>\s*\w+\s*)?<\|message\|>\s*)",
    re.IGNORECASE,
)


def strip_chat_control_tags(text: str) -> str:
    """Strips chat-template turn-end / role control tokens (`<|im_end|>\\n<|im_start|>assistant`, etc.)
    and trailing `Answer:` prompt suffixes so query extraction & coverage never ingest template boilerplate."""
    if not text:
        return ""
    s = text
    # If caller passed a full chat-templated prompt (system + user + assistant), isolate the LAST user turn first!
    user_matches = list(_CHAT_USER_TURN_RE.finditer(s))
    if user_matches:
        s = s[user_matches[-1].end() :]
    s = _CHAT_TURN_END_SPLIT_RE.split(s, maxsplit=1)[0]
    s = _CHAT_ROLE_PREFIX_RE.sub(" ", s)
    s = _SPECIAL_CHAT_TOK_RE.sub(" ", s)
    s = _RAW_ANS_TAIL_RE.sub("", s)
    return s.strip()


def extract_code_artifacts(text: str) -> tuple[list[tuple[str, str, float]], bool]:
    """Extracts general software-development artifacts (paths, symbols, flags, env vars) and definition cue."""
    if not text:
        return [], False
    # Strip chat-template control tags (`<|im_start|>`, `<|im_end|>`, `<|eot_id|>`, `<|start_header_id|>`, etc.)
    # so special tokens NEVER masquerade as snake_case code symbols!
    clean_text = _SPECIAL_CHAT_TOK_RE.sub(" ", text)
    out: list[tuple[str, str, float]] = []
    seen: set[str] = set()

    def _add(raw: str, spec: float) -> None:
        r = raw.strip().strip("`\"'(),;:")
        if len(r) < 3:
            return
        rn = r.lower()
        if rn in _COMMON_LOWER_STOP or rn in seen:
            return
        seen.add(rn)
        out.append((r, rn, spec))

    is_def = False
    for m in _CODE_DEF_RE.finditer(clean_text):
        is_def = True
        sym = m.group(1)
        if sym and len(sym) >= 3:
            _add(sym, 1.75)
    for m in _FILE_PATH_RE.finditer(clean_text):
        fp = m.group(0)
        _add(fp, 1.85 if "/" in fp else 1.65)
        if "/" in fp:
            base = fp.rsplit("/", 1)[-1]
            if len(base) >= 4:
                _add(base, 1.60)
    for m in _SCOPED_SYM_RE.finditer(clean_text):
        _add(m.group(0), 1.80)
    for m in _SNAKE_SYM_RE.finditer(clean_text):
        tok = m.group(0)
        if len(tok) >= 5:
            _add(tok, 1.55)
    for m in _UPPER_CONST_RE.finditer(clean_text):
        tok = m.group(0)
        if len(tok) >= 5:
            _add(tok, 1.55)
    for m in _CAMEL_SYM_RE.finditer(clean_text):
        tok = m.group(0)
        if len(tok) >= 5:
            _add(tok, 1.45)
    for m in _CLI_FLAG_RE.finditer(clean_text):
        _add(m.group(1), 1.50)
    return out, is_def


def extract_directives(text: str) -> tuple[bool, float]:
    """Detects general constraints, policies, and standing instructions (strictly excludes questions)."""
    if not text or is_question_text(text):
        return False, 0.0
    if _DIRECTIVE_STRONG_RE.search(text) is not None:
        return True, 1.85
    if _DIRECTIVE_MOD_RE.search(text) is not None:
        return True, 1.35
    return False, 0.0


def extract_speaker_turns(text: str) -> list[tuple[str, str]]:
    """Extracts explicit speaker/actor labels (`Name:`, `[Speaker: Name]`, chat tags) in order."""
    if not text:
        return []
    hits: list[tuple[int, str, str]] = []
    for m in _SPEAKER_LINE_RE.finditer(text):
        raw = m.group(1).strip()
        rn = norm_identifier(raw)
        if not rn or len(rn) < 2 or rn in _NON_SPEAKER_LABELS or rn in _COMMON_LOWER_STOP:
            continue
        if rn in _MONTHS or rn in _WEEKDAYS:
            continue
        hits.append((m.start(), raw, rn))
    for m in _CHAT_ROLE_TAG_RE.finditer(text):
        role = m.group(1).strip()
        rn = role.lower()
        if rn != "system":
            hits.append((m.start(), role.capitalize(), rn))
    hits.sort(key=lambda x: x[0])
    out: list[tuple[str, str]] = []
    for _, raw, rn in hits:
        out.append((raw, rn))
    return out


def extract_decision_specs(text: str) -> tuple[list[tuple[str, str, float]], bool]:
    """Extracts numeric+unit specs (`16GB`, `60s`, `3e-4`, `$45`, `15万円`) and decision/state cues."""
    if not text:
        return [], False
    out: list[tuple[str, str, float]] = []
    seen: set[str] = set()
    for m in _NUM_UNIT_RE.finditer(text):
        raw = re.sub(r"\s+", "", m.group(0).strip())
        rn = raw.lower()
        if rn and rn not in seen:
            seen.add(rn)
            out.append((raw, rn, 1.25))
    is_dec = (not is_question_text(text)) and (
        (_DECISION_CUE_RE.search(text) is not None) or has_revision_marker(text)
    )
    return out, is_dec


_INLINE_SPEAKER_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s.!?\u3002\uFF01\uFF1F]))"
    r"(?:\[?(?:Speaker|Author|Reviewer|From)\s*:\s*)?"
    r"([A-Z][A-Za-z0-9_.-]{1,23}|[\u3040-\u30FF\u4E00-\u9FFF]{2,10})\s*[:：]\s+"
)


def normalize_declarative_deixis(
    text: str,
    default_speaker: str = "",
    known_speakers: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Declarative Deixis Normalization (phi_decl): segments speaker turns (newline OR inline),
    maps first-person pronouns to the attributed speaker, and skips pure interrogative clauses."""
    if not text:
        return []
    # Find valid speaker turn boundaries (even when _decode_window_text joined pages with spaces!)
    turn_spans: list[tuple[int, int, str]] = []
    for m in _INLINE_SPEAKER_RE.finditer(text):
        cand_raw = m.group(1).strip()
        cand_n = norm_identifier(cand_raw)
        if not cand_n or cand_n in _NON_SPEAKER_LABELS or cand_n in _COMMON_LOWER_STOP:
            continue
        if known_speakers is not None and cand_n not in known_speakers and cand_n not in _GENERIC_CHAT_ROLES:
            continue
        turn_spans.append((m.start(), m.end(), cand_raw))

    segments: list[tuple[str, str]] = []
    if not turn_spans:
        segments.append((default_speaker.strip(), text))
    else:
        if turn_spans[0][0] > 0:
            segments.append((default_speaker.strip(), text[: turn_spans[0][0]]))
        for idx, (st, en, spk_raw) in enumerate(turn_spans):
            nxt_st = turn_spans[idx + 1][0] if idx + 1 < len(turn_spans) else len(text)
            segments.append((spk_raw, text[en:nxt_st]))

    clauses: list[tuple[str, str]] = []
    for cur_spk, body in segments:
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            for seg in re.split(r"(?<=[.!?\u3002\uFF01\uFF1F])\s+", line):
                s = seg.strip()
                if not s:
                    continue
                if s.endswith("?") or s.endswith("？"):
                    continue
                norm_s = s
                if cur_spk and cur_spk.lower() not in _GENERIC_CHAT_ROLES:
                    norm_s = _FIRST_PERSON_EN_RE.sub(cur_spk, norm_s)
                    norm_s = _FIRST_PERSON_JA_RE.sub(cur_spk + " ", norm_s)
                clauses.append((norm_identifier(cur_spk) if cur_spk else "", norm_s))
    return clauses


def detect_system_prefix_len(
    token_ids: list[int],
    tokenizer: Any | None,
    *,
    max_slots: int = 128,
) -> int:
    """Detects bounded O(1) system-prompt prefix token count (`<= max_slots`, 0 if none)."""
    if tokenizer is None or not token_ids or max_slots <= 0:
        return 0
    lim = min(len(token_ids), int(max_slots))
    try:
        head_txt = tokenizer.decode(token_ids[:lim], skip_special_tokens=False)
    except Exception:
        return 0
    markers = (
        ("<|im_start|>system", "<|im_end|>"),
        ("<|start_header_id|>system", "<|eot_id|>"),
        ("<|start|>system", "<|end|>"),
        ("<|start|>developer", "<|end|>"),
        ("<<SYS>>", "<</SYS>>"),
    )
    end_marker = None
    for st_m, en_m in markers:
        if st_m in head_txt[:64]:
            end_marker = en_m
            break
    if end_marker is None or end_marker not in head_txt:
        return 0
    # Scan <= max_slots tokens to find exact end of system block AND immediately following opening user-turn tag
    # so recalled archive KV always sits INSIDE an open user turn (never stranded after `<|im_end|>`!).
    for idx in range(4, lim + 1):
        try:
            sub = tokenizer.decode(token_ids[:idx], skip_special_tokens=False)
        except Exception:
            continue
        if end_marker in sub:
            end_idx = idx
            # Include trailing newline + immediate opening user-turn header (`<|im_start|>user\n`, `<|start_header_id|>user...`, Harmony `<|start|>user<|message|>`)
            rem_hi = min(lim, idx + 8)
            for j in range(idx, rem_hi + 1):
                try:
                    tail = tokenizer.decode(token_ids[idx:j], skip_special_tokens=False)
                except Exception:
                    continue
                if tail in ("\n", "\r\n"):
                    end_idx = j
                elif any(
                    u_hdr in tail
                    for u_hdr in (
                        "<|im_start|>user\n",
                        "<|start_header_id|>user<|end_header_id|>\n",
                        "<|start|>user<|message|>",
                    )
                ):
                    end_idx = j
                    break
            return min(int(max_slots), end_idx)
    return 0


def extract_titled_entity_pairs(text: str) -> list[tuple[str, str]]:
    """Extracts general two-word titled phrases `(head_norm, mod_norm)` (e.g., `Project Helios`, `Beacon Alpha-77`)."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for head, mod in _TITLED_ENTITY_RE.findall(text):
        if head in _STOP_CAPS or mod in _STOP_CAPS:
            continue
        hn = norm_identifier(head)
        mn = norm_identifier(mod)
        if not hn or not mn or hn in _COMMON_LOWER_STOP or mn in _COMMON_LOWER_STOP:
            continue
        if hn in _MONTHS or mn in _MONTHS:
            continue
        pair = (hn, mn)
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return pairs


def identifier_match_ratio_on_text(query_ids: list[tuple[str, str, float]], doc_text: str) -> float:
    """Computes fraction of query identifiers matched in `doc_text` (exact, prefix alias, or hyphen-part)."""
    if not query_ids:
        return 1.0
    d_words = _WORD_RE.findall(doc_text)
    d_norm: set[str] = set()
    for w in d_words:
        wn = norm_identifier(w)
        if wn:
            d_norm.add(wn)
            if "-" in wn:
                for part in wn.split("-"):
                    if len(part) >= 2:
                        d_norm.add(part)
    for kw in _KATAKANA_RE.findall(doc_text):
        d_norm.add(norm_identifier(kw))
    doc_lower = doc_text.lower()

    hit_w = 0.0
    tot_w = 0.0
    for _raw, qn, sp in query_ids:
        w_i = max(0.25, float(sp))
        tot_w += w_i
        if qn in d_norm or (len(qn) >= 4 and qn in doc_lower):
            hit_w += w_i
            continue
        if len(qn) >= 4 and qn.isalpha() and any(
            (len(dn) >= 4 and dn.isalpha() and (dn.startswith(qn) or qn.startswith(dn)))
            for dn in d_norm
        ):
            hit_w += w_i
    return float(hit_w) / max(1e-6, float(tot_w))


class BoundedIdentifierDict:
    """Strict-O(1) 2-Split 8-Way Set-Associative Pure-RAM Dictionary + 4 Fixed Structured Registries.

    Memory layout is 100% pre-allocated at `__init__` as fixed NumPy arrays (0 B dynamic growth, 0 B disk):
      - Table A (Structured Keys: CODE, ENTITY, DECISION/NUM_UNIT, DATE, SPEAKER, DIRECTIVE):
          `struct_n_sets * 8` keys x `struct_max_postings` (default 24) with Anchor-Dispersed retention.
      - Table B (General Stems & Raw Token IDs):
          `n_sets * 8` keys x `max_postings` (default 16), physically isolated so raw tokens never evict Table A.
      - 4 Fixed Structured Registries:
          Speaker (N=64), Scope/Artifact (N=128), Directive (N=64), Temporal Anchor (N=128).
      - Tier-D Fixed Revision & 6+1 Typed Class Metadata (`tier_d_class[n_dict_blocks]`).
      - `disk_spill_enabled = False` hard-enforced (raises ValueError if True).
    """

    def __init__(
        self,
        *,
        max_keys: int = 16384,
        max_postings: int = 16,
        struct_max_postings: int = 24,
        n_ways: int = 8,
        n_dict_blocks: int = 256,
        tok_ring_len: int = 1280,
        max_speakers: int = 64,
        max_scopes: int = 128,
        max_directives: int = 64,
        max_anchors: int = 128,
        disk_spill_enabled: bool = False,
    ) -> None:
        if disk_spill_enabled:
            raise ValueError("BoundedIdentifierDict strictly forbids disk_spill_enabled=True in Strict-O(1) mode.")
        self.n_ways = int(n_ways)
        # Split total key budget into isolated Table A (Structured) + Table B (General/Token)
        half_keys = max(128, int(max_keys) // 2) if int(max_keys) >= 1024 else int(max_keys)
        raw_sets = max(16, half_keys // self.n_ways)
        n_sets = 1
        while n_sets < raw_sets:
            n_sets <<= 1
        self.n_sets = n_sets
        self.set_mask = n_sets - 1
        self.struct_n_sets = n_sets
        self.struct_set_mask = n_sets - 1
        self.max_keys = n_sets * self.n_ways
        self.max_postings = int(max_postings)
        self.struct_max_postings = int(struct_max_postings) if int(max_keys) >= 1024 else int(max_postings)
        self.n_dict_blocks = int(n_dict_blocks)
        self.tok_ring_len = int(tok_ring_len)
        self.max_speakers = int(max_speakers)
        self.max_scopes = int(max_scopes)
        self.max_directives = int(max_directives)
        self.max_anchors = int(max_anchors)
        self.disk_spill_enabled = False

        # Fixed O(1) Token Ring [tok_ring_len]
        self.tok_ring = np.zeros((self.tok_ring_len,), dtype=np.int32)
        self.tok_ring_pos = np.full((self.tok_ring_len,), -1, dtype=np.int64)
        self.total_tokens_seen: int = 0
        self.total_pages_seen: int = 0

        # Table B: 8-Way Set-Associative General Stem & Raw Token Table [n_sets, n_ways]
        self.key_hash = np.zeros((self.n_sets, self.n_ways), dtype=np.uint64)
        self.key_df = np.zeros((self.n_sets, self.n_ways), dtype=np.uint32)
        self.key_spec = np.zeros((self.n_sets, self.n_ways), dtype=np.float32)
        self.key_prio = np.zeros((self.n_sets, self.n_ways), dtype=np.float32)
        self.key_last_step = np.zeros((self.n_sets, self.n_ways), dtype=np.uint32)
        self.post_blk = np.full((self.n_sets, self.n_ways, self.max_postings), -1, dtype=np.int32)
        self.post_gen = np.zeros((self.n_sets, self.n_ways, self.max_postings), dtype=np.uint32)
        self.post_tf = np.zeros((self.n_sets, self.n_ways, self.max_postings), dtype=np.uint8)
        self.post_state = np.zeros((self.n_sets, self.n_ways, self.max_postings), dtype=np.uint8)

        # Table A: 8-Way Set-Associative Structured Key Table (Anchor-Dispersed!) [struct_n_sets, n_ways]
        self.struct_key_hash = np.zeros((self.struct_n_sets, self.n_ways), dtype=np.uint64)
        self.struct_key_df = np.zeros((self.struct_n_sets, self.n_ways), dtype=np.uint32)
        self.struct_key_spec = np.zeros((self.struct_n_sets, self.n_ways), dtype=np.float32)
        self.struct_key_prio = np.zeros((self.struct_n_sets, self.n_ways), dtype=np.float32)
        self.struct_key_last_step = np.zeros((self.struct_n_sets, self.n_ways), dtype=np.uint32)
        self.struct_post_blk = np.full((self.struct_n_sets, self.n_ways, self.struct_max_postings), -1, dtype=np.int32)
        self.struct_post_gen = np.zeros((self.struct_n_sets, self.n_ways, self.struct_max_postings), dtype=np.uint32)
        self.struct_post_tf = np.zeros((self.struct_n_sets, self.n_ways, self.struct_max_postings), dtype=np.uint8)
        self.struct_post_state = np.zeros((self.struct_n_sets, self.n_ways, self.struct_max_postings), dtype=np.uint8)
        self.struct_post_anchor = np.full((self.struct_n_sets, self.n_ways, self.struct_max_postings), -1, dtype=np.int16)

        # Registry 1: Speaker / Actor Registry (N=64, zero IDF decay, 0 B dynamic growth)
        self.spk_hash = np.zeros((self.max_speakers,), dtype=np.uint64)
        self.spk_name_bytes = np.zeros((self.max_speakers, 32), dtype=np.uint8)
        self.spk_name_len = np.zeros((self.max_speakers,), dtype=np.uint8)
        self.spk_first_page = np.full((self.max_speakers,), -1, dtype=np.int64)
        self.spk_last_page = np.full((self.max_speakers,), -1, dtype=np.int64)
        self.spk_msg_cnt = np.zeros((self.max_speakers,), dtype=np.uint32)
        self.spk_profile_blks = np.full((self.max_speakers, 8), -1, dtype=np.int32)
        self.spk_profile_gens = np.zeros((self.max_speakers, 8), dtype=np.uint32)
        self.spk_cnt: int = 0

        # Registry 2: Scope / Code Artifact Registry (N=128)
        self.scope_hash = np.zeros((self.max_scopes,), dtype=np.uint64)
        self.scope_name_bytes = np.zeros((self.max_scopes, 64), dtype=np.uint8)
        self.scope_name_len = np.zeros((self.max_scopes,), dtype=np.uint8)
        self.scope_def_blks = np.full((self.max_scopes, 8), -1, dtype=np.int32)
        self.scope_def_gens = np.zeros((self.max_scopes, 8), dtype=np.uint32)
        self.scope_latest_page = np.full((self.max_scopes,), -1, dtype=np.int64)
        self.scope_cnt: int = 0

        # Registry 3: Directive / Constraint Registry (N=64)
        self.dir_blk = np.full((self.max_directives,), -1, dtype=np.int32)
        self.dir_gen = np.zeros((self.max_directives,), dtype=np.uint32)
        self.dir_state = np.full((self.max_directives,), STATE_EMPTY, dtype=np.uint8)
        self.dir_scope_hash = np.zeros((self.max_directives,), dtype=np.uint64)
        self.dir_prio = np.zeros((self.max_directives,), dtype=np.float32)
        self.dir_orig_page = np.full((self.max_directives,), -1, dtype=np.int64)
        self.dir_valid = np.zeros((self.max_directives,), dtype=np.bool_)
        self.dir_cnt: int = 0

        # Registry 4: Temporal / Structural Anchor Registry (N=128, chronological ring)
        self.anc_orig_page = np.full((self.max_anchors,), -1, dtype=np.int64)
        self.anc_blk = np.full((self.max_anchors,), -1, dtype=np.int32)
        self.anc_gen = np.zeros((self.max_anchors,), dtype=np.uint32)
        self.anc_date_hash = np.zeros((self.max_anchors,), dtype=np.uint64)
        self.anc_span = np.full((self.max_anchors, 2), -1, dtype=np.int64)
        self.anc_valid = np.zeros((self.max_anchors,), dtype=np.bool_)
        self.anc_ptr: int = 0
        self.anc_cnt: int = 0

        # Tier-D Fixed Revision & 6+1 Typed Class Metadata [n_dict_blocks] (0 B dynamic growth!)
        self.tier_d_fact_hash = np.zeros((self.n_dict_blocks,), dtype=np.uint64)
        self.tier_d_ent_hashes = np.zeros((self.n_dict_blocks, 8), dtype=np.uint64)
        self.tier_d_attr_hashes = np.zeros((self.n_dict_blocks, 8), dtype=np.uint64)
        self.tier_d_spec = np.zeros((self.n_dict_blocks,), dtype=np.float32)
        self.tier_d_is_cont = np.zeros((self.n_dict_blocks,), dtype=np.bool_)
        self.tier_d_kind = np.zeros((self.n_dict_blocks,), dtype=np.uint8)   # 0=victim-cache rescue, 1=typed pin
        self.tier_d_class = np.full((self.n_dict_blocks,), DICT_ENTITY, dtype=np.uint8)

        self._step_clock: int = 0

    def reset(self) -> None:
        self.tok_ring.fill(0)
        self.tok_ring_pos.fill(-1)
        self.total_tokens_seen = 0
        self.total_pages_seen = 0
        self.key_hash.fill(0)
        self.key_df.fill(0)
        self.key_spec.fill(0.0)
        self.key_prio.fill(0.0)
        self.key_last_step.fill(0)
        self.post_blk.fill(-1)
        self.post_gen.fill(0)
        self.post_tf.fill(0)
        self.post_state.fill(STATE_EMPTY)
        self.struct_key_hash.fill(0)
        self.struct_key_df.fill(0)
        self.struct_key_spec.fill(0.0)
        self.struct_key_prio.fill(0.0)
        self.struct_key_last_step.fill(0)
        self.struct_post_blk.fill(-1)
        self.struct_post_gen.fill(0)
        self.struct_post_tf.fill(0)
        self.struct_post_state.fill(STATE_EMPTY)
        self.struct_post_anchor.fill(-1)
        self.spk_hash.fill(0)
        self.spk_name_bytes.fill(0)
        self.spk_name_len.fill(0)
        self.spk_first_page.fill(-1)
        self.spk_last_page.fill(-1)
        self.spk_msg_cnt.fill(0)
        self.spk_profile_blks.fill(-1)
        self.spk_profile_gens.fill(0)
        self.spk_cnt = 0
        self.scope_hash.fill(0)
        self.scope_name_bytes.fill(0)
        self.scope_name_len.fill(0)
        self.scope_def_blks.fill(-1)
        self.scope_def_gens.fill(0)
        self.scope_latest_page.fill(-1)
        self.scope_cnt = 0
        self.dir_blk.fill(-1)
        self.dir_gen.fill(0)
        self.dir_state.fill(STATE_EMPTY)
        self.dir_scope_hash.fill(0)
        self.dir_prio.fill(0.0)
        self.dir_orig_page.fill(-1)
        self.dir_valid.fill(False)
        self.dir_cnt = 0
        self.anc_orig_page.fill(-1)
        self.anc_blk.fill(-1)
        self.anc_gen.fill(0)
        self.anc_date_hash.fill(0)
        self.anc_span.fill(-1)
        self.anc_valid.fill(False)
        self.anc_ptr = 0
        self.anc_cnt = 0
        self.tier_d_fact_hash.fill(0)
        self.tier_d_ent_hashes.fill(0)
        self.tier_d_attr_hashes.fill(0)
        self.tier_d_spec.fill(0.0)
        self.tier_d_is_cont.fill(False)
        self.tier_d_kind.fill(0)
        self.tier_d_class.fill(DICT_ENTITY)
        self._step_clock = 0

    def host_bytes(self) -> int:
        arrs = (
            self.tok_ring, self.tok_ring_pos,
            self.key_hash, self.key_df, self.key_spec, self.key_prio, self.key_last_step,
            self.post_blk, self.post_gen, self.post_tf, self.post_state,
            self.struct_key_hash, self.struct_key_df, self.struct_key_spec, self.struct_key_prio, self.struct_key_last_step,
            self.struct_post_blk, self.struct_post_gen, self.struct_post_tf, self.struct_post_state, self.struct_post_anchor,
            self.spk_hash, self.spk_name_bytes, self.spk_name_len, self.spk_first_page, self.spk_last_page,
            self.spk_msg_cnt, self.spk_profile_blks, self.spk_profile_gens,
            self.scope_hash, self.scope_name_bytes, self.scope_name_len, self.scope_def_blks, self.scope_def_gens, self.scope_latest_page,
            self.dir_blk, self.dir_gen, self.dir_state, self.dir_scope_hash, self.dir_prio, self.dir_orig_page, self.dir_valid,
            self.anc_orig_page, self.anc_blk, self.anc_gen, self.anc_date_hash, self.anc_span, self.anc_valid,
            self.tier_d_fact_hash, self.tier_d_ent_hashes, self.tier_d_attr_hashes,
            self.tier_d_spec, self.tier_d_is_cont, self.tier_d_kind, self.tier_d_class,
        )
        return sum(int(a.nbytes) for a in arrs)

    def push_tokens(self, abs_start: int, token_ids: list[int] | np.ndarray) -> None:
        L = self.tok_ring_len
        for off, tid in enumerate(token_ids):
            pos = abs_start + off
            slot = pos % L
            self.tok_ring[slot] = int(tid)
            self.tok_ring_pos[slot] = pos
        end_pos = abs_start + len(token_ids)
        if end_pos > self.total_tokens_seen:
            self.total_tokens_seen = end_pos

    def get_token(self, abs_pos: int) -> int:
        slot = abs_pos % self.tok_ring_len
        if int(self.tok_ring_pos[slot]) == abs_pos:
            return int(self.tok_ring[slot])
        return -1

    def get_token_span(self, start_pos: int, count: int) -> list[int]:
        out: list[int] = []
        L = self.tok_ring_len
        for p in range(start_pos, start_pos + count):
            slot = p % L
            if int(self.tok_ring_pos[slot]) == p:
                out.append(int(self.tok_ring[slot]))
        return out

    def decode_recent_window_text(
        self,
        tokenizer: Any | None,
        window_size: int,
        *,
        end_pos: int | None = None,
    ) -> str:
        """O(1) decode of the live GPU recent window strictly BEFORE `end_pos` from fixed `tok_ring`."""
        if tokenizer is None or self.total_tokens_seen <= 0:
            return ""
        hi = self.total_tokens_seen if end_pos is None else min(int(end_pos), self.total_tokens_seen)
        if hi <= 0:
            return ""
        start_p = max(0, hi - int(window_size))
        cnt = hi - start_p
        toks = self.get_token_span(start_p, cnt)
        if not toks:
            return ""
        try:
            return tokenizer.decode(toks, skip_special_tokens=True)
        except Exception:
            return ""

    def _live_priority(self, s: int, w: int, *, structured: bool = False) -> float:
        df_arr = self.struct_key_df if structured else self.key_df
        sp_arr = self.struct_key_spec if structured else self.key_spec
        df_val = max(1, int(df_arr[s, w]))
        idf_est = math.log(1.0 + (max(1, self.total_pages_seen) + 1.0) / (df_val + 0.5))
        return float(sp_arr[s, w]) * 2.0 + idf_est / (float(df_val) ** 0.35)

    def _find_or_alloc_way(self, h64: int, spec: float, *, structured: bool = False) -> tuple[int, int]:
        """O(1) 8-way set-associative lookup or live-IDF lowest-priority admission/eviction."""
        self._step_clock = (self._step_clock + 1) & 0xFFFFFFFF
        mask = self.struct_set_mask if structured else self.set_mask
        kh_arr = self.struct_key_hash if structured else self.key_hash
        df_arr = self.struct_key_df if structured else self.key_df
        sp_arr = self.struct_key_spec if structured else self.key_spec
        pr_arr = self.struct_key_prio if structured else self.key_prio
        ls_arr = self.struct_key_last_step if structured else self.key_last_step
        pb_arr = self.struct_post_blk if structured else self.post_blk
        pg_arr = self.struct_post_gen if structured else self.post_gen
        pt_arr = self.struct_post_tf if structured else self.post_tf
        ps_arr = self.struct_post_state if structured else self.post_state

        s = int(h64 & mask)
        row = kh_arr[s]

        # 1. Exact hit
        empty_way = -1
        for w in range(self.n_ways):
            kh = int(row[w])
            if kh == h64:
                return s, w
            if kh == 0 and empty_way < 0:
                empty_way = w

        # 2. Empty way available
        if empty_way >= 0:
            w = empty_way
        else:
            # 3. Evict minimum LIVE-IDF priority within this 8-way set (strictly O(1)!)
            min_w = 0
            min_p = self._live_priority(s, 0, structured=structured)
            for wi in range(1, self.n_ways):
                lp = self._live_priority(s, wi, structured=structured)
                if lp < min_p:
                    min_p = lp
                    min_w = wi
            new_idf = math.log(1.0 + (max(1, self.total_pages_seen) + 1.0) / 1.5)
            new_p = float(spec) * 2.0 + new_idf
            if new_p < min_p * 0.85 and float(sp_arr[s, min_w]) >= 1.10 and spec < 0.70:
                return s, -1
            w = min_w

        kh_arr[s, w] = np.uint64(h64)
        df_arr[s, w] = np.uint32(0)
        sp_arr[s, w] = np.float32(spec)
        pr_arr[s, w] = np.float32(spec + 1.0)
        ls_arr[s, w] = np.uint32(self._step_clock)
        pb_arr[s, w, :] = -1
        pg_arr[s, w, :] = 0
        pt_arr[s, w, :] = 0
        ps_arr[s, w, :] = STATE_EMPTY
        if structured:
            self.struct_post_anchor[s, w, :] = -1
        return s, w

    def lookup_df(self, h64: int, *, structured: bool | None = None) -> int:
        if h64 == 0:
            return 0
        if structured is not False:
            s_a = int(h64 & self.struct_set_mask)
            w_a = bdict_lookup_way_native(self.struct_key_hash, s_a, self.n_ways, h64)
            if w_a is not None:
                if w_a >= 0:
                    return int(self.struct_key_df[s_a, w_a])
            else:
                row_a = self.struct_key_hash[s_a]
                for w in range(self.n_ways):
                    if int(row_a[w]) == h64:
                        return int(self.struct_key_df[s_a, w])
            if structured is True:
                return 0
        s_b = int(h64 & self.set_mask)
        w_b = bdict_lookup_way_native(self.key_hash, s_b, self.n_ways, h64)
        if w_b is not None:
            return int(self.key_df[s_b, w_b]) if w_b >= 0 else 0
        row_b = self.key_hash[s_b]
        for w in range(self.n_ways):
            if int(row_b[w]) == h64:
                return int(self.key_df[s_b, w])
        return 0

    def register_posting(
        self,
        h64: int,
        blk_id: int,
        blk_gen: int,
        block_gen_arr: np.ndarray,
        *,
        tf: int = 1,
        spec: float = 0.5,
        state: int = STATE_ACTIVE,
        increment_df: bool = True,
        structured: bool = False,
        anchor_id: int = -1,
        block_sal_arr: np.ndarray | None = None,
        block_hits_arr: np.ndarray | None = None,
        block_orig_page_arr: np.ndarray | None = None,
        block_tier_arr: np.ndarray | None = None,
        tier_d_id: int = 3,
    ) -> None:
        """Inserts or updates `(blk_id, blk_gen)` under key `h64` in strict O(1) time.

        Table A (`structured=True`, M=24) adds Anchor-Dispersed retention: when full, prefers
        evicting a redundant posting from an over-represented anchor (`cnt >= 2`) before evicting
        the sole posting of an earlier session/file.
        """
        if h64 == 0 or blk_id < 0:
            return
        s, w = self._find_or_alloc_way(h64, spec, structured=structured)
        if w < 0:
            return
        df_arr = self.struct_key_df if structured else self.key_df
        sp_arr = self.struct_key_spec if structured else self.key_spec
        pr_arr = self.struct_key_prio if structured else self.key_prio
        ls_arr = self.struct_key_last_step if structured else self.key_last_step
        p_blk = self.struct_post_blk[s, w] if structured else self.post_blk[s, w]
        p_gen = self.struct_post_gen[s, w] if structured else self.post_gen[s, w]
        p_tf = self.struct_post_tf[s, w] if structured else self.post_tf[s, w]
        p_st = self.struct_post_state[s, w] if structured else self.post_state[s, w]
        p_anc = self.struct_post_anchor[s, w] if structured else None
        m_post = self.struct_max_postings if structured else self.max_postings

        if increment_df:
            cur_df = int(df_arr[s, w])
            if cur_df < 0x7FFFFFFF:
                df_arr[s, w] = np.uint32(cur_df + 1)
        if spec > float(sp_arr[s, w]):
            sp_arr[s, w] = np.float32(spec)

        df_val = max(1, int(df_arr[s, w]))
        idf_est = math.log(1.0 + (max(1, self.total_pages_seen) + 1.0) / (df_val + 0.5))
        pr_arr[s, w] = np.float32(float(sp_arr[s, w]) * 2.0 + idf_est / (float(df_val) ** 0.35))
        ls_arr[s, w] = np.uint32(self._step_clock)

        chosen = -1
        first_empty = -1
        for k in range(m_post):
            pb = int(p_blk[k])
            if pb == blk_id and int(p_gen[k]) == blk_gen:
                chosen = k
                break
            if first_empty < 0 and (pb < 0 or int(p_st[k]) == STATE_EMPTY):
                first_empty = k

        if chosen < 0 and first_empty >= 0:
            chosen = first_empty

        if chosen < 0:
            # Posting list is full -> compute anchor multiplicity & eviction rank (strictly O(1)!)
            anc_counts: dict[int, int] = {}
            if p_anc is not None:
                for k in range(m_post):
                    pb = int(p_blk[k])
                    if pb >= 0 and int(p_st[k]) == STATE_ACTIVE and int(p_gen[k]) == int(block_gen_arr[pb]):
                        ak = int(p_anc[k])
                        if ak >= 0:
                            anc_counts[ak] = anc_counts.get(ak, 0) + 1

            best_rank: tuple[int, int, int, float, int, int] = (999, 999, 999, 1e9, 999, 10**18)
            for k in range(m_post):
                pb = int(p_blk[k])
                st = int(p_st[k])
                if pb < 0 or st == STATE_EMPTY:
                    chosen = k
                    break
                if st == STATE_REVOKED:
                    rank = (0, 0, 0, 0.0, 0, k)
                elif int(p_gen[k]) != int(block_gen_arr[pb]):
                    rank = (1, 0, 0, 0.0, 0, k)
                elif st == STATE_SUPERSEDED:
                    rank = (2, 0, 0, 0.0, 0, k)
                else:
                    # Anchor-dispersed priority: over-represented anchor (`cnt >= 3` -> 0, `cnt == 2` -> 1) evicts before unique anchor (2)!
                    disp_tier = 2
                    if p_anc is not None:
                        ak = int(p_anc[k])
                        ac = anc_counts.get(ak, 1) if ak >= 0 else 1
                        if ac >= 3:
                            disp_tier = 0
                        elif ac == 2:
                            disp_tier = 1
                    is_td = 1 if (block_tier_arr is not None and int(block_tier_arr[pb]) == tier_d_id) else 0
                    sal_v = float(block_sal_arr[pb]) if block_sal_arr is not None else 0.0
                    hit_v = float(block_hits_arr[pb]) if block_hits_arr is not None else 0.0
                    util_v = round(sal_v + 0.5 * math.log1p(hit_v), 4)
                    op_v = int(block_orig_page_arr[pb]) if block_orig_page_arr is not None else k
                    rank = (3, disp_tier, is_td, util_v, int(p_tf[k]), op_v)
                if rank < best_rank:
                    best_rank = rank
                    chosen = k
            if chosen < 0:
                chosen = 0

        p_blk[chosen] = np.int32(blk_id)
        p_gen[chosen] = np.uint32(blk_gen)
        p_tf[chosen] = np.uint8(min(255, max(1, tf)))
        p_st[chosen] = np.uint8(state)
        if p_anc is not None:
            p_anc[chosen] = np.int16(anchor_id if -32768 <= anchor_id <= 32767 else -1)

    def _query_postings_table(
        self,
        h64: int,
        block_gen_arr: np.ndarray,
        block_state_arr: np.ndarray,
        *,
        structured: bool,
    ) -> tuple[int, float, list[tuple[int, int, int]]]:
        mask = self.struct_set_mask if structured else self.set_mask
        kh_arr = self.struct_key_hash if structured else self.key_hash
        df_arr = self.struct_key_df if structured else self.key_df
        sp_arr = self.struct_key_spec if structured else self.key_spec
        pb_arr = self.struct_post_blk if structured else self.post_blk
        pg_arr = self.struct_post_gen if structured else self.post_gen
        pt_arr = self.struct_post_tf if structured else self.post_tf
        ps_arr = self.struct_post_state if structured else self.post_state
        m_post = self.struct_max_postings if structured else self.max_postings

        s = int(h64 & mask)
        row = kh_arr[s]
        way = -1
        for w in range(self.n_ways):
            if int(row[w]) == h64:
                way = w
                break
        if way < 0:
            return 0, 0.0, []

        df = int(df_arr[s, way])
        spec = float(sp_arr[s, way])
        p_blk = pb_arr[s, way]
        p_gen = pg_arr[s, way]
        p_tf = pt_arr[s, way]
        p_st = ps_arr[s, way]
        out: list[tuple[int, int, int]] = []
        for k in range(m_post):
            pb = int(p_blk[k])
            if pb < 0:
                continue
            st_p = int(p_st[k])
            if st_p == STATE_EMPTY or st_p == STATE_REVOKED:
                continue
            if int(p_gen[k]) != int(block_gen_arr[pb]):
                p_blk[k] = -1
                p_st[k] = STATE_EMPTY
                continue
            st_b = int(block_state_arr[pb])
            if st_b == STATE_REVOKED or st_b == STATE_EMPTY:
                continue
            eff_st = STATE_SUPERSEDED if (st_p == STATE_SUPERSEDED or st_b == STATE_SUPERSEDED) else STATE_ACTIVE
            out.append((pb, int(p_tf[k]), eff_st))
        return df, spec, out

    def query_postings(
        self,
        h64: int,
        block_gen_arr: np.ndarray,
        block_state_arr: np.ndarray,
        *,
        structured: bool | None = None,
    ) -> tuple[int, float, list[tuple[int, int, int]]]:
        """Returns `(df, spec, [(blk_id, tf, eff_state), ...])` across Table A / Table B in O(1)."""
        if h64 == 0:
            return 0, 0.0, []
        if structured is True:
            return self._query_postings_table(h64, block_gen_arr, block_state_arr, structured=True)
        if structured is False:
            return self._query_postings_table(h64, block_gen_arr, block_state_arr, structured=False)
        df_a, sp_a, out_a = self._query_postings_table(h64, block_gen_arr, block_state_arr, structured=True)
        df_b, sp_b, out_b = self._query_postings_table(h64, block_gen_arr, block_state_arr, structured=False)
        if not out_b:
            return df_a, sp_a, out_a
        if not out_a:
            return df_b, sp_b, out_b
        seen = {pb for pb, _, _ in out_a}
        merged = list(out_a)
        for item in out_b:
            if item[0] not in seen:
                merged.append(item)
                seen.add(item[0])
        return max(df_a, df_b), max(sp_a, sp_b), merged

    # --- Fixed O(1) Structured Registry Operations (0 B dynamic growth!) ---
    def register_speaker(
        self,
        raw_name: str,
        page_id: int,
        blk_id: int = -1,
        blk_gen: int = 0,
    ) -> int:
        """Registers or updates a speaker/actor in the 64-slot Speaker Registry; returns `spk_id` (0..63) or -1."""
        rn = norm_identifier(raw_name)
        if not rn or rn in _NON_SPEAKER_LABELS:
            return -1
        h = hash_str_key(rn, namespace=5)
        for i in range(self.spk_cnt):
            if int(self.spk_hash[i]) == h:
                if int(self.spk_last_page[i]) != page_id:
                    self.spk_last_page[i] = page_id
                    if int(self.spk_msg_cnt[i]) < 0x7FFFFFFF:
                        self.spk_msg_cnt[i] = np.uint32(int(self.spk_msg_cnt[i]) + 1)
                if blk_id >= 0:
                    slot = int(max(0, int(self.spk_msg_cnt[i]) - 1)) % 8
                    self.spk_profile_blks[i, slot] = np.int32(blk_id)
                    self.spk_profile_gens[i, slot] = np.uint32(blk_gen)
                return i
        if self.spk_cnt < self.max_speakers:
            idx = self.spk_cnt
            self.spk_cnt += 1
        else:
            # Evict speaker with smallest message count & oldest last_page
            idx = int(min(range(self.max_speakers), key=lambda j: (int(self.spk_msg_cnt[j]), int(self.spk_last_page[j]))))
        b = raw_name.strip().encode("utf-8", errors="ignore")[:32]
        self.spk_hash[idx] = np.uint64(h)
        self.spk_name_bytes[idx, :] = 0
        self.spk_name_bytes[idx, : len(b)] = np.frombuffer(b, dtype=np.uint8)
        self.spk_name_len[idx] = np.uint8(len(b))
        self.spk_first_page[idx] = page_id
        self.spk_last_page[idx] = page_id
        self.spk_msg_cnt[idx] = np.uint32(1)
        self.spk_profile_blks[idx, :] = -1
        self.spk_profile_gens[idx, :] = 0
        if blk_id >= 0:
            self.spk_profile_blks[idx, 0] = np.int32(blk_id)
            self.spk_profile_gens[idx, 0] = np.uint32(blk_gen)
        return idx

    def get_speaker_name(self, spk_id: int) -> str:
        if spk_id < 0 or spk_id >= self.spk_cnt:
            return ""
        n = int(self.spk_name_len[spk_id])
        if n <= 0:
            return ""
        return bytes(self.spk_name_bytes[spk_id, :n].tolist()).decode("utf-8", errors="ignore")

    def find_speakers_in_text(self, text: str) -> list[tuple[int, str, str]]:
        """Finds registered non-generic speakers mentioned in `text` (O(64) scan)."""
        if not text or self.spk_cnt <= 0:
            return []
        t_low = text.lower()
        words = {norm_identifier(w) for w in _WORD_RE.findall(text)}
        hits: list[tuple[int, str, str]] = []
        for i in range(self.spk_cnt):
            raw = self.get_speaker_name(i)
            rn = norm_identifier(raw)
            if not rn or rn in _GENERIC_CHAT_ROLES:
                continue
            if rn in words or (len(rn) >= 3 and any(ord(c) > 127 for c in rn) and rn in t_low):
                hits.append((i, raw, rn))
        return hits

    def count_named_speakers(self) -> int:
        cnt = 0
        for i in range(self.spk_cnt):
            rn = norm_identifier(self.get_speaker_name(i))
            if rn and rn not in _GENERIC_CHAT_ROLES:
                cnt += 1
        return cnt

    def register_scope(
        self,
        raw_scope: str,
        page_id: int,
        blk_id: int = -1,
        blk_gen: int = 0,
        *,
        is_def: bool = False,
    ) -> int:
        """Registers or updates a file/module/symbol scope in the 128-slot Scope Registry."""
        rn = raw_scope.strip().lower()
        if not rn or len(rn) < 3:
            return -1
        h = hash_str_key(rn, namespace=6)
        for i in range(self.scope_cnt):
            if int(self.scope_hash[i]) == h:
                self.scope_latest_page[i] = page_id
                if blk_id >= 0 and is_def:
                    # Shift right to keep most recent definitions at front (0..7)
                    self.scope_def_blks[i, 1:] = self.scope_def_blks[i, :-1]
                    self.scope_def_gens[i, 1:] = self.scope_def_gens[i, :-1]
                    self.scope_def_blks[i, 0] = np.int32(blk_id)
                    self.scope_def_gens[i, 0] = np.uint32(blk_gen)
                return i
        if self.scope_cnt < self.max_scopes:
            idx = self.scope_cnt
            self.scope_cnt += 1
        else:
            idx = int(np.argmin(self.scope_latest_page))
        b = raw_scope.strip().encode("utf-8", errors="ignore")[:64]
        self.scope_hash[idx] = np.uint64(h)
        self.scope_name_bytes[idx, :] = 0
        self.scope_name_bytes[idx, : len(b)] = np.frombuffer(b, dtype=np.uint8)
        self.scope_name_len[idx] = np.uint8(len(b))
        self.scope_def_blks[idx, :] = -1
        self.scope_def_gens[idx, :] = 0
        self.scope_latest_page[idx] = page_id
        if blk_id >= 0 and is_def:
            self.scope_def_blks[idx, 0] = np.int32(blk_id)
            self.scope_def_gens[idx, 0] = np.uint32(blk_gen)
        return idx

    def lookup_scope(self, raw_scope: str, block_gen_arr: np.ndarray, block_state_arr: np.ndarray) -> tuple[int, list[int]]:
        rn = raw_scope.strip().lower()
        if not rn or self.scope_cnt <= 0:
            return -1, []
        h = hash_str_key(rn, namespace=6)
        for i in range(self.scope_cnt):
            if int(self.scope_hash[i]) == h:
                blks: list[int] = []
                for k in range(8):
                    pb = int(self.scope_def_blks[i, k])
                    if pb >= 0 and int(self.scope_def_gens[i, k]) == int(block_gen_arr[pb]) and int(block_state_arr[pb]) != STATE_REVOKED:
                        blks.append(pb)
                return i, blks
        return -1, []

    def register_directive(
        self,
        blk_id: int,
        blk_gen: int,
        orig_page: int,
        prio: float,
        *,
        scope_hash: int = 0,
    ) -> int:
        """Records an active directive/constraint block in the 64-slot Directive Registry."""
        if blk_id < 0:
            return -1
        # Update existing slot if same orig_page (e.g., Tier-R -> Tier-D promotion)
        for i in range(self.max_directives):
            if bool(self.dir_valid[i]) and int(self.dir_orig_page[i]) == orig_page:
                self.dir_blk[i] = np.int32(blk_id)
                self.dir_gen[i] = np.uint32(blk_gen)
                self.dir_state[i] = np.uint8(STATE_ACTIVE)
                self.dir_prio[i] = np.float32(max(float(self.dir_prio[i]), prio))
                return i
        chosen = -1
        for i in range(self.max_directives):
            if not bool(self.dir_valid[i]) or int(self.dir_state[i]) in (STATE_EMPTY, STATE_REVOKED):
                chosen = i
                break
        if chosen < 0:
            # Prefer evicting SUPERSEDED, then lowest-priority oldest directive
            chosen = int(min(
                range(self.max_directives),
                key=lambda i: (0 if int(self.dir_state[i]) == STATE_SUPERSEDED else 1, float(self.dir_prio[i]), int(self.dir_orig_page[i])),
            ))
        self.dir_blk[chosen] = np.int32(blk_id)
        self.dir_gen[chosen] = np.uint32(blk_gen)
        self.dir_state[chosen] = np.uint8(STATE_ACTIVE)
        self.dir_scope_hash[chosen] = np.uint64(scope_hash)
        self.dir_prio[chosen] = np.float32(prio)
        self.dir_orig_page[chosen] = orig_page
        self.dir_valid[chosen] = True
        self.dir_cnt = int(np.sum(self.dir_valid))
        return chosen

    def active_directives(
        self,
        block_gen_arr: np.ndarray,
        block_state_arr: np.ndarray,
    ) -> list[tuple[int, float, int]]:
        """Returns live `[(blk_id, prio, scope_hash), ...]` from the 64-slot Directive Registry in O(64)."""
        out: list[tuple[int, float, int]] = []
        for i in range(self.max_directives):
            if not bool(self.dir_valid[i]):
                continue
            pb = int(self.dir_blk[i])
            if pb < 0 or int(self.dir_gen[i]) != int(block_gen_arr[pb]):
                continue
            st = int(block_state_arr[pb])
            if st != STATE_ACTIVE:
                self.dir_state[i] = np.uint8(st)
                continue
            out.append((pb, float(self.dir_prio[i]), int(self.dir_scope_hash[i])))
        out.sort(key=lambda x: -x[1])
        return out

    def register_anchor(
        self,
        orig_page: int,
        blk_id: int,
        blk_gen: int,
        span_start: int,
        span_end: int,
        *,
        date_hash: int = 0,
    ) -> int:
        """Registers a Temporal/Structural Anchor in the 128-slot ring; returns `anchor_id` (0..127)."""
        # Update existing slot if same orig_page
        for i in range(self.max_anchors):
            if bool(self.anc_valid[i]) and int(self.anc_orig_page[i]) == orig_page:
                self.anc_blk[i] = np.int32(blk_id)
                self.anc_gen[i] = np.uint32(blk_gen)
                if date_hash != 0:
                    self.anc_date_hash[i] = np.uint64(date_hash)
                return i
        idx = self.anc_ptr
        self.anc_ptr = (self.anc_ptr + 1) % self.max_anchors
        self.anc_orig_page[idx] = orig_page
        self.anc_blk[idx] = np.int32(blk_id)
        self.anc_gen[idx] = np.uint32(blk_gen)
        self.anc_date_hash[idx] = np.uint64(date_hash)
        self.anc_span[idx, 0] = span_start
        self.anc_span[idx, 1] = span_end
        self.anc_valid[idx] = True
        self.anc_cnt = min(self.max_anchors, self.anc_cnt + 1)
        return idx

    def lookup_anchor_block(
        self,
        anchor_id: int,
        block_gen_arr: np.ndarray,
        block_state_arr: np.ndarray,
    ) -> tuple[int, int]:
        """Returns `(blk_id_or_neg1, orig_page)` for an anchor_id in O(1)."""
        if anchor_id < 0 or anchor_id >= self.max_anchors or not bool(self.anc_valid[anchor_id]):
            return -1, -1
        op = int(self.anc_orig_page[anchor_id])
        pb = int(self.anc_blk[anchor_id])
        if pb >= 0 and int(self.anc_gen[anchor_id]) == int(block_gen_arr[pb]) and int(block_state_arr[pb]) != STATE_REVOKED:
            return pb, op
        return -1, op

    def set_tier_d_metadata(
        self,
        d_local_idx: int,
        fact_hash: int,
        ent_hashes: list[int],
        attr_hashes: list[int],
        spec: float,
        *,
        is_cont: bool = False,
        kind: int = 1,
        dict_class: int = DICT_ENTITY,
    ) -> None:
        self.tier_d_fact_hash[d_local_idx] = np.uint64(fact_hash)
        self.tier_d_ent_hashes[d_local_idx, :] = 0
        for i, eh in enumerate(ent_hashes[:8]):
            self.tier_d_ent_hashes[d_local_idx, i] = np.uint64(eh)
        self.tier_d_attr_hashes[d_local_idx, :] = 0
        for i, ah in enumerate(attr_hashes[:8]):
            self.tier_d_attr_hashes[d_local_idx, i] = np.uint64(ah)
        self.tier_d_spec[d_local_idx] = np.float32(spec)
        self.tier_d_is_cont[d_local_idx] = bool(is_cont)
        self.tier_d_kind[d_local_idx] = np.uint8(kind)
        self.tier_d_class[d_local_idx] = np.uint8(DICT_ELASTIC if kind == 0 else dict_class)

    def find_superseded_tier_d_locals(
        self,
        new_ent_hashes: list[int],
        new_attr_hashes: list[int],
        d_off: int,
        block_state_arr: np.ndarray,
        block_valid_arr: np.ndarray,
        *,
        exclude_local: int = -1,
    ) -> list[int]:
        """Carbon MAJOR-3 safe revision matching over fixed N_D=256 slots (O(1)).

        Requires >=1 shared primary entity hash AND >=1 shared non-stop attribute/predicate stem hash.
        """
        if not new_ent_hashes or not new_attr_hashes:
            return []
        ent_set = set(h for h in new_ent_hashes if h != 0)
        attr_set = set(h for h in new_attr_hashes if h != 0)
        if not ent_set or not attr_set:
            return []
        matched: list[int] = []
        for dl in range(self.n_dict_blocks):
            if dl == exclude_local:
                continue
            gb = d_off + dl
            if not bool(block_valid_arr[gb]) or int(block_state_arr[gb]) != STATE_ACTIVE:
                continue
            row_e = self.tier_d_ent_hashes[dl]
            ent_hit = False
            for j in range(row_e.shape[0]):
                ev = int(row_e[j])
                if ev != 0 and ev in ent_set:
                    ent_hit = True
                    break
            if not ent_hit:
                continue
            row_a = self.tier_d_attr_hashes[dl]
            attr_hit = False
            for j in range(row_a.shape[0]):
                av = int(row_a[j])
                if av != 0 and av in attr_set:
                    attr_hit = True
                    break
            if attr_hit:
                matched.append(dl)
        return matched
