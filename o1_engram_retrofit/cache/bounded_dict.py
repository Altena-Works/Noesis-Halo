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

# 2-bit belief states (SPEC §5.1 / RPER v0.3)
STATE_EMPTY: int = 0       # 00
STATE_ACTIVE: int = 1      # 01
STATE_SUPERSEDED: int = 2  # 10
STATE_REVOKED: int = 3     # 11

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

# SplitMix64 constants for fast deterministic 64-bit hashing (0 never returned; reserved for Empty)
_MASK64 = (1 << 64) - 1


def hash_u64_bytes(data: bytes, salt: int = 0x9E3779B97F4A7C15) -> int:
    """Deterministic FNV-1a + SplitMix64 finalizer returning a non-zero uint64."""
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
    """Strict-O(1) 8-Way Set-Associative Pure-RAM Identifier & Rare-Token Dictionary.

    Memory layout is 100% pre-allocated at `__init__` as fixed NumPy arrays:
      - `V_dict = n_sets * n_ways` (default `2048 * 8 = 16,384` keys)
      - `M_post = max_postings` (default `8` postings per key)
      - `disk_spill_enabled = False` hard-enforced (raises ValueError if True)
    """

    def __init__(
        self,
        *,
        max_keys: int = 16384,
        max_postings: int = 16,
        n_ways: int = 8,
        n_dict_blocks: int = 256,
        tok_ring_len: int = 1280,
        disk_spill_enabled: bool = False,
    ) -> None:
        if disk_spill_enabled:
            raise ValueError("BoundedIdentifierDict strictly forbids disk_spill_enabled=True in Strict-O(1) mode.")
        self.n_ways = int(n_ways)
        # Round n_sets to power of 2 for bitmask indexing
        raw_sets = max(16, int(max_keys) // self.n_ways)
        n_sets = 1
        while n_sets < raw_sets:
            n_sets <<= 1
        self.n_sets = n_sets
        self.set_mask = n_sets - 1
        self.max_keys = n_sets * self.n_ways
        self.max_postings = int(max_postings)
        self.n_dict_blocks = int(n_dict_blocks)
        self.tok_ring_len = int(tok_ring_len)
        self.disk_spill_enabled = False

        # Fixed O(1) Token Ring [tok_ring_len]
        self.tok_ring = np.zeros((self.tok_ring_len,), dtype=np.int32)
        self.tok_ring_pos = np.full((self.tok_ring_len,), -1, dtype=np.int64)
        self.total_tokens_seen: int = 0
        self.total_pages_seen: int = 0

        # 8-Way Set-Associative Key Table [n_sets, n_ways]
        self.key_hash = np.zeros((self.n_sets, self.n_ways), dtype=np.uint64)
        self.key_df = np.zeros((self.n_sets, self.n_ways), dtype=np.uint32)
        self.key_spec = np.zeros((self.n_sets, self.n_ways), dtype=np.float32)
        self.key_prio = np.zeros((self.n_sets, self.n_ways), dtype=np.float32)
        self.key_last_step = np.zeros((self.n_sets, self.n_ways), dtype=np.uint32)

        # Fixed Posting Lists [n_sets, n_ways, max_postings]
        self.post_blk = np.full((self.n_sets, self.n_ways, self.max_postings), -1, dtype=np.int32)
        self.post_gen = np.zeros((self.n_sets, self.n_ways, self.max_postings), dtype=np.uint32)
        self.post_tf = np.zeros((self.n_sets, self.n_ways, self.max_postings), dtype=np.uint8)
        self.post_state = np.zeros((self.n_sets, self.n_ways, self.max_postings), dtype=np.uint8)

        # Tier-D Fixed Revision Metadata [n_dict_blocks] (0 B dynamic growth!)
        self.tier_d_fact_hash = np.zeros((self.n_dict_blocks,), dtype=np.uint64)
        self.tier_d_ent_hashes = np.zeros((self.n_dict_blocks, 8), dtype=np.uint64)
        self.tier_d_attr_hashes = np.zeros((self.n_dict_blocks, 8), dtype=np.uint64)
        self.tier_d_spec = np.zeros((self.n_dict_blocks,), dtype=np.float32)
        self.tier_d_is_cont = np.zeros((self.n_dict_blocks,), dtype=np.bool_)
        self.tier_d_kind = np.zeros((self.n_dict_blocks,), dtype=np.uint8)  # 0=victim-cache rescue, 1=rare-ID pin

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
        self.tier_d_fact_hash.fill(0)
        self.tier_d_ent_hashes.fill(0)
        self.tier_d_attr_hashes.fill(0)
        self.tier_d_spec.fill(0.0)
        self.tier_d_is_cont.fill(False)
        self.tier_d_kind.fill(0)
        self._step_clock = 0

    def host_bytes(self) -> int:
        arrs = (
            self.tok_ring,
            self.tok_ring_pos,
            self.key_hash,
            self.key_df,
            self.key_spec,
            self.key_prio,
            self.key_last_step,
            self.post_blk,
            self.post_gen,
            self.post_tf,
            self.post_state,
            self.tier_d_fact_hash,
            self.tier_d_ent_hashes,
            self.tier_d_attr_hashes,
            self.tier_d_spec,
            self.tier_d_is_cont,
            self.tier_d_kind,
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

    def _live_priority(self, s: int, w: int) -> float:
        df_val = max(1, int(self.key_df[s, w]))
        idf_est = math.log(1.0 + (max(1, self.total_pages_seen) + 1.0) / (df_val + 0.5))
        return float(self.key_spec[s, w]) * 2.0 + idf_est / (float(df_val) ** 0.35)

    def _find_or_alloc_way(self, h64: int, spec: float) -> tuple[int, int]:
        """O(1) 8-way set-associative lookup or live-IDF lowest-priority admission/eviction."""
        self._step_clock = (self._step_clock + 1) & 0xFFFFFFFF
        s = int(h64 & self.set_mask)
        row = self.key_hash[s]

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
            min_p = self._live_priority(s, 0)
            for wi in range(1, self.n_ways):
                lp = self._live_priority(s, wi)
                if lp < min_p:
                    min_p = lp
                    min_w = wi
            # Admission control: do not let a low-specificity generic token evict a rare high-spec identifier!
            new_idf = math.log(1.0 + (max(1, self.total_pages_seen) + 1.0) / 1.5)
            new_p = float(spec) * 2.0 + new_idf
            if new_p < min_p * 0.85 and float(self.key_spec[s, min_w]) >= 1.10 and spec < 0.70:
                return s, -1
            w = min_w

        self.key_hash[s, w] = np.uint64(h64)
        self.key_df[s, w] = np.uint32(0)
        self.key_spec[s, w] = np.float32(spec)
        self.key_prio[s, w] = np.float32(spec + 1.0)
        self.key_last_step[s, w] = np.uint32(self._step_clock)
        self.post_blk[s, w, :] = -1
        self.post_gen[s, w, :] = 0
        self.post_tf[s, w, :] = 0
        self.post_state[s, w, :] = STATE_EMPTY
        return s, w

    def lookup_df(self, h64: int) -> int:
        if h64 == 0:
            return 0
        s = int(h64 & self.set_mask)
        row = self.key_hash[s]
        for w in range(self.n_ways):
            if int(row[w]) == h64:
                return int(self.key_df[s, w])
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
        block_sal_arr: np.ndarray | None = None,
        block_hits_arr: np.ndarray | None = None,
        block_orig_page_arr: np.ndarray | None = None,
        block_tier_arr: np.ndarray | None = None,
        tier_d_id: int = 3,
    ) -> None:
        """Inserts or updates `(blk_id, blk_gen)` under key `h64` in strict O(1) time.

        Carbon MAJOR-3: Fixes slot-0 thrashing bug by ordering live Active posting eviction by
        `(is_tier_d, salience + 0.5*log1p(hits), tf, orig_page)` — 0 B extra RAM, chunk-invariant!
        """
        if h64 == 0 or blk_id < 0:
            return
        s, w = self._find_or_alloc_way(h64, spec)
        if w < 0:
            return
        if increment_df:
            cur_df = int(self.key_df[s, w])
            if cur_df < 0x7FFFFFFF:
                self.key_df[s, w] = np.uint32(cur_df + 1)
        if spec > float(self.key_spec[s, w]):
            self.key_spec[s, w] = np.float32(spec)

        # Priority favors rare high-specificity keys (df=1..4) and recent touch
        df_val = max(1, int(self.key_df[s, w]))
        idf_est = math.log(1.0 + (max(1, self.total_pages_seen) + 1.0) / (df_val + 0.5))
        self.key_prio[s, w] = np.float32(float(self.key_spec[s, w]) * 2.0 + idf_est / (float(df_val) ** 0.35))
        self.key_last_step[s, w] = np.uint32(self._step_clock)

        p_blk = self.post_blk[s, w]
        p_gen = self.post_gen[s, w]
        p_tf = self.post_tf[s, w]
        p_st = self.post_state[s, w]

        # Check if same (blk_id, blk_gen) already exists
        chosen = -1
        for k in range(self.max_postings):
            pb = int(p_blk[k])
            if pb == blk_id and int(p_gen[k]) == blk_gen:
                chosen = k
                break

        if chosen < 0:
            # Slot selection order: Empty -> Revoked -> Stale (gen mismatch) -> Superseded -> lowest utility Active
            best_rank: tuple[int, int, float, int, int] = (999, 999, 1e9, 999, 10**18)
            for k in range(self.max_postings):
                pb = int(p_blk[k])
                st = int(p_st[k])
                if pb < 0 or st == STATE_EMPTY:
                    chosen = k
                    break
                if st == STATE_REVOKED:
                    rank = (0, 0, 0.0, 0, k)
                elif int(p_gen[k]) != int(block_gen_arr[pb]):
                    rank = (1, 0, 0.0, 0, k)
                elif st == STATE_SUPERSEDED:
                    rank = (2, 0, 0.0, 0, k)
                else:
                    is_td = 1 if (block_tier_arr is not None and int(block_tier_arr[pb]) == tier_d_id) else 0
                    sal_v = float(block_sal_arr[pb]) if block_sal_arr is not None else 0.0
                    hit_v = float(block_hits_arr[pb]) if block_hits_arr is not None else 0.0
                    util_v = round(sal_v + 0.5 * math.log1p(hit_v), 4)
                    op_v = int(block_orig_page_arr[pb]) if block_orig_page_arr is not None else k
                    rank = (3, is_td, util_v, int(p_tf[k]), op_v)
                if rank < best_rank:
                    best_rank = rank
                    chosen = k
            if chosen < 0:
                chosen = 0

        p_blk[chosen] = np.int32(blk_id)
        p_gen[chosen] = np.uint32(blk_gen)
        p_tf[chosen] = np.uint8(min(255, max(1, tf)))
        p_st[chosen] = np.uint8(state)

    def query_postings(
        self,
        h64: int,
        block_gen_arr: np.ndarray,
        block_state_arr: np.ndarray,
    ) -> tuple[int, float, list[tuple[int, int, int]]]:
        """Returns `(df, spec, [(blk_id, tf, eff_state), ...])` filtering stale & Revoked entries in O(1)."""
        if h64 == 0:
            return 0, 0.0, []
        s = int(h64 & self.set_mask)
        row = self.key_hash[s]
        way = -1
        for w in range(self.n_ways):
            if int(row[w]) == h64:
                way = w
                break
        if way < 0:
            return 0, 0.0, []

        df = int(self.key_df[s, way])
        spec = float(self.key_spec[s, way])
        p_blk = self.post_blk[s, way]
        p_gen = self.post_gen[s, way]
        p_tf = self.post_tf[s, way]
        p_st = self.post_state[s, way]
        out: list[tuple[int, int, int]] = []
        for k in range(self.max_postings):
            pb = int(p_blk[k])
            if pb < 0:
                continue
            st_p = int(p_st[k])
            if st_p == STATE_EMPTY or st_p == STATE_REVOKED:
                continue
            if int(p_gen[k]) != int(block_gen_arr[pb]):
                # O(1) lazy stale invalidation
                p_blk[k] = -1
                p_st[k] = STATE_EMPTY
                continue
            st_b = int(block_state_arr[pb])
            if st_b == STATE_REVOKED or st_b == STATE_EMPTY:
                continue
            eff_st = STATE_SUPERSEDED if (st_p == STATE_SUPERSEDED or st_b == STATE_SUPERSEDED) else STATE_ACTIVE
            out.append((pb, int(p_tf[k]), eff_st))
        return df, spec, out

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
