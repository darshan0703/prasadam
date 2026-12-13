"""
Page-Aware Dynamic STT Vocabulary Builder for Prasadam Whisper Acoustic Prompting.

Strictly a recognition-hint builder for English Whisper decoding:
- NEVER triggers navigation, cart changes, or POS decisions.
- NEVER applied to Kannada/non-English decoding (`decode_lang != "en"`).
- Enforces a 5-tier priority architecture within Whisper's safe prompt budget
  (215 tokens <= Whisper's 223-token `n_text_ctx // 2 - 1` limit):
    1. Current page vocabulary
    2. Previous page vocabulary
    3. Predicted next-page vocabulary (from production learning engine when evidence is sufficient)
    4. Remaining restaurant vocabulary
    5. General customer speech vocabulary
- Pre-deduplicates normalized terms across all 5 tiers before token budgeting.
- Applies protected per-tier token allocations with cascading unused capacity so
  high-volume sections never starve predicted/previous/general speech cues.
- Caches page vocabulary, predicted vocabulary, final prompt strings, and
  pre-tokenized Whisper prompt token IDs keyed cleanly by scope & revisions.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from behavior_learning import (
    BehaviorLearningEngine,
    behavior_learning_engine,
    canonical_page_key,
    compute_time_context,
    parse_page_key,
)
from menu_data import (
    ALL_ITEMS_BY_ID,
    MENU_STRUCTURE,
    SECTION_ITEMS_DB,
    VALID_SECTION_IDS,
    build_catalogue_metadata,
)

try:
    from whisper.tokenizer import get_tokenizer as _get_whisper_tokenizer
except Exception:  # pragma: no cover
    _get_whisper_tokenizer = None

DEFAULT_MAX_PROMPT_CHARS = 880
DEFAULT_MAX_PROMPT_TOKENS = 215  # Safely inside Whisper's 223-token prompt limit (448 // 2 - 1)
DEFAULT_STALE_CONTEXT_SECONDS = 300.0
DEFAULT_PREDICTION_CACHE_TTL_SECONDS = 30.0
DEFAULT_CACHE_MAX_ENTRIES = 512

TIER_ORDER: Tuple[str, ...] = (
    "current_page",
    "previous_page",
    "predicted_next",
    "remaining_restaurant",
    "general_speech",
)

PROTECTED_TIER_ORDER: Tuple[str, ...] = (
    "current_page",
    "previous_page",
    "predicted_next",
    "general_speech",
)

DEFAULT_TIER_TARGETS: Dict[str, int] = {
    "current_page": 120,
    "previous_page": 35,
    "predicted_next": 35,
    "general_speech": 15,
    "remaining_restaurant": 0,  # Leftover capacity only; never consumes protected space
}

_SECTION_META, _CATEGORY_META, _ = build_catalogue_metadata(MENU_STRUCTURE, SECTION_ITEMS_DB)

_PREFIX = "Prasadam South and North Indian pure-veg kiosk order. Menu dishes: "

_SIGNATURE_TERMS: List[str] = [
    "North Indian Meals",
    "North Meals (Limited)",
    "South Indian Meals",
    "South Meals",
    "Masala Dosa",
    "Ghee Roast Masala Dosa",
    "Set Dosa",
    "Rava Idly",
    "Vada",
    "Bisi Bele Bath",
    "Black Coffee",
    "Filter Coffee",
    "Masala Tea",
    "Badam Milk",
    "Paneer Butter Masala",
    "Dal Fry",
    "Naan",
    "Roti",
    "Gulab Jamun",
]

_GENERAL_CUSTOMER_SPEECH_TERMS: List[str] = [
    "one",
    "two",
    "three",
    "add",
    "remove",
    "without ghee",
    "Jain",
    "less spicy",
    "show menu",
    "checkout",
    "cart",
]


def _clean_term(raw_term: Optional[str]) -> str:
    """Normalizes leading/trailing and repeated internal whitespace."""
    return re.sub(r"\s+", " ", (raw_term or "").strip())


def _normalize_dedup_key(term: str) -> str:
    """
    Produces a deduplication key normalizing case, whitespace, and genuinely
    equivalent punctuation while preserving distinct menu items (e.g. `Idly (1)` vs `Idly (2)`)
    and meaningful acoustic variants (e.g. `Mangalore Bun's` vs `Mangalore Buns`,
    `North Meals (Limited)` vs `North Meals`).
    """
    cleaned = _clean_term(term).lower()
    if not cleaned:
        return ""
    cleaned = cleaned.replace("’", "'").replace("‘", "'")
    cleaned = re.sub(r"\s*([/-])\s*", r"\1", cleaned)
    cleaned = re.sub(r"\s*&\s*", " & ", cleaned)
    cleaned = cleaned.strip(".,;:!?\"` ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _compute_catalogue_version() -> str:
    """Computes a stable digest over the authoritative menu structure and items."""
    h = hashlib.sha1()
    for g in MENU_STRUCTURE:
        h.update(str(g.get("id", "")).encode("utf-8"))
        h.update(str(g.get("title_english", "")).encode("utf-8"))
    for sec_id in sorted(SECTION_ITEMS_DB.keys()):
        h.update(sec_id.encode("utf-8"))
        for it in SECTION_ITEMS_DB[sec_id]:
            line = f"{it.get('id','')}|{it.get('name','')}|{it.get('available',True)}|{it.get('requires_review',False)}"
            h.update(line.encode("utf-8"))
    return h.hexdigest()[:12]


def _derive_section_acoustic_terms(section_id: str, canonical_name: Optional[str]) -> List[str]:
    """Derives acoustic section phrasing directly from canonical MENU_STRUCTURE names."""
    out: List[str] = []
    name = _clean_term(canonical_name)
    if name:
        out.append(name)
        if "/" in name:
            for part in name.split("/"):
                part_clean = _clean_term(part)
                if part_clean:
                    out.append(part_clean)
        for prefix in ("Indian ", "North Indian ", "South Indian "):
            if name.startswith(prefix) and len(name) > len(prefix):
                out.append(_clean_term(name[len(prefix):]))
        if name.endswith(" Items") and len(name) > len(" Items"):
            out.append(_clean_term(name[: -len(" Items")]))
        if name.endswith(" Special") and len(name) > len(" Special"):
            stem = _clean_term(name[: -len(" Special")])
            if stem:
                out.append(stem)
    if section_id == "meals":
        out.extend(["North Indian Meals", "South Indian Meals", "Meals"])
    elif section_id == "dose_special":
        out.extend(["Dosa", "Dosas"])
    elif section_id == "kofta":
        out.append("Koftas")
    return out


def _derive_acoustic_variants(name: str, *, section_id: Optional[str] = None) -> List[str]:
    """
    Derives clean English acoustic spelling variants directly from an authoritative menu dish name
    without altering menu catalog truth (used strictly as Whisper prompt hints).
    """
    clean = _clean_term(name)
    if not clean:
        return []
    variants: List[str] = [clean]

    # Strip trailing pack counts like "(1)" or "(2)" so bare dish pronunciation is also hinted
    no_pack = re.sub(r"\s*\(\d+\)\s*$", "", clean).strip()
    if no_pack and no_pack != clean:
        variants.append(no_pack)

    # Strip non-numeric qualifier parentheticals like "(Limited)" -> "North Meals"
    no_paren = re.sub(r"\s*\([^)]*\)\s*", " ", clean).strip()
    no_paren = re.sub(r"\s+", " ", no_paren)
    if no_paren and no_paren not in variants:
        variants.append(no_paren)

    # Simplify possessive apostrophes e.g. "Mangalore Bun's" -> "Mangalore Buns"
    no_apos = clean.replace("'s", "s").replace("’s", "s")
    if no_apos != clean and no_apos not in variants:
        variants.append(no_apos)
    no_apos_nopack = re.sub(r"\s*\(\d+\)\s*$", "", no_apos).strip()
    if no_apos_nopack and no_apos_nopack not in variants:
        variants.append(no_apos_nopack)

    # Authoritative meals section phrasing used heavily by Indian English speakers
    if section_id == "meals":
        low = clean.lower()
        if "north" in low and "North Indian Meals" not in variants:
            variants.append("North Indian Meals")
        if "south" in low and "South Indian Meals" not in variants:
            variants.append("South Indian Meals")

    return variants


class _BoundedLRUCache:
    """Simple thread-safe bounded OrderedDict cache."""

    def __init__(self, max_entries: int = DEFAULT_CACHE_MAX_ENTRIES) -> None:
        self._max_entries = max(16, int(max_entries))
        self._data: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any) -> Tuple[bool, Any]:
        if key not in self._data:
            return False, None
        self._data.move_to_end(key)
        return True, self._data[key]

    def set(self, key: Any, value: Any) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self._max_entries:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


class DynamicSTTVocabularyBuilder:
    """
    Builds page-aware, protected-tier token-budgeted English Whisper acoustic prompts
    backed by menu data and eligible production transition predictions, with caching.
    """

    def __init__(
        self,
        *,
        learning_engine: Optional[BehaviorLearningEngine] = None,
        max_chars: int = DEFAULT_MAX_PROMPT_CHARS,
        max_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
        stale_seconds: Optional[float] = None,
        prediction_cache_ttl_seconds: Optional[float] = None,
        tier_targets: Optional[Dict[str, int]] = None,
    ) -> None:
        self._learning_engine = learning_engine or behavior_learning_engine
        self._max_chars = max(200, int(max_chars))
        self._max_tokens = max(60, min(220, int(max_tokens)))
        self._stale_seconds = float(
            stale_seconds
            if stale_seconds is not None
            else float(os.getenv("PRASADAM_STT_CONTEXT_STALE_SECONDS", str(DEFAULT_STALE_CONTEXT_SECONDS)))
        )
        self._prediction_ttl_seconds = max(
            0.0,
            float(
                prediction_cache_ttl_seconds
                if prediction_cache_ttl_seconds is not None
                else float(os.getenv("PRASADAM_STT_PREDICTION_CACHE_TTL_SECONDS", str(DEFAULT_PREDICTION_CACHE_TTL_SECONDS)))
            ),
        )
        self._tier_targets = dict(DEFAULT_TIER_TARGETS)
        if tier_targets:
            for k, v in tier_targets.items():
                if k in self._tier_targets:
                    self._tier_targets[k] = max(0, int(v))

        self._catalogue_version = _compute_catalogue_version()
        self._cache_lock = threading.RLock()
        self._page_vocab_cache = _BoundedLRUCache(DEFAULT_CACHE_MAX_ENTRIES)
        self._prediction_cache = _BoundedLRUCache(DEFAULT_CACHE_MAX_ENTRIES)
        self._prompt_cache = _BoundedLRUCache(DEFAULT_CACHE_MAX_ENTRIES)
        self._fallback_cache: Optional[Dict[str, Any]] = None

        self._tokenizer = None
        if _get_whisper_tokenizer is not None:
            try:
                self._tokenizer = _get_whisper_tokenizer(multilingual=False, language="en", task="transcribe")
            except Exception:
                self._tokenizer = None

    @property
    def catalogue_version(self) -> str:
        return self._catalogue_version

    def invalidate_caches(self) -> None:
        """Clears all vocabulary, prediction, and assembled prompt caches."""
        with self._cache_lock:
            self._page_vocab_cache.clear()
            self._prediction_cache.clear()
            self._prompt_cache.clear()
            self._fallback_cache = None

    def tokenize_prompt(self, prompt_text: str) -> List[int]:
        """
        Encodes a prompt string using Whisper's exact `DecodingTask._get_initial_tokens`
        convention (`" " + prompt.strip()`).
        """
        stripped = (prompt_text or "").strip()
        if not stripped or self._tokenizer is None:
            return []
        try:
            return list(self._tokenizer.encode(" " + stripped))
        except Exception:
            return []

    def count_prompt_tokens(self, prompt_text: str) -> int:
        """Counts exact Whisper initial-prompt tokens for `prompt_text`."""
        toks = self.tokenize_prompt(prompt_text)
        if toks:
            return len(toks)
        stripped = (prompt_text or "").strip()
        return len(stripped.split()) if stripped else 0

    def _fits_budget(self, prompt_text: str) -> Tuple[bool, Optional[str], int]:
        if len(prompt_text) > self._max_chars:
            return False, "char_limit_exceeded", self.count_prompt_tokens(prompt_text)
        tok_count = self.count_prompt_tokens(prompt_text)
        if tok_count > self._max_tokens:
            return False, "token_budget_exceeded", tok_count
        return True, None, tok_count

    @staticmethod
    def _assemble_prompt_from_slots(prefix: str, slots: Dict[str, List[str]]) -> str:
        flat: List[str] = []
        for tname in TIER_ORDER:
            flat.extend(slots.get(tname) or [])
        if not flat:
            return prefix.rstrip(": ") + "."
        return f"{prefix}{', '.join(flat)}."

    def _deduplicate_tiers(
        self,
        raw_tiers: List[Tuple[str, List[str]]],
    ) -> Tuple[Dict[str, List[str]], Dict[str, List[Dict[str, str]]]]:
        seen_keys: set[str] = set()
        deduped: Dict[str, List[str]] = {tname: [] for tname, _ in raw_tiers}
        excluded: Dict[str, List[Dict[str, str]]] = {tname: [] for tname, _ in raw_tiers}

        for tname, terms in raw_tiers:
            for raw in terms:
                cleaned = _clean_term(raw)
                if not cleaned:
                    continue
                dkey = _normalize_dedup_key(cleaned)
                if not dkey:
                    continue
                if dkey in seen_keys:
                    excluded[tname].append({"term": cleaned, "reason": "duplicate"})
                    continue
                seen_keys.add(dkey)
                deduped[tname].append(cleaned)

        return deduped, excluded

    def _build_budgeted_prompt(
        self,
        *,
        prefix: str,
        raw_tiers: List[Tuple[str, List[str]]],
    ) -> Dict[str, Any]:
        """
        1. Pre-deduplicates across all 5 tiers before any token budgeting.
        2. Allocates protected token quotas to Tiers 1, 2, 3, and 5 so neither
           long current/previous sections nor Tier 4 (remaining restaurant) can
           starve predicted or general speech vocabulary.
        3. Cascades leftover capacity in strict priority order 1 -> 2 -> 3 -> 4 -> 5.
        4. Records exact per-tier token counts, accepted terms, and excluded terms+reasons.
        """
        deduped, excluded_by_tier = self._deduplicate_tiers(raw_tiers)

        slots: Dict[str, List[str]] = {tname: [] for tname in TIER_ORDER}
        skipped_pass1: Dict[str, List[str]] = {tname: [] for tname in TIER_ORDER}
        pass1_tier_tokens: Dict[str, int] = {tname: 0 for tname in TIER_ORDER}

        empty_prompt = self._assemble_prompt_from_slots(prefix, slots)
        base_tokens = self.count_prompt_tokens(empty_prompt)
        running_tokens = base_tokens

        # Pass 1: Protected tier allocations in priority order (1 -> 2 -> 3 -> 5)
        for idx, tname in enumerate(PROTECTED_TIER_ORDER):
            cands = deduped.get(tname) or []
            if not cands:
                continue
            target_cap = self._tier_targets.get(tname, 0)
            later_reserved = sum(
                max(0, self._tier_targets.get(lt, 0) - pass1_tier_tokens[lt])
                for lt in PROTECTED_TIER_ORDER[idx + 1 :]
                if deduped.get(lt)
            )
            allowed_total_now = max(base_tokens, self._max_tokens - later_reserved)

            for term in cands:
                if pass1_tier_tokens[tname] >= target_cap or running_tokens >= allowed_total_now:
                    skipped_pass1[tname].append(term)
                    continue
                cand_slots = {k: list(v) for k, v in slots.items()}
                cand_slots[tname].append(term)
                cand_prompt = self._assemble_prompt_from_slots(prefix, cand_slots)
                if len(cand_prompt) > self._max_chars:
                    skipped_pass1[tname].append(term)
                    continue
                new_toks = self.count_prompt_tokens(cand_prompt)
                delta = max(0, new_toks - running_tokens)
                if new_toks > allowed_total_now or (pass1_tier_tokens[tname] + delta) > target_cap:
                    skipped_pass1[tname].append(term)
                    continue
                slots[tname].append(term)
                pass1_tier_tokens[tname] += delta
                running_tokens = new_toks

        # Pass 2: Cascade remaining unused capacity in strict priority order 1..5
        # Remaining restaurant (Tier 4) is ONLY filled here, never touching protected allocations.
        overflow_pool: Dict[str, List[str]] = {
            "current_page": skipped_pass1["current_page"],
            "previous_page": skipped_pass1["previous_page"],
            "predicted_next": skipped_pass1["predicted_next"],
            "remaining_restaurant": deduped.get("remaining_restaurant") or [],
            "general_speech": skipped_pass1["general_speech"],
        }
        for tname in TIER_ORDER:
            for term in overflow_pool[tname]:
                cand_slots = {k: list(v) for k, v in slots.items()}
                cand_slots[tname].append(term)
                cand_prompt = self._assemble_prompt_from_slots(prefix, cand_slots)
                fits, fail_reason, new_toks = self._fits_budget(cand_prompt)
                if not fits:
                    excluded_by_tier[tname].append(
                        {"term": term, "reason": fail_reason or "token_budget_exceeded"}
                    )
                    continue
                slots[tname].append(term)
                running_tokens = new_toks

        # Safety trim in reverse priority order if cross-tier assembly shifted BPE tokens > max_tokens
        final_prompt = self._assemble_prompt_from_slots(prefix, slots)
        while True:
            fits, fail_reason, total_tokens = self._fits_budget(final_prompt)
            if fits:
                break
            trimmed = False
            for low_t in ("remaining_restaurant", "general_speech", "predicted_next", "previous_page", "current_page"):
                if slots[low_t]:
                    popped = slots[low_t].pop()
                    excluded_by_tier[low_t].append(
                        {"term": popped, "reason": fail_reason or "token_budget_exceeded"}
                    )
                    trimmed = True
                    break
            if not trimmed:
                break
            final_prompt = self._assemble_prompt_from_slots(prefix, slots)

        token_ids = self.tokenize_prompt(final_prompt)
        total_tokens = len(token_ids) if token_ids else self.count_prompt_tokens(final_prompt)

        # Compute exact per-tier marginal token contribution on the final assembled slots
        tier_token_counts: Dict[str, int] = {tname: 0 for tname in TIER_ORDER}
        measure_slots: Dict[str, List[str]] = {tname: [] for tname in TIER_ORDER}
        prev_measure_toks = self.count_prompt_tokens(self._assemble_prompt_from_slots(prefix, measure_slots))
        for tname in TIER_ORDER:
            if not slots[tname]:
                continue
            measure_slots[tname] = list(slots[tname])
            curr_measure_toks = self.count_prompt_tokens(self._assemble_prompt_from_slots(prefix, measure_slots))
            tier_token_counts[tname] = max(0, curr_measure_toks - prev_measure_toks)
            prev_measure_toks = curr_measure_toks

        exclusion_reasons_summary: Dict[str, int] = {}
        for tname in TIER_ORDER:
            for item in excluded_by_tier[tname]:
                r = item["reason"]
                exclusion_reasons_summary[r] = exclusion_reasons_summary.get(r, 0) + 1

        return {
            "prompt": final_prompt,
            "token_ids": token_ids,
            "char_count": len(final_prompt),
            "token_count": total_tokens,
            "prefix_tokens": base_tokens,
            "tier_tokens": tier_token_counts,
            "tiers": {tname: list(slots[tname]) for tname in TIER_ORDER},
            "excluded_by_tier": {tname: list(excluded_by_tier[tname]) for tname in TIER_ORDER},
            "excluded_terms": [entry for tname in TIER_ORDER for entry in excluded_by_tier[tname]],
            "exclusion_reasons": exclusion_reasons_summary,
        }

    def _get_cached_page_terms(
        self,
        page_key: Optional[str],
        *,
        data_scope: str = "production",
        cart_items: Optional[List[Dict[str, Any]]] = None,
        clarification_options: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[str], bool]:
        if not page_key:
            return [], False
        parsed = parse_page_key(page_key)
        scr = parsed["screen"]
        scope_rev = self._learning_engine.get_scope_revision(data_scope)

        cart_sig: Tuple[Tuple[str, str], ...] = ()
        if scr == "cart":
            cart_sig = tuple(
                (str(c.get("id", "")), _clean_term(c.get("name", "")))
                for c in (cart_items or [])
                if isinstance(c, dict)
            )
        clar_sig: Tuple[Tuple[str, str], ...] = ()
        if scr == "clarification":
            clar_sig = tuple(
                (_clean_term(o.get("name", "")), str(o.get("section_id", "")))
                for o in (clarification_options or [])
                if isinstance(o, dict)
            )

        cache_key = (page_key, data_scope, scope_rev, cart_sig, clar_sig, self._catalogue_version)
        with self._cache_lock:
            hit, cached = self._page_vocab_cache.get(cache_key)
            if hit:
                return list(cached), True

        terms = self._terms_for_page(
            page_key,
            data_scope=data_scope,
            cart_items=cart_items,
            clarification_options=clarification_options,
        )
        with self._cache_lock:
            self._page_vocab_cache.set(cache_key, tuple(terms))
        return terms, False

    def _get_cached_predictions(
        self,
        curr_key: str,
        *,
        data_scope: str,
        ref_now: float,
    ) -> Tuple[Dict[str, Any], bool, float]:
        time_bucket, _, _ = compute_time_context(ref_now)
        scope_rev = self._learning_engine.get_scope_revision(data_scope)
        pred_cache_key = (curr_key, data_scope, time_bucket, self._catalogue_version, scope_rev)

        with self._cache_lock:
            hit, cached_entry = self._prediction_cache.get(pred_cache_key)
            if hit:
                cached_at, cached_res = cached_entry
                if self._prediction_ttl_seconds <= 0.0 or (ref_now - cached_at) <= self._prediction_ttl_seconds:
                    return dict(cached_res), True, 0.0

        t0 = time.perf_counter()
        pred_result = self._learning_engine.predict_next_pages(
            curr_key,
            data_scope=data_scope,
            now=ref_now,
            limit=3,
        )
        query_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        with self._cache_lock:
            self._prediction_cache.set(pred_cache_key, (ref_now, dict(pred_result)))
        return pred_result, False, query_ms

    def _terms_for_page(
        self,
        page_key: Optional[str],
        *,
        data_scope: str = "production",
        cart_items: Optional[List[Dict[str, Any]]] = None,
        clarification_options: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        if not page_key:
            return []
        parsed = parse_page_key(page_key)
        scr = parsed["screen"]
        sec_id = parsed["section_id"]
        cat_id = parsed["category_id"]
        item_id = parsed["item_id"]

        terms: List[str] = []

        if scr == "menu_items" and sec_id and sec_id in VALID_SECTION_IDS:
            sec_meta = _SECTION_META.get(sec_id) or {}
            terms.extend(_derive_section_acoustic_terms(sec_id, sec_meta.get("canonical_name")))

            raw_items = list(SECTION_ITEMS_DB.get(sec_id, []))
            popular_ids = self._learning_engine.get_popular_items_for_section(
                sec_id, data_scope=data_scope
            )
            if popular_ids:
                rank = {iid: idx for idx, iid in enumerate(popular_ids)}
                raw_items.sort(key=lambda it: (rank.get(it.get("id"), 9999),))

            for it in raw_items:
                if it.get("available") is False or it.get("requires_review") is True:
                    continue
                for v in _derive_acoustic_variants(it.get("name", ""), section_id=sec_id):
                    terms.append(v)
            return terms

        if scr == "subcategories" and cat_id and cat_id in _CATEGORY_META:
            cat_meta = _CATEGORY_META[cat_id]
            if cat_meta.get("title_english"):
                terms.append(cat_meta["title_english"])
            if cat_id == "meals_and_rice":
                terms.extend(["Meals", "North Indian Meals", "South Indian Meals"])
            child_secs = cat_meta.get("sections") or []
            for sid in child_secs:
                s_meta = _SECTION_META.get(sid) or {}
                terms.extend(_derive_section_acoustic_terms(sid, s_meta.get("canonical_name")))
            # Interleave top available dishes across child sections (using popularity ordering when available)
            sec_sorted_lists: Dict[str, List[Dict[str, Any]]] = {}
            for sid in child_secs:
                sec_list = [
                    it for it in SECTION_ITEMS_DB.get(sid, [])
                    if it.get("available") is not False and it.get("requires_review") is not True
                ]
                pop_ids = self._learning_engine.get_popular_items_for_section(sid, data_scope=data_scope)
                if pop_ids:
                    rank = {iid: i for i, iid in enumerate(pop_ids)}
                    sec_list.sort(key=lambda it: (rank.get(it.get("id"), 9999),))
                sec_sorted_lists[sid] = sec_list
            for idx in range(4):
                for sid in child_secs:
                    sec_list = sec_sorted_lists.get(sid, [])
                    if idx < len(sec_list):
                        for v in _derive_acoustic_variants(sec_list[idx].get("name", ""), section_id=sid):
                            terms.append(v)
            return terms

        if scr == "product" and item_id and item_id in ALL_ITEMS_BY_ID:
            it = ALL_ITEMS_BY_ID[item_id]
            sid = it.get("section_id")
            for v in _derive_acoustic_variants(it.get("name", ""), section_id=sid):
                terms.append(v)
            if sid and sid in _SECTION_META:
                terms.extend(_derive_section_acoustic_terms(sid, _SECTION_META[sid].get("canonical_name")))
                for sib in SECTION_ITEMS_DB.get(sid, [])[:5]:
                    if sib.get("id") != item_id and sib.get("available") is not False:
                        terms.append(sib.get("name", ""))
            return terms

        if scr == "cart":
            for c in (cart_items or []):
                if isinstance(c, dict) and c.get("name"):
                    for v in _derive_acoustic_variants(c["name"]):
                        terms.append(v)
            terms.extend(["checkout", "place order", "clear cart", "remove", "quantity"])
            return terms

        if scr == "clarification":
            for opt in (clarification_options or []):
                if isinstance(opt, dict) and opt.get("name"):
                    for v in _derive_acoustic_variants(opt["name"], section_id=opt.get("section_id")):
                        terms.append(v)
            return terms

        if scr in ("home", "categories"):
            for g in MENU_STRUCTURE:
                if g.get("title_english"):
                    terms.append(g["title_english"])
            for sid, s in _SECTION_META.items():
                if s.get("canonical_name"):
                    terms.append(s["canonical_name"])
            return terms

        return terms

    def _remaining_restaurant_terms(self) -> List[str]:
        terms: List[str] = list(_SIGNATURE_TERMS)
        buckets = [list(items) for items in SECTION_ITEMS_DB.values() if items]
        idx = 0
        while idx < 6:
            added = False
            for sec_items in buckets:
                if idx < len(sec_items):
                    it = sec_items[idx]
                    if it.get("available") is not False and it.get("requires_review") is not True:
                        nm = _clean_term(it.get("name"))
                        if nm:
                            terms.append(nm)
                            added = True
            if not added:
                break
            idx += 1
        return terms

    def _build_fallback_bundle(self) -> Dict[str, Any]:
        with self._cache_lock:
            if self._fallback_cache is not None:
                res = dict(self._fallback_cache)
                res["cache_hit"] = True
                return res

        built = self._build_budgeted_prompt(
            prefix=_PREFIX,
            raw_tiers=[
                ("current_page", []),
                ("previous_page", []),
                ("predicted_next", []),
                ("remaining_restaurant", self._remaining_restaurant_terms()),
                ("general_speech", _GENERAL_CUSTOMER_SPEECH_TERMS),
            ],
        )
        with self._cache_lock:
            self._fallback_cache = dict(built)
        res = dict(built)
        res["cache_hit"] = False
        return res

    def build_fallback_prompt(self) -> str:
        """Builds (and caches) the safe restaurant-wide fallback prompt when context is missing or stale."""
        return self._build_fallback_bundle()["prompt"]

    def build_prompt_with_metadata(
        self,
        *,
        screen: Optional[str] = None,
        category_id: Optional[str] = None,
        section_id: Optional[str] = None,
        item_id: Optional[str] = None,
        previous_screen: Optional[str] = None,
        previous_category_id: Optional[str] = None,
        previous_section_id: Optional[str] = None,
        screen_updated_at: Optional[float] = None,
        cart_items: Optional[List[Dict[str, Any]]] = None,
        clarification_options: Optional[List[Dict[str, Any]]] = None,
        data_scope: str = "production",
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Builds a page-aware Whisper English prompt strictly ordered by the 5 priority tiers.
        Falls back to the safe general prompt if screen context is missing, invalid, or stale.
        """
        t_start = time.perf_counter()
        ref_now = float(now if now is not None else time.time())
        is_stale = bool(
            screen_updated_at is not None and (ref_now - float(screen_updated_at)) > self._stale_seconds
        )
        curr_key = canonical_page_key(
            screen,
            category_id=category_id,
            section_id=section_id,
            item_id=item_id,
        )

        if not curr_key or is_stale:
            fb = self._build_fallback_bundle()
            prep_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
            return {
                "prompt": fb["prompt"],
                "token_ids": list(fb["token_ids"]),
                "char_count": fb["char_count"],
                "token_count": fb["token_count"],
                "prefix_tokens": fb["prefix_tokens"],
                "tier_tokens": dict(fb["tier_tokens"]),
                "is_fallback": True,
                "fallback_reason": "stale_screen_context" if is_stale else "missing_or_invalid_screen_context",
                "current_page": curr_key,
                "previous_page": None,
                "predicted_pages": [],
                "sufficient_prediction_evidence": False,
                "predictions_used": False,
                "data_scope": data_scope,
                "cache_hit": fb["cache_hit"],
                "prediction_cache_hit": False,
                "tiers": {k: list(v) for k, v in fb["tiers"].items()},
                "excluded_by_tier": {k: list(v) for k, v in fb["excluded_by_tier"].items()},
                "excluded_terms": list(fb["excluded_terms"]),
                "exclusion_reasons": dict(fb["exclusion_reasons"]),
                "prediction_query_ms": 0.0,
                "prep_ms": prep_ms,
            }

        prev_key = canonical_page_key(
            previous_screen,
            category_id=previous_category_id,
            section_id=previous_section_id,
        )
        if prev_key == curr_key:
            prev_key = None

        pred_result, pred_cache_hit, pred_query_ms = self._get_cached_predictions(
            curr_key,
            data_scope=data_scope,
            ref_now=ref_now,
        )
        sufficient_evidence = bool(pred_result.get("sufficient_evidence"))
        predicted_pages = pred_result.get("predictions", []) if sufficient_evidence else []
        pred_sig = tuple(
            (str(p.get("page_key", "")), round(float(p.get("probability", 0.0)), 4))
            for p in predicted_pages
        )

        cart_sig: Tuple[Tuple[str, str], ...] = ()
        if curr_key == "cart":
            cart_sig = tuple(
                (str(c.get("id", "")), _clean_term(c.get("name", "")))
                for c in (cart_items or [])
                if isinstance(c, dict)
            )
        clar_sig: Tuple[Tuple[str, str], ...] = ()
        if curr_key == "clarification":
            clar_sig = tuple(
                (_clean_term(o.get("name", "")), str(o.get("section_id", "")))
                for o in (clarification_options or [])
                if isinstance(o, dict)
            )

        scope_rev = self._learning_engine.get_scope_revision(data_scope)
        prompt_cache_key = (
            curr_key,
            prev_key,
            pred_sig,
            sufficient_evidence,
            cart_sig,
            clar_sig,
            data_scope,
            scope_rev,
            self._catalogue_version,
            self._max_chars,
            self._max_tokens,
        )

        with self._cache_lock:
            p_hit, cached_prompt_bundle = self._prompt_cache.get(prompt_cache_key)
            if p_hit:
                prep_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
                return {
                    "prompt": cached_prompt_bundle["prompt"],
                    "token_ids": list(cached_prompt_bundle["token_ids"]),
                    "char_count": cached_prompt_bundle["char_count"],
                    "token_count": cached_prompt_bundle["token_count"],
                    "prefix_tokens": cached_prompt_bundle["prefix_tokens"],
                    "tier_tokens": dict(cached_prompt_bundle["tier_tokens"]),
                    "is_fallback": False,
                    "fallback_reason": None,
                    "current_page": curr_key,
                    "previous_page": prev_key,
                    "predicted_pages": list(predicted_pages),
                    "sufficient_prediction_evidence": sufficient_evidence,
                    "predictions_used": bool(cached_prompt_bundle["tiers"].get("predicted_next")),
                    "data_scope": data_scope,
                    "cache_hit": True,
                    "prediction_cache_hit": pred_cache_hit,
                    "tiers": {k: list(v) for k, v in cached_prompt_bundle["tiers"].items()},
                    "excluded_by_tier": {k: list(v) for k, v in cached_prompt_bundle["excluded_by_tier"].items()},
                    "excluded_terms": list(cached_prompt_bundle["excluded_terms"]),
                    "exclusion_reasons": dict(cached_prompt_bundle["exclusion_reasons"]),
                    "prediction_query_ms": pred_query_ms,
                    "prep_ms": prep_ms,
                }

        tier1_current, _ = self._get_cached_page_terms(
            curr_key,
            data_scope=data_scope,
            cart_items=cart_items,
            clarification_options=clarification_options,
        )
        tier2_previous, _ = self._get_cached_page_terms(
            prev_key,
            data_scope=data_scope,
        ) if prev_key else ([], False)

        tier3_predicted: List[str] = []
        for pred in predicted_pages:
            p_terms, _ = self._get_cached_page_terms(
                pred.get("page_key"),
                data_scope=data_scope,
            )
            tier3_predicted.extend(p_terms)

        tier4_remaining = self._remaining_restaurant_terms()
        tier5_general = list(_GENERAL_CUSTOMER_SPEECH_TERMS)

        built = self._build_budgeted_prompt(
            prefix=_PREFIX,
            raw_tiers=[
                ("current_page", tier1_current),
                ("previous_page", tier2_previous),
                ("predicted_next", tier3_predicted),
                ("remaining_restaurant", tier4_remaining),
                ("general_speech", tier5_general),
            ],
        )

        with self._cache_lock:
            self._prompt_cache.set(prompt_cache_key, built)

        prep_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
        return {
            "prompt": built["prompt"],
            "token_ids": list(built["token_ids"]),
            "char_count": built["char_count"],
            "token_count": built["token_count"],
            "prefix_tokens": built["prefix_tokens"],
            "tier_tokens": dict(built["tier_tokens"]),
            "is_fallback": False,
            "fallback_reason": None,
            "current_page": curr_key,
            "previous_page": prev_key,
            "predicted_pages": list(predicted_pages),
            "sufficient_prediction_evidence": sufficient_evidence,
            "predictions_used": bool(built["tiers"].get("predicted_next")),
            "data_scope": data_scope,
            "cache_hit": False,
            "prediction_cache_hit": pred_cache_hit,
            "tiers": {k: list(v) for k, v in built["tiers"].items()},
            "excluded_by_tier": {k: list(v) for k, v in built["excluded_by_tier"].items()},
            "excluded_terms": list(built["excluded_terms"]),
            "exclusion_reasons": dict(built["exclusion_reasons"]),
            "prediction_query_ms": pred_query_ms,
            "prep_ms": prep_ms,
        }


dynamic_stt_vocab_builder = DynamicSTTVocabularyBuilder()
