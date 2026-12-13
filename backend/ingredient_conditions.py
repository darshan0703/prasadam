"""
Deterministic Natural-Language Ingredient Conditions Parser & Tri-State Filter Engine.

Parses include ingredients, exclude ingredients, definite vs optional-recipe constraints,
and category/section context using canonical ingredient IDs from `ingredient_knowledge.py`.
Enforces conservative tri-state safety rules:
  - Missing ingredient data NEVER implies absence.
  - Optional/variable recipes NEVER count as definite presence.
  - Exclusion queries NEVER treat unknown/unlisted items as confirmed matches.
  - Never claims allergen-free guarantees or kitchen-verified preparation.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ingredient_knowledge import (
    CANONICAL_INGREDIENT_IDS,
    CANONICAL_INGREDIENT_LABELS,
    KNOWLEDGE_BASIS,
    UNKNOWN_INGREDIENTS_NOTE,
    _NON_INGREDIENT_MODIFIERS,
    canonicalize_ingredient_query,
    evaluate_item_ingredient_match,
    extract_canonical_ingredients_from_text,
    extract_non_ingredient_tokens,
    get_item_structured_ingredients,
)

_DAIRY_GROUP_CIDS: Tuple[str, ...] = (
    "milk",
    "butter",
    "ghee",
    "paneer",
    "curd",
    "cream",
    "cheese",
)
_DAIRY_TERM_RE = re.compile(r"\b(?:dairy[- ]free|dairy|lactose[- ]free|lactose)\b", re.IGNORECASE)
_DAIRY_FREE_QUERY_RE = re.compile(r"\b(?:dairy[- ]free|lactose[- ]free)\b", re.IGNORECASE)

# Clauses that introduce negative / exclusion conditions.
_NEGATION_BOUNDARY_RE = re.compile(
    r"(?:^|[,\s]+)(?:"
    r"but\s+not|but\s+without|and\s+no|and\s+without|"
    r"anything\s+but|other\s+than|except(?:\s+for)?|excluding|without|w/o|"
    r"don['’]?t\s+(?:contain|have|include|want)|"
    r"doesn['’]?t\s+(?:contain|have|include)|"
    r"do\s+not\s+(?:contain|have|include|want)|"
    r"does\s+not\s+(?:contain|have|include)|"
    r"free\s+(?:of|from)|not\b|no\b"
    r")\b",
    re.IGNORECASE,
)

_DEFINITE_ONLY_RE = re.compile(
    r"\b(?:definitely|strictly|certainly|must\s+(?:contain|have|include)|"
    r"guaranteed\s+(?:to\s+)?(?:contain|have))\b",
    re.IGNORECASE,
)

_OPTIONAL_ONLY_RE = re.compile(
    r"\b(?:where\s+[a-z\s]{1,25}\s+is\s+optional|is\s+optional|optional\s+ingredient|"
    r"only\s+optional|optional\s+or\s+variable|variable\s+recipe)\b",
    re.IGNORECASE,
)

_EXPLICIT_WITH_RE = re.compile(
    r"\b(?:with|contains?|containing|made\s+with|cooked\s+with|that\s+have|that\s+has)\s+"
    r"([a-z][a-z\s-]{1,32}?)(?=\s+(?:in|without|but|and|or)\b|[,.!?]|$)",
    re.IGNORECASE,
)

_SCOPE_BREAK_RE = re.compile(
    r"\b(?:in\s+[a-z\s]+|please|dishes|items|food|options)\b|[.!?;\n]",
    re.IGNORECASE,
)

_STOPWORD_TERMS: frozenset[str] = frozenset({
    "i", "want", "need", "like", "would", "could", "can", "you", "show", "me", "find", "get", "give",
    "looking", "for", "only", "please", "any", "anything", "something", "nothing", "food", "dish",
    "dishes", "item", "items", "option", "options", "menu", "there", "are", "is", "the", "a", "an",
    "with", "in", "on", "of", "to", "that", "which", "have", "has", "having", "contain", "contains",
    "containing", "made", "from", "using", "prepared", "where", "definitely", "strictly", "optional",
    "variable", "or", "and", "but", "not", "no", "without", "except", "excluding", "all",
    "do", "does", "don", "t", "doesn", "can't", "free", "at", "very", "really", "actually",
})

_NON_UNKNOWN_FOOD_WORDS: frozenset[str] = _STOPWORD_TERMS | _NON_INGREDIENT_MODIFIERS | frozenset({
    "spicy", "mild", "medium", "hot", "warm", "chilled", "cold", "sweet", "crispy", "jain", "veg",
    "pure", "south", "north", "indian", "chinese", "breakfast", "snacks", "starters", "beverages",
    "drinks", "desserts", "sweets", "breads", "biryani", "chocolate", "available", "under", "below",
})


@dataclass(frozen=True)
class IngredientFilterConditions:
    """Structured canonical ingredient filter parsed from natural language and/or tool arguments."""

    required_ingredients: Tuple[str, ...] = ()
    excluded_ingredients: Tuple[str, ...] = ()
    unknown_required_terms: Tuple[str, ...] = ()
    unknown_excluded_terms: Tuple[str, ...] = ()
    require_definite: bool = False
    allow_optional: bool = True
    optional_only: bool = False
    category_id: Optional[str] = None
    section_id: Optional[str] = None
    extra_tokens: Tuple[str, ...] = ()

    @property
    def has_ingredient_filter(self) -> bool:
        return bool(
            self.required_ingredients
            or self.excluded_ingredients
            or self.unknown_required_terms
            or self.unknown_excluded_terms
        )

    @property
    def certainty_mode(self) -> str:
        if self.optional_only:
            return "optional_only"
        if self.require_definite or not self.allow_optional:
            return "definite_only"
        return "include_optional"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "required_ingredients": list(self.required_ingredients),
            "excluded_ingredients": list(self.excluded_ingredients),
            "unknown_required_terms": list(self.unknown_required_terms),
            "unknown_excluded_terms": list(self.unknown_excluded_terms),
            "require_definite": self.require_definite,
            "allow_optional": self.allow_optional,
            "optional_only": self.optional_only,
            "certainty_mode": self.certainty_mode,
            "category_id": self.category_id,
            "section_id": self.section_id,
        }


def _dedupe_preserve(items: Iterable[str]) -> Tuple[str, ...]:
    out: List[str] = []
    seen: Set[str] = set()
    for val in items:
        s = str(val or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _extract_unmatched_terms(clause: str, matched_cids: Iterable[str], *, ignore_set: frozenset[str]) -> List[str]:
    clean = re.sub(r"[^a-z0-9\s-]", " ", clause.lower())
    raw_toks = [t.strip("-") for t in clean.split() if t.strip("-")]
    consumed: Set[str] = set()
    for cid in matched_cids:
        consumed.update(cid.split("_"))
    leftovers = extract_non_ingredient_tokens(raw_toks, matched_cids)
    out: List[str] = []
    for tok in leftovers:
        if tok in ignore_set or tok in consumed or len(tok) < 3:
            continue
        if canonicalize_ingredient_query(tok):
            continue
        out.append(tok)
    return out


def _split_include_exclude_clauses(query: str) -> Tuple[str, List[str]]:
    src = str(query or "").strip()
    if not src:
        return "", []
    matches = list(_NEGATION_BOUNDARY_RE.finditer(src))
    if not matches:
        return src, []

    pos_parts: List[str] = [src[: matches[0].start()].strip()]
    neg_clauses: List[str] = []
    for idx, m in enumerate(matches):
        seg_start = m.end()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(src)
        raw_seg = src[seg_start:seg_end].strip()
        # Keep trailing non-ingredient scope phrases (e.g. "in curries") outside the exclusion slice
        scope_m = _SCOPE_BREAK_RE.search(raw_seg)
        if scope_m:
            neg_clauses.append(raw_seg[: scope_m.start()].strip())
            tail = raw_seg[scope_m.start() :].strip()
            if tail:
                pos_parts.append(tail)
        else:
            neg_clauses.append(raw_seg)
    return " ".join(p for p in pos_parts if p), [c for c in neg_clauses if c]


def _resolve_explicit_arg_list(
    raw_terms: Optional[Iterable[str]],
    *,
    expand_dairy_group: bool = False,
) -> Tuple[List[str], List[str]]:
    known: List[str] = []
    unknown: List[str] = []
    for raw in raw_terms or []:
        term = str(raw or "").strip()
        if not term:
            continue
        cids = canonicalize_ingredient_query(term)
        if expand_dairy_group and _DAIRY_TERM_RE.search(term):
            cids.extend(c for c in _DAIRY_GROUP_CIDS if c not in cids)
        if cids:
            known.extend(cids)
        else:
            norm = re.sub(r"[^a-z0-9\s]", "", term.lower()).strip()
            if norm and norm not in _STOPWORD_TERMS:
                unknown.append(norm)
    return known, unknown


def parse_ingredient_conditions(
    query: str = "",
    *,
    include_ingredients: Optional[Iterable[str]] = None,
    exclude_ingredients: Optional[Iterable[str]] = None,
    require_definite: bool = False,
    allow_optional: bool = True,
    optional_only: bool = False,
    category_id: Optional[str] = None,
    section_id: Optional[str] = None,
    subset_tokens: Optional[Sequence[str]] = None,
) -> IngredientFilterConditions:
    """Parses natural-language query and structured args into canonical `IngredientFilterConditions`."""
    pos_clause, neg_clauses = _split_include_exclude_clauses(query)
    req_known, req_unknown = _resolve_explicit_arg_list(include_ingredients, expand_dairy_group=True)
    excl_known, excl_unknown = _resolve_explicit_arg_list(exclude_ingredients, expand_dairy_group=True)

    if _DAIRY_FREE_QUERY_RE.search(query or ""):
        excl_known.extend(_DAIRY_GROUP_CIDS)
        pos_clause = _DAIRY_FREE_QUERY_RE.sub("", pos_clause).strip()

    for neg_seg in neg_clauses:
        seg_cids = canonicalize_ingredient_query(neg_seg)
        if _DAIRY_TERM_RE.search(neg_seg):
            seg_cids.extend(c for c in _DAIRY_GROUP_CIDS if c not in seg_cids)
        excl_known.extend(seg_cids)
        cleaned_neg = _DAIRY_TERM_RE.sub(" ", neg_seg)
        excl_unknown.extend(_extract_unmatched_terms(cleaned_neg, seg_cids, ignore_set=_STOPWORD_TERMS))

    # Extract explicit "with/contains <X>" ingredients (even non-canonical unknown ones like truffle/quinoa)
    for m in _EXPLICIT_WITH_RE.finditer(pos_clause):
        span = m.group(1).strip()
        span_cids = extract_canonical_ingredients_from_text(span, allow_fallback_slug=False)
        req_known.extend(span_cids)
        req_unknown.extend(_extract_unmatched_terms(span, span_cids, ignore_set=_NON_UNKNOWN_FOOD_WORDS))

    # Extract canonical ingredients from positive text (respecting non-ingredient modifiers when combined)
    pos_tokens = re.findall(r"[a-z0-9]+", pos_clause.lower())
    pos_non_stop = [t for t in pos_tokens if t not in _STOPWORD_TERMS]
    for cid in extract_canonical_ingredients_from_text(pos_clause, allow_fallback_slug=False):
        if len(pos_non_stop) >= 2 and cid in _NON_INGREDIENT_MODIFIERS and not _EXPLICIT_WITH_RE.search(pos_clause):
            continue
        req_known.append(cid)

    eff_req_def = bool(require_definite or _DEFINITE_ONLY_RE.search(query or ""))
    eff_opt_only = bool(optional_only or _OPTIONAL_ONLY_RE.search(query or ""))
    eff_allow_opt = False if eff_req_def else bool(allow_optional)
    if eff_opt_only:
        eff_allow_opt = True
        eff_req_def = False

    req_tuple = _dedupe_preserve(req_known)
    excl_tuple = _dedupe_preserve(excl_known)
    extra_list = extract_non_ingredient_tokens(subset_tokens or pos_non_stop, req_tuple + excl_tuple)
    # Remove stopwords & certainty cue tokens from extra structural remainder
    extra_clean = [t for t in extra_list if t not in _STOPWORD_TERMS]

    return IngredientFilterConditions(
        required_ingredients=req_tuple,
        excluded_ingredients=excl_tuple,
        unknown_required_terms=_dedupe_preserve(req_unknown),
        unknown_excluded_terms=_dedupe_preserve(excl_unknown),
        require_definite=eff_req_def,
        allow_optional=eff_allow_opt,
        optional_only=eff_opt_only,
        category_id=category_id,
        section_id=section_id,
        extra_tokens=tuple(extra_clean),
    )


def _format_ingredient_badge_payload(
    *,
    badge_type: str,
    matched_ingredients: Sequence[str] = (),
    verified_absent: Sequence[str] = (),
    sources: Sequence[str] = (),
    raw_mentions: Sequence[str] = (),
    tier: int = 0,
) -> Dict[str, Any]:
    confidence_map = {
        "contains": "definite",
        "optional_or_variable": "optional_or_variable",
        "explicitly_absent": "explicitly_absent",
        "unknown": "unknown",
    }
    status_map = {
        "contains": "core",
        "optional_or_variable": "optional_or_variable",
        "explicitly_absent": "explicitly_absent",
        "unknown": "unknown",
    }
    return {
        "badge_type": badge_type,
        "confidence": confidence_map[badge_type],
        "status": status_map[badge_type],
        "tier": tier,
        "matched_ingredients": list(matched_ingredients),
        "verified_absent_ingredients": list(verified_absent),
        "sources": list(sources),
        "raw_mentions": list(raw_mentions[:4]),
        "is_optional_or_variable_recipe": badge_type == "optional_or_variable",
        "knowledge_basis": KNOWLEDGE_BASIS,
        "kitchen_verified": False,
        "absence_guarantee": False,
    }


def _evaluate_item_exclusions(
    item: Dict[str, Any],
    conditions: IngredientFilterConditions,
) -> Tuple[str, List[str]]:
    """
    Conservatively classifies an item against `conditions.excluded_ingredients` / unknown terms:
      - "confirmed_absent": ALL excluded ingredients carry explicit absence proof
      - "confirmed_present": ANY excluded ingredient is present or hedged in recipe/name/allergens
      - "unknown": missing or unrecorded evidence (never treated as absent!)
    """
    if conditions.unknown_excluded_terms:
        # Check if an unknown term appears literally in the item name/ingredients as a positive presence
        hay = " ".join([
            str(item.get("name") or ""),
            str(item.get("description") or ""),
            " ".join((item.get("product_knowledge") or {}).get("common_ingredients") or []),
        ]).lower()
        for ut in conditions.unknown_excluded_terms:
            if re.search(r"\b" + re.escape(ut) + r"\b", hay):
                return "confirmed_present", []
        return "unknown", []

    structured = get_item_structured_ingredients(item)
    ev_map = structured.get("evidence_by_ingredient") or {}
    absent_set = set(structured.get("explicitly_absent_ingredients") or ())
    name_id_text = f"{item.get('name') or ''} {(item.get('id') or '').replace('_', ' ')}".lower()

    verified_absent: List[str] = []
    saw_unknown = False
    for excl_cid in conditions.excluded_ingredients:
        ev = ev_map.get(excl_cid)
        if excl_cid in absent_set or (ev and ev.get("status") == "explicitly_absent"):
            verified_absent.append(excl_cid)
            continue
        if ev and ev.get("status") in {"core", "optional_or_variable", "description_mention"}:
            return "confirmed_present", []
        # Check allergens/name if not covered in structured ingredient rules
        allergens = " ".join(str(x) for x in ((item.get("product_knowledge") or {}).get("common_allergens_in_standard_recipe") or [])).lower()
        lbl = CANONICAL_INGREDIENT_LABELS.get(excl_cid, excl_cid.replace("_", " "))
        if re.search(rf"\b{re.escape(lbl)}\b", name_id_text) or re.search(rf"\b{re.escape(lbl)}\b", allergens):
            return "confirmed_present", []
        saw_unknown = True

    if saw_unknown:
        return "unknown", []
    return "confirmed_absent", verified_absent


def _stem_token(tok: str) -> str:
    w = str(tok or "").lower().strip()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s"):
        return w[:-1]
    return w


def _item_matches_extra_tokens(
    item: Dict[str, Any],
    extra_tokens: Sequence[str],
    section_meta: Dict[str, Dict[str, str]],
) -> bool:
    if not extra_tokens:
        return True
    sm = section_meta.get(item.get("section_id") or "") or {}
    pk = item.get("product_knowledge") or {}
    ctx = " ".join([
        str(item.get("name") or ""),
        str(item.get("category") or ""),
        str(sm.get("canonical_name") or ""),
        str(item.get("description") or ""),
        " ".join(pk.get("taste_profile") or []),
    ]).lower()
    ctx_stems = {_stem_token(ct) for ct in re.findall(r"[a-z0-9]+", ctx)}
    return all(_stem_token(et) in ctx_stems for et in extra_tokens)


def evaluate_pool_with_ingredient_conditions(
    pool: Iterable[Dict[str, Any]],
    conditions: IngredientFilterConditions,
    *,
    section_meta: Optional[Dict[str, Dict[str, str]]] = None,
    menu_order_map: Optional[Dict[str, int]] = None,
    include_unavailable: bool = False,
    sort_by: str = "relevance",
    apply_extra_tokens: bool = True,
) -> Dict[str, Any]:
    """
    Deterministically evaluates a catalogue item pool against `IngredientFilterConditions`.
    Separates confirmed matches, unknown candidates, and confirmed-excluded items.
    """
    sec_meta = section_meta or {}
    order_map = menu_order_map or {}
    avail_pool = [
        it for it in pool
        if include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
    ]

    if conditions.unknown_required_terms:
        return {
            "confirmed_matches": [],
            "unknown_candidates": [],
            "confirmed_excluded": [],
            "match_meta_by_id": {},
            "absence_proven": False,
            "definite_count": 0,
            "optional_or_variable_count": 0,
            "explicitly_absent_count": 0,
        }

    # Check contradiction: required ingredient also excluded
    if set(conditions.required_ingredients) & set(conditions.excluded_ingredients):
        return {
            "confirmed_matches": [],
            "unknown_candidates": [],
            "confirmed_excluded": list(avail_pool),
            "match_meta_by_id": {},
            "absence_proven": True,
            "definite_count": 0,
            "optional_or_variable_count": 0,
            "explicitly_absent_count": 0,
        }

    confirmed_ranked: List[Tuple[int, int, str, Dict[str, Any], Dict[str, Any]]] = []
    unknown_candidates: List[Dict[str, Any]] = []
    confirmed_excluded: List[Dict[str, Any]] = []
    match_meta_by_id: Dict[str, Dict[str, Any]] = {}

    has_excl = bool(conditions.excluded_ingredients or conditions.unknown_excluded_terms)
    has_req = bool(conditions.required_ingredients)

    for it in avail_pool:
        req_match: Optional[Dict[str, Any]] = None
        if has_req:
            req_match = evaluate_item_ingredient_match(it, conditions.required_ingredients)
            if not req_match:
                continue
            if conditions.optional_only and req_match["confidence"] != "optional_or_variable":
                continue
            if (conditions.require_definite or not conditions.allow_optional) and req_match["confidence"] == "optional_or_variable":
                continue
        if apply_extra_tokens and conditions.extra_tokens and not _item_matches_extra_tokens(it, conditions.extra_tokens, sec_meta):
            continue

        if has_excl:
            excl_state, verified_abs = _evaluate_item_exclusions(it, conditions)
            if excl_state == "confirmed_present":
                confirmed_excluded.append(it)
                continue
            if excl_state == "unknown":
                unknown_candidates.append(it)
                match_meta_by_id[it["id"]] = _format_ingredient_badge_payload(
                    badge_type="unknown",
                    matched_ingredients=conditions.required_ingredients,
                    tier=3,
                )
                continue
            # excl_state == "confirmed_absent"
            badge_t = (
                "optional_or_variable"
                if (req_match and req_match["confidence"] == "optional_or_variable")
                else ("contains" if req_match else "explicitly_absent")
            )
            tier = req_match["tier"] if req_match else 0
            badge = _format_ingredient_badge_payload(
                badge_type=badge_t,
                matched_ingredients=(req_match or {}).get("matched_ingredients", ()),
                verified_absent=verified_abs,
                sources=(req_match or {}).get("sources", [f"absent:{x}" for x in verified_abs]),
                raw_mentions=(req_match or {}).get("raw_mentions", ()),
                tier=tier,
            )
        else:
            assert req_match is not None
            badge_t = "optional_or_variable" if req_match["confidence"] == "optional_or_variable" else "contains"
            badge = _format_ingredient_badge_payload(
                badge_type=badge_t,
                matched_ingredients=req_match["matched_ingredients"],
                sources=req_match["sources"],
                raw_mentions=req_match["raw_mentions"],
                tier=req_match["tier"],
            )

        match_meta_by_id[it["id"]] = badge
        confirmed_ranked.append((badge["tier"], order_map.get(it["id"], 9999), str(it.get("name") or ""), it, badge))

    if sort_by == "price_asc":
        confirmed_ranked.sort(key=lambda r: (float(r[3]["price"]), r[0], r[1], r[2]))
    elif sort_by == "price_desc":
        confirmed_ranked.sort(key=lambda r: (-float(r[3]["price"]), r[0], r[1], r[2]))
    else:
        confirmed_ranked.sort(key=lambda r: (r[0], r[1], r[2]))

    confirmed_items = [r[3] for r in confirmed_ranked]
    total_eval = len(confirmed_items) + len(unknown_candidates) + len(confirmed_excluded)
    absence_proven = bool(has_excl and total_eval > 0 and not confirmed_items and not unknown_candidates)

    return {
        "confirmed_matches": confirmed_items,
        "unknown_candidates": unknown_candidates,
        "confirmed_excluded": confirmed_excluded,
        "match_meta_by_id": match_meta_by_id,
        "absence_proven": absence_proven,
        "total_evaluated": total_eval,
        "definite_count": sum(1 for r in confirmed_ranked if r[4]["badge_type"] == "contains"),
        "optional_or_variable_count": sum(1 for r in confirmed_ranked if r[4]["badge_type"] == "optional_or_variable"),
        "explicitly_absent_count": sum(1 for r in confirmed_ranked if r[4]["badge_type"] == "explicitly_absent"),
    }


def check_item_ingredient(item: Dict[str, Any], ingredient_query: str) -> Dict[str, Any]:
    """
    Answers a single-item ingredient question ('Does this dish contain paneer / cheese / milk?')
    from structured evidence using canonical ingredient IDs and tri-state uncertainty rules.
    """
    cids = canonicalize_ingredient_query(ingredient_query)
    if not cids and _DAIRY_TERM_RE.search(str(ingredient_query or "")):
        cids = list(_DAIRY_GROUP_CIDS)
    structured = get_item_structured_ingredients(item)
    ev_map = structured.get("evidence_by_ingredient") or {}
    if not cids:
        return {
            "queried_term": ingredient_query,
            "canonical_id": None,
            **_format_ingredient_badge_payload(badge_type="unknown", tier=3),
            "explanation": (
                f"Catalogue reference records do not confirm whether {item.get('name')} contains "
                f"'{ingredient_query}'—please check with counter staff."
            ),
        }

    cid = cids[0]
    ev = ev_map.get(cid)
    label = CANONICAL_INGREDIENT_LABELS.get(cid, cid.replace("_", " "))
    dish_name = item.get("name") or "This dish"

    if len(cids) > 1:
        present = [c for c in cids if (ev_map.get(c) or {}).get("status") in {"core", "description_mention"}]
        opt_hits = [c for c in cids if (ev_map.get(c) or {}).get("status") == "optional_or_variable"]
        absent_set = set(structured.get("explicitly_absent_ingredients") or ())
        if present:
            srcs = [s for c in present for s in ((ev_map.get(c) or {}).get("sources") or [])]
            raws = [m for c in present for m in ((ev_map.get(c) or {}).get("raw_mentions") or [])]
            badge = _format_ingredient_badge_payload(
                badge_type="contains",
                matched_ingredients=present,
                sources=list(dict.fromkeys(srcs)),
                raw_mentions=list(dict.fromkeys(raws)),
                tier=0 if any((ev_map.get(c) or {}).get("in_name") for c in present) else 1,
            )
            msg = f"{dish_name} contains {', '.join(present)} in its standard recipe reference (not kitchen-verified for allergies)."
        elif opt_hits:
            srcs = [s for c in opt_hits for s in ((ev_map.get(c) or {}).get("sources") or [])]
            raws = [m for c in opt_hits for m in ((ev_map.get(c) or {}).get("raw_mentions") or [])]
            badge = _format_ingredient_badge_payload(
                badge_type="optional_or_variable",
                matched_ingredients=opt_hits,
                sources=list(dict.fromkeys(srcs)),
                raw_mentions=list(dict.fromkeys(raws)),
                tier=2,
            )
            msg = f"In {dish_name}, {', '.join(opt_hits)} may vary by preparation—please confirm with counter staff."
        elif all(c in absent_set or (ev_map.get(c) or {}).get("status") == "explicitly_absent" for c in cids):
            badge = _format_ingredient_badge_payload(badge_type="explicitly_absent", verified_absent=cids, tier=0)
            msg = f"Menu records explicitly list {dish_name} without {', '.join(cids)}; please confirm with counter staff for strict allergies."
        else:
            badge = _format_ingredient_badge_payload(badge_type="unknown", tier=3)
            msg = (
                f"Dairy-free status is not fully verified in public culinary records for {dish_name}; "
                "please confirm with counter staff."
            )
        return {
            "queried_term": ingredient_query,
            "canonical_id": "dairy" if _DAIRY_TERM_RE.search(str(ingredient_query or "")) else cid,
            **badge,
            "unknown_ingredients_note": UNKNOWN_INGREDIENTS_NOTE,
            "explanation": msg,
        }

    if ev and ev.get("status") in {"core", "description_mention"}:
        badge = _format_ingredient_badge_payload(
            badge_type="contains",
            matched_ingredients=[cid],
            sources=ev.get("sources") or [],
            raw_mentions=ev.get("raw_mentions") or [],
            tier=0 if ev.get("in_name") else 1,
        )
        msg = f"{dish_name} contains {label} in its standard recipe reference (not kitchen-verified for allergies)."
    elif ev and ev.get("status") == "optional_or_variable":
        badge = _format_ingredient_badge_payload(
            badge_type="optional_or_variable",
            matched_ingredients=[cid],
            sources=ev.get("sources") or [],
            raw_mentions=ev.get("raw_mentions") or [],
            tier=2,
        )
        msg = f"In {dish_name}, {label} is optional or varies by preparation—please confirm with counter staff."
    elif cid in (structured.get("explicitly_absent_ingredients") or []) or (ev and ev.get("status") == "explicitly_absent"):
        abs_ev = (structured.get("absence_evidence") or {}).get(cid) or []
        badge = _format_ingredient_badge_payload(
            badge_type="explicitly_absent",
            verified_absent=[cid],
            sources=abs_ev,
            tier=0,
        )
        msg = (
            f"Menu records explicitly list {dish_name} without {label} ({', '.join(abs_ev) or 'catalogue policy'}); "
            "please confirm with counter staff for strict allergies."
        )
    else:
        badge = _format_ingredient_badge_payload(badge_type="unknown", tier=3)
        msg = (
            f"{label.capitalize()} is not listed in the public culinary reference for {dish_name}, "
            "which does not prove its absence—please confirm with counter staff."
        )

    return {
        "queried_term": ingredient_query,
        "canonical_id": cid,
        **badge,
        "unknown_ingredients_note": UNKNOWN_INGREDIENTS_NOTE,
        "explanation": msg,
    }
