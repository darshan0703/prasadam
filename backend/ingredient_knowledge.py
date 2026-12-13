"""
Deterministic Structured Ingredient Knowledge Foundation for Prasadam.

Transforms raw culinary reference fields (PUBLIC_PRODUCT_KNOWLEDGE + catalogue item
records) into canonicalized, provenance-preserving ingredient evidence separating:
  1. Core ingredients (definitely part of the standard reference dish recipe)
  2. Optional or variable ingredients (hedged alternatives like "or", "and/or", "/",
     "(optional)", "(varies)", or variable combo curries/fillings)
  3. Explicitly absent ingredients (ONLY backed by explicit catalogue evidence such as
     north_indian_jain_items / "without onion or garlic", "without milk", "without added sugar")
  4. Unknown dimensions (unmentioned ingredients, kitchen substitutions, oil/ghee finishes,
     and cross-contact are never treated as absent and carry kitchen_verified=False)

This module normalizes catalogue data only; it never bypasses LLM semantic
understanding of customer utterances or claims allergen/kitchen verification guarantees.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

KNOWLEDGE_BASIS = "public_culinary_reference"

UNKNOWN_INGREDIENTS_NOTE = (
    "Derived from public culinary reference only; unlisted ingredients, kitchen variations, "
    "cooking medium swaps, and cross-contact are unknown unless confirmed by counter staff."
)

# Parenthetical culinary aliases/clarifications that describe a SINGLE ingredient rather than optionality.
_PARENS_ALIAS_RE = re.compile(
    r"^\s*(?:cottage cheese|maida|rava|palak|matar|mutter|methi|jeera|hing|besan|gobi|"
    r"aloo|pudina|kalonji|badam|saunf|roti|poori|chole|kabuli chana|black gram|cilantro|"
    r"bell peppers|yogurt|poha|poha/avalakki|sambar/rasam|boodu kumbalakayi|"
    r"curd/yogurt|white pumpkin / boodu kumbalakayi)\s*$",
    re.I,
)

# Markers indicating optionality, preparation variance, or conditional alternatives.
_HEDGED_KEYWORD_RE = re.compile(
    r"\b(?:optional|varies|variety|varieties|depending|usually|typically|commonly|"
    r"possibly|possible|may|might|likely|classic\s+(?:style|garnish)|"
    r"variation|styles?|strict\s+style|house\s+variation|if\s+(?:used|added|served|"
    r"brushed|fried|finished|garnished|tossed|cooked|prepared|topped|gratin))\b",
    re.I,
)

_ALT_SPLIT_RE = re.compile(r"\s+(?:and/or|or)\s+|\s*/\s*", re.I)

# Ordered canonical ingredient recognition rules over normalized culinary strings.
# Specific compound forms precede base terms (e.g., "cottage cheese" -> "paneer" before "cheese";
# "rice flour" -> "rice_flour" before "rice"; "coconut milk" -> "coconut" before "milk").
_CANONICAL_RULES: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    ("paneer", "paneer", re.compile(r"\bpaneer\b|\bcottage\s+cheese\b", re.I)),
    ("cheese", "cheese", re.compile(r"(?<!cottage\s)\bcheese\b", re.I)),
    ("rice_flour", "rice flour", re.compile(r"\brice\s+flour\b", re.I)),
    ("spring_onion", "spring onion", re.compile(r"\bspring\s+onions?\b", re.I)),
    ("green_peas", "green peas", re.compile(r"\b(?:green\s+)?peas\b|\bmatar\b|\bmutter\b", re.I)),
    ("baby_corn", "baby corn", re.compile(r"\bbaby\s+corn\b", re.I)),
    ("sweet_corn", "sweet corn", re.compile(r"\bsweet\s+corn\b", re.I)),
    ("curry_leaves", "curry leaves", re.compile(r"\bcurry\s+leaves?\b", re.I)),
    ("soy_sauce", "soy sauce", re.compile(r"\bsoy\s+sauce\b", re.I)),
    ("coconut", "coconut", re.compile(r"\bcoconut(?:\s+milk)?\b", re.I)),
    ("milk", "milk", re.compile(r"(?<!coconut\s)\b(?:whole\s+)?milk(?:\s+solids)?\b|\bkhoya\b", re.I)),
    ("ghee", "ghee", re.compile(r"\bghee\b", re.I)),
    ("butter", "butter", re.compile(r"\bbutter\b", re.I)),
    ("cream", "cream", re.compile(r"\b(?:fresh\s+)?cream\b", re.I)),
    ("curd", "curd", re.compile(r"\b(?:curd|yogurt|buttermilk|raita)\b", re.I)),
    ("onion", "onion", re.compile(r"(?<!spring\s)\bonions?\b", re.I)),
    ("garlic", "garlic", re.compile(r"\bgarlic\b", re.I)),
    ("ginger", "ginger", re.compile(r"\bginger\b", re.I)),
    ("potato", "potato", re.compile(r"\b(?:potato(?:es)?|aloo)\b", re.I)),
    ("tomato", "tomato", re.compile(r"\btomato(?:es)?\b", re.I)),
    ("capsicum", "capsicum", re.compile(r"\b(?:capsicum|bell\s+peppers?)\b", re.I)),
    ("spinach", "spinach", re.compile(r"\b(?:spinach|palak)\b", re.I)),
    ("mushroom", "mushroom", re.compile(r"\b(?:mushrooms?|gucchi)\b", re.I)),
    ("cauliflower", "cauliflower", re.compile(r"\b(?:cauliflower|gobi)\b", re.I)),
    ("cabbage", "cabbage", re.compile(r"\bcabbage\b", re.I)),
    ("carrot", "carrot", re.compile(r"\bcarrots?\b", re.I)),
    ("beans", "beans", re.compile(r"\b(?:french\s+)?beans\b", re.I)),
    (
        "mixed_vegetables",
        "mixed vegetables",
        re.compile(r"\b(?:mixed|seasonal|non-root)\s+(?:veg|vegetables?)\b|\bvegetables?\b", re.I),
    ),
    ("rice", "rice", re.compile(r"\b(?:poha|avalakki)\b|\brice(?!\s+flour)\b", re.I)),
    (
        "maida",
        "maida",
        re.compile(r"\b(?:maida|refined\s+(?:wheat\s+)?flour|naan|kulcha|batura|bhatura|croutons|breadcrumbs)\b", re.I),
    ),
    (
        "wheat",
        "wheat",
        re.compile(
            r"\b(?:whole\s+wheat|wheat\s+flour|wheat\s+noodles|wheat\s+hakka\s+noodles|roti|poori|parata)\b|\b(?<!refined\s)wheat\b",
            re.I,
        ),
    ),
    ("rava", "rava", re.compile(r"\b(?:semolina|rava)\b", re.I)),
    ("ragi", "ragi", re.compile(r"\b(?:ragi|finger\s+millet)\b", re.I)),
    ("cornflour", "cornflour", re.compile(r"\bcornflour\b", re.I)),
    ("besan", "besan", re.compile(r"\b(?:gram\s+flour|besan|boondi|sev)\b", re.I)),
    ("urad_dal", "urad dal", re.compile(r"\b(?:urad\s+dal|black\s+gram|urad\s+lentils?|urad)\b", re.I)),
    ("toor_dal", "toor dal", re.compile(r"\b(?:toor(?:\s+dal)?|sambar|rasam)\b", re.I)),
    ("moong_dal", "moong dal", re.compile(r"\bmoong(?:\s+dal)?\b", re.I)),
    ("chana_dal", "chana dal", re.compile(r"\bchana\s+dal\b|\bchana(?=\s+or)\b", re.I)),
    ("chickpeas", "chickpeas", re.compile(r"\b(?:chickpeas|kabuli\s+chana|chole)\b", re.I)),
    ("dal", "dal", re.compile(r"(?<!urad\s)(?<!toor\s)(?<!moong\s)(?<!chana\s)\bdal\b", re.I)),
    ("cashew", "cashew", re.compile(r"\bcashews?(?:\s+nuts?|\s+paste)?\b|\bkaaju\b|\bkaju\b", re.I)),
    ("almond", "almond", re.compile(r"\b(?:almonds?|badam)\b", re.I)),
    ("peanut", "peanut", re.compile(r"\bpeanuts?\b", re.I)),
    ("sesame", "sesame", re.compile(r"\bsesame(?:\s+seeds?)?\b", re.I)),
    ("raisin", "raisin", re.compile(r"\braisins?\b", re.I)),
    ("fenugreek", "fenugreek", re.compile(r"\b(?:fenugreek(?:\s+leaves|\s+seeds)?|methi|kasuri\s+methi)\b", re.I)),
    ("coriander", "coriander", re.compile(r"\b(?:coriander(?:\s+leaves|\s+seeds|\s+powder)?|cilantro)\b", re.I)),
    ("mint", "mint", re.compile(r"\b(?:mint(?:\s+leaves)?|pudina)\b", re.I)),
    ("black_pepper", "black pepper", re.compile(r"(?<!bell\s)\b(?:black|white)?\s*peppers?(?:corns)?\b", re.I)),
    ("chilli", "chilli", re.compile(r"\bchilli(?:es)?\b|\bmirchi\b", re.I)),
    ("cumin", "cumin", re.compile(r"\b(?:cumin(?:\s+seeds|\s+powder)?|jeera)\b", re.I)),
    ("mustard_seeds", "mustard seeds", re.compile(r"\bmustard\s+seeds?\b", re.I)),
    ("asafoetida", "asafoetida", re.compile(r"\b(?:asafoetida|hing)\b", re.I)),
    ("turmeric", "turmeric", re.compile(r"\bturmeric\b", re.I)),
    ("garam_masala", "garam masala", re.compile(r"\bgaram\s+masala\b", re.I)),
    ("cardamom", "cardamom", re.compile(r"\bcardamom\b", re.I)),
    ("saffron", "saffron", re.compile(r"\bsaffron\b", re.I)),
    ("cinnamon", "cinnamon", re.compile(r"\bcinnamon\b", re.I)),
    ("cloves", "cloves", re.compile(r"\bcloves?\b", re.I)),
    ("bay_leaf", "bay leaf", re.compile(r"\bbay\s+lea(?:f|ves)\b", re.I)),
    ("sugar", "sugar", re.compile(r"\bsugar\b", re.I)),
    ("jaggery", "jaggery", re.compile(r"\bjaggery\b|\bbella\b", re.I)),
    ("honey", "honey", re.compile(r"\bhoney\b", re.I)),
    ("lemon", "lemon", re.compile(r"\b(?:lemon|lime)(?:\s+juice|\s+wedge)?\b", re.I)),
    ("tamarind", "tamarind", re.compile(r"\btamarind\b", re.I)),
    ("vinegar", "vinegar", re.compile(r"\bvinegar\b", re.I)),
    ("banana", "banana", re.compile(r"\b(?:raw\s+|ripe\s+)?bananas?\b", re.I)),
    ("pineapple", "pineapple", re.compile(r"\bpineapple\b", re.I)),
    ("coffee", "coffee", re.compile(r"\bcoffee\b|\bkaapi\b", re.I)),
    ("tea", "tea", re.compile(r"\b(?:black\s+)?tea(?:\s+leaves)?\b", re.I)),
    ("cocoa", "cocoa", re.compile(r"\bcocoa\b", re.I)),
    ("noodles", "noodles", re.compile(r"\b(?:noodles|vermicelli|shavige)\b", re.I)),
    ("papad", "papad", re.compile(r"\bpapad\b", re.I)),
    ("cucumber", "cucumber", re.compile(r"\bcucumber\b", re.I)),
    ("ash_gourd", "ash gourd", re.compile(r"\bash\s+gourd\b", re.I)),
    ("rose_water", "rose water", re.compile(r"\brose\s+water\b", re.I)),
    ("oil", "oil", re.compile(r"\b(?:cooking\s+|mustard\s+|light\s+)?oil\b", re.I)),
    ("salt", "salt", re.compile(r"\b(?:black\s+)?salt\b", re.I)),
    ("water", "water", re.compile(r"(?<!rose\s)\bwater\b", re.I)),
)

CANONICAL_INGREDIENT_LABELS: Dict[str, str] = {cid: label for cid, label, _ in _CANONICAL_RULES}
CANONICAL_INGREDIENT_IDS: frozenset[str] = frozenset(cid for cid, _, _ in _CANONICAL_RULES)

# Closed-class dish/preparation modifiers that should NOT accidentally behave as bare ingredient IDs.
_NON_INGREDIENT_MODIFIERS: frozenset[str] = frozenset({
    "fried", "masala", "roast", "set", "plain", "special", "dry", "gravy", "curry", "curries",
    "soup", "soups", "salad", "salads", "dosa", "dosas", "dose", "idly", "vada", "rice", "noodles",
    "roti", "naan", "kulcha", "parata", "biriyani", "pulav", "kofta", "kadai", "bath", "halwa",
})

_CANONICAL_TOKEN_SYNONYM_WORDS: Dict[str, Tuple[str, ...]] = {
    "paneer": ("cottage", "cheese"),
    "green_peas": ("green", "peas", "matar", "mutter"),
    "spinach": ("palak",),
    "fenugreek": ("fenugreek", "methi", "kasuri"),
    "potato": ("aloo",),
    "cauliflower": ("gobi",),
    "cumin": ("jeera",),
    "almond": ("badam",),
    "cashew": ("cashews", "kaaju", "kaju"),
}


def resolve_active_ingredient_ids(
    subset_toks: Iterable[str],
    primary_match_count: int = 0,
) -> List[str]:
    """
    Returns canonical ingredient IDs referenced by `subset_toks` when filtering as ingredients
    rather than multi-word compound dish names (e.g. keeps 'rice' scoped in 'Fried Rice').
    """
    toks = [t for t in subset_toks if t]
    if not toks:
        return []
    canonical_ids = canonicalize_ingredient_query(" ".join(toks))
    return [
        cid
        for cid in canonical_ids
        if not (len(toks) >= 2 and cid in _NON_INGREDIENT_MODIFIERS)
    ]


def extract_non_ingredient_tokens(
    subset_toks: Iterable[str],
    active_ing_ids: Iterable[str],
) -> List[str]:
    """Returns tokens from `subset_toks` not consumed by `active_ing_ids`."""
    toks = [t for t in subset_toks if t]
    matched_words: Set[str] = set()
    for cid in active_ing_ids:
        matched_words.update(cid.split("_"))
        matched_words.update(_CANONICAL_TOKEN_SYNONYM_WORDS.get(cid, ()))
    return [
        t
        for t in toks
        if t not in matched_words
        and not any(t.rstrip("s") == w.rstrip("s") for w in matched_words)
    ]

# Exact absence phrase indicators backed by explicit menu descriptions / canonical sections.
_EXPLICIT_WITHOUT_PATTERNS: Tuple[Tuple[re.Pattern[str], Tuple[str, ...], str], ...] = (
    (
        re.compile(r"\bwithout\s+onion\s+(?:or|and)\s+garlic\b", re.I),
        ("onion", "garlic"),
        "description:without onion or garlic",
    ),
    (
        re.compile(r"\b(?:prepared\s+)?without\s+(?:added\s+)?sugar\b", re.I),
        ("sugar",),
        "description:without added sugar",
    ),
    (
        re.compile(r"\b(?:served\s+)?without\s+milk\b", re.I),
        ("milk",),
        "description:without milk",
    ),
)

_SENTENCE_SPLIT_RE = re.compile(r"[.;!?]+|\s*,\s*")


def _slugify_fallback(text: str) -> str:
    cleaned = re.sub(r"\([^)]*\)", "", str(text or "")).strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return slug or "other"


def extract_canonical_ingredients_from_text(text: str, *, allow_fallback_slug: bool = False) -> List[str]:
    """
    Deterministically extracts canonical ingredient IDs matched inside `text`.
    Preserves encounter order without duplicates.
    """
    src = str(text or "").strip()
    if not src:
        return []
    found: List[str] = []
    seen: Set[str] = set()
    for cid, _label, pattern in _CANONICAL_RULES:
        if pattern.search(src) and cid not in seen:
            seen.add(cid)
            found.append(cid)
    if not found and allow_fallback_slug:
        slug = _slugify_fallback(src)
        if slug:
            found.append(slug)
    return found


def canonicalize_ingredient_query(query: str) -> List[str]:
    """
    Detects whether a browse query / subset token references canonical culinary ingredients.
    Uses exact word-boundary canonical rules (never fuzzy edit typos like 'butter'->'batter').
    """
    src = re.sub(r"\s+", " ", str(query or "").strip())
    if not src:
        return []
    return extract_canonical_ingredients_from_text(src, allow_fallback_slug=False)


def _strip_alias_parentheticals(raw_text: str) -> Tuple[str, bool]:
    """
    Separates parenthetical alias annotations (e.g. '(cottage cheese)', '(palak)')
    from parenthetical hedging notes (e.g. '(optional)', '(varies)', '(in Kashmiri styles)').
    Returns (cleaned_text_with_aliases_kept, has_hedged_parenthetical).
    """
    has_hedged = False
    kept_parts: List[str] = []
    pos = 0
    for m in re.finditer(r"\(([^)]*)\)", raw_text):
        kept_parts.append(raw_text[pos : m.start()])
        inner = m.group(1).strip()
        if _PARENS_ALIAS_RE.match(inner):
            kept_parts.append(f" {inner} ")
        else:
            if _HEDGED_KEYWORD_RE.search(inner) or "/" in inner or re.search(r"\bor\b", inner, re.I):
                has_hedged = True
            else:
                kept_parts.append(f" {inner} ")
        pos = m.end()
    kept_parts.append(raw_text[pos:])
    return re.sub(r"\s+", " ", "".join(kept_parts)).strip(), has_hedged


def _classify_raw_ingredient_entry(raw_entry: str) -> Tuple[bool, List[str]]:
    """
    Classifies a single `common_ingredients` entry into:
      (is_optional_or_variable, canonical_ingredient_ids)

    Distinguishes definite alias labels ('paneer (cottage cheese)' -> False, ['paneer'])
    from genuinely variable/optional entries ('paneer or spiced vegetable stuffing' -> True, ['paneer', 'mixed_vegetables']).
    """
    raw = str(raw_entry or "").strip()
    if not raw:
        return False, []

    cleaned, has_hedged_paren = _strip_alias_parentheticals(raw)
    explicit_hedge = has_hedged_paren or bool(_HEDGED_KEYWORD_RE.search(cleaned))

    # Split along 'or' / 'and/or' / '/' on the cleaned text.
    parts = [p.strip() for p in _ALT_SPLIT_RE.split(cleaned) if p.strip()]
    canonical_ids = extract_canonical_ingredients_from_text(raw, allow_fallback_slug=True)

    # Check if splitting reveals >= 2 distinct ingredient alternatives.
    alt_group_sets: List[Tuple[str, ...]] = []
    for p in parts:
        cids = tuple(extract_canonical_ingredients_from_text(p, allow_fallback_slug=True))
        if cids:
            alt_group_sets.append(cids)

    distinct_alt_meanings = len(set(alt_group_sets)) >= 2 if len(parts) >= 2 else False
    # Exception: compound single-dish spices/aromatics written as "a/b" when not naming alternate main ingredients
    # (Wait: in menu knowledge, 'potato/paneer/mixed veg', 'butter/ghee', 'curd/milk', 'milk/saffron',
    #  'paneer/mixed vegetables', 'vegetable/paneer kofta dumplings' genuinely denote alternatives or variable components.)
    is_variable = bool(explicit_hedge or distinct_alt_meanings or (len(parts) >= 2 and re.search(r"\b(?:or|and/or)\b", cleaned, re.I)))
    return is_variable, canonical_ids


def _clause_mentions_hedged(clause: str) -> bool:
    return bool(
        _HEDGED_KEYWORD_RE.search(clause)
        or re.search(r"\b(?:or|and/or)\b", clause, re.I)
        or "/" in clause
    )


def _ensure_evidence_entry(evidence: Dict[str, Dict[str, Any]], cid: str) -> Dict[str, Any]:
    if cid not in evidence:
        evidence[cid] = {
            "canonical_id": cid,
            "label": CANONICAL_INGREDIENT_LABELS.get(cid, cid.replace("_", " ")),
            "status": "unknown",
            "sources": [],
            "raw_mentions": [],
            "hedged": False,
            "in_name": False,
        }
    return evidence[cid]


def _append_evidence_source(ev: Dict[str, Any], src_name: str, mention: Optional[str] = None) -> None:
    if src_name not in ev["sources"]:
        ev["sources"].append(src_name)
    if mention and mention not in ev["raw_mentions"]:
        ev["raw_mentions"].append(mention)


def _collect_explicit_absences(
    section_id: str,
    description: str,
    evidence: Dict[str, Dict[str, Any]],
) -> Tuple[List[str], Dict[str, List[str]]]:
    absence_evidence: Dict[str, List[str]] = {}
    if section_id == "north_indian_jain_items":
        for cid in ("onion", "garlic"):
            absence_evidence.setdefault(cid, []).append("section:north_indian_jain_items")
    for pat, absent_cids, ev_label in _EXPLICIT_WITHOUT_PATTERNS:
        if pat.search(description):
            for cid in absent_cids:
                if ev_label not in absence_evidence.setdefault(cid, []):
                    absence_evidence[cid].append(ev_label)
    absent_list = list(absence_evidence.keys())
    for cid, labels in absence_evidence.items():
        ev = _ensure_evidence_entry(evidence, cid)
        ev["status"] = "explicitly_absent"
        for lbl in labels:
            _append_evidence_source(ev, lbl)
    return absent_list, absence_evidence


def _collect_raw_ingredient_lists(
    raw_ingredients: List[str],
    absence_evidence: Dict[str, List[str]],
    evidence: Dict[str, Dict[str, Any]],
) -> Tuple[List[str], List[str], Set[str], Set[str]]:
    core_set: Set[str] = set()
    core_list: List[str] = []
    optional_set: Set[str] = set()
    optional_list: List[str] = []
    for raw_ing in raw_ingredients:
        is_var, cids = _classify_raw_ingredient_entry(raw_ing)
        for cid in cids:
            if cid in absence_evidence:
                continue
            ev = _ensure_evidence_entry(evidence, cid)
            _append_evidence_source(ev, "common_ingredients", raw_ing)
            if is_var and cid not in core_set:
                if cid not in optional_set:
                    optional_set.add(cid)
                    optional_list.append(cid)
                if ev["status"] != "core":
                    ev["status"] = "optional_or_variable"
                    ev["hedged"] = True
            elif not is_var:
                if cid in optional_set:
                    optional_set.discard(cid)
                    optional_list = [x for x in optional_list if x != cid]
                if cid not in core_set:
                    core_set.add(cid)
                    core_list.append(cid)
                ev["status"] = "core"
                ev["hedged"] = False
    return core_list, optional_list, core_set, optional_set


def _scan_name_and_description(
    name: str,
    description: str,
    absence_evidence: Dict[str, List[str]],
    evidence: Dict[str, Dict[str, Any]],
    core_list: List[str],
    optional_list: List[str],
    core_set: Set[str],
    optional_set: Set[str],
) -> List[str]:
    desc_only_list: List[str] = []
    desc_only_set: Set[str] = set()
    for cid in extract_canonical_ingredients_from_text(name, allow_fallback_slug=False):
        if cid in absence_evidence or cid in _NON_INGREDIENT_MODIFIERS:
            continue
        ev = _ensure_evidence_entry(evidence, cid)
        ev["in_name"] = True
        _append_evidence_source(ev, "name", name)
        if ev["status"] == "unknown":
            core_set.add(cid)
            core_list.append(cid)
            ev["status"] = "core"
            ev["hedged"] = False

    desc_cleaned = description
    for pat, _, _ in _EXPLICIT_WITHOUT_PATTERNS:
        desc_cleaned = pat.sub("", desc_cleaned)
    for clause in _SENTENCE_SPLIT_RE.split(desc_cleaned):
        clause_str = clause.strip()
        if not clause_str:
            continue
        hedged_clause = _clause_mentions_hedged(clause_str)
        for cid in extract_canonical_ingredients_from_text(clause_str, allow_fallback_slug=False):
            if cid in absence_evidence or cid in _NON_INGREDIENT_MODIFIERS:
                continue
            ev = _ensure_evidence_entry(evidence, cid)
            _append_evidence_source(ev, "description", clause_str)
            if cid in core_set or cid in optional_set:
                continue
            if hedged_clause:
                optional_set.add(cid)
                optional_list.append(cid)
                ev["status"] = "optional_or_variable"
                ev["hedged"] = True
            elif cid not in desc_only_set:
                desc_only_set.add(cid)
                desc_only_list.append(cid)
                if ev["status"] == "unknown":
                    ev["status"] = "description_mention"
    return desc_only_list


def build_structured_ingredients(item: Dict[str, Any]) -> Dict[str, Any]:
    """Builds structured ingredient evidence for a single catalogue item without mutating raw fields."""
    pk = item.get("product_knowledge") or {}
    name = str(item.get("name") or "")
    description = str(item.get("description") or "")
    section_id = str(item.get("section_id") or "")
    raw_ingredients = [str(x) for x in (pk.get("common_ingredients") or []) if str(x).strip()]
    evidence: Dict[str, Dict[str, Any]] = {}

    absent_list, absence_evidence = _collect_explicit_absences(section_id, description, evidence)
    core_list, optional_list, core_set, optional_set = _collect_raw_ingredient_lists(
        raw_ingredients, absence_evidence, evidence
    )
    desc_only_list = _scan_name_and_description(
        name, description, absence_evidence, evidence, core_list, optional_list, core_set, optional_set
    )
    return {
        "knowledge_basis": pk.get("knowledge_basis") or KNOWLEDGE_BASIS,
        "kitchen_verified": False,
        "absence_guarantee": False,
        "allergen_safe_guarantee": False,
        "raw_ingredients": raw_ingredients,
        "core_ingredients": core_list,
        "optional_or_variable_ingredients": optional_list,
        "description_mentions": desc_only_list,
        "explicitly_absent_ingredients": absent_list,
        "absence_evidence": absence_evidence,
        "unknown_ingredients_note": UNKNOWN_INGREDIENTS_NOTE,
        "evidence_by_ingredient": evidence,
    }


def get_item_structured_ingredients(item: Dict[str, Any]) -> Dict[str, Any]:
    """Returns pre-computed `product_knowledge['structured_ingredients']` or computes lazily."""
    pk = item.get("product_knowledge") or {}
    structured = pk.get("structured_ingredients")
    if isinstance(structured, dict) and "evidence_by_ingredient" in structured:
        return structured
    return build_structured_ingredients(item)


def evaluate_item_ingredient_match(
    item: Dict[str, Any],
    canonical_ids: Iterable[str],
) -> Optional[Dict[str, Any]]:
    """
    Deterministically evaluates whether `item` satisfies ALL requested `canonical_ids`,
    distinguishing definite ('core'/'name') from 'optional_or_variable' recipes.
    """
    req_ids = [cid for cid in canonical_ids if cid]
    if not req_ids:
        return None
    structured = get_item_structured_ingredients(item)
    ev_map = structured.get("evidence_by_ingredient") or {}
    name_toks = set(re.findall(r"[a-z0-9]+", str(item.get("name") or "").lower()))

    statuses: List[str] = []
    sources: List[str] = []
    raw_mentions: List[str] = []
    in_name_all = True
    for cid in req_ids:
        ev = ev_map.get(cid)
        if not ev or ev.get("status") not in {"core", "optional_or_variable", "description_mention"}:
            return None
        statuses.append(ev["status"])
        if not (bool(ev.get("in_name")) or (cid in name_toks)):
            in_name_all = False
        sources.extend(s for s in (ev.get("sources") or []) if s not in sources)
        raw_mentions.extend(m for m in (ev.get("raw_mentions") or []) if m not in raw_mentions)

    is_opt = any(st == "optional_or_variable" for st in statuses)
    if is_opt:
        confidence, tier, agg_status = "optional_or_variable", 2, "optional_or_variable"
    elif all(st == "core" for st in statuses):
        confidence, tier, agg_status = "definite", (0 if in_name_all else 1), "core"
    else:
        confidence, tier, agg_status = "definite", 1, "description_mention"

    return {
        "matched_ingredients": req_ids,
        "confidence": confidence,
        "status": agg_status,
        "tier": tier,
        "in_name": in_name_all,
        "sources": sources,
        "raw_mentions": raw_mentions[:4],
        "is_optional_or_variable_recipe": is_opt,
        "knowledge_basis": structured.get("knowledge_basis", KNOWLEDGE_BASIS),
        "kitchen_verified": False,
    }
