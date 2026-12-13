"""
Domain-Agnostic Deterministic Catalog Ranking, Pack Resolution & Browse Filtering.
"""

import difflib
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple


def _norm_tokens(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9\u0C80-\u0CFF]+", " ", (text or "").lower()).strip()
    return [t for t in cleaned.split() if t]


def _extract_pack_info(name: str) -> Tuple[str, Optional[int]]:
    """
    Splits trailing structural pack size like 'Idly (2)' -> ('Idly', 2)
    without stripping non-numeric qualifiers such as '(Evening After 4 PM)'.
    """
    raw = (name or "").strip()
    m = re.search(r"\s*\((\d+)\)\s*$", raw)
    if m:
        base = raw[: m.start()].strip()
        return base, int(m.group(1))
    return raw, None


_VOWEL_RE = re.compile(r"[aeiouy]+")


@lru_cache(maxsize=16384)
def _word_similarity(a: str, b: str, *, allow_translit: bool = True) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a.endswith("s") and len(a) > 3 and a[:-1] == b:
        return 0.96
    if b.endswith("s") and len(b) > 3 and b[:-1] == a:
        return 0.96
    if a.endswith("ies") and len(a) > 4 and b.endswith("y") and a[:-3] == b[:-1]:
        return 0.96
    if b.endswith("ies") and len(b) > 4 and a.endswith("y") and b[:-3] == a[:-1]:
        return 0.96
    if a.endswith("es") and len(a) > 4 and a[:-2] == b:
        return 0.95
    if b.endswith("es") and len(b) > 4 and b[:-2] == a:
        return 0.95
    a_sing = a[:-1] if (a.endswith("s") and len(a) > 3) else a
    b_sing = b[:-1] if (b.endswith("s") and len(b) > 3) else b
    ratio = max(
        difflib.SequenceMatcher(None, a, b).ratio(),
        difflib.SequenceMatcher(None, a_sing, b_sing).ratio(),
    )
    if allow_translit:
        cons_a = _VOWEL_RE.sub("", a_sing)
        cons_b = _VOWEL_RE.sub("", b_sing)
        if cons_a and cons_a == cons_b and a_sing[0] == b_sing[0] and ratio >= 0.72:
            ratio = max(ratio, 0.90)
    return ratio


def _score_name_match(query: str, item: Dict[str, Any]) -> Tuple[float, str, Optional[int], Optional[int]]:
    """
    Computes strict dish-name match tier distinct from broad culinary attributes.
    Returns (score, tier, query_pack, item_pack).
    """
    q_clean = re.sub(r"\s+", " ", (query or "").strip().lower())
    if not q_clean:
        return 0.0, "none", None, None

    q_base, q_pack = _extract_pack_info(q_clean)
    name_raw = item.get("name") or ""
    item_base_raw, item_pack = _extract_pack_info(name_raw)
    if q_pack is None and item_pack is not None:
        m_bare = re.search(r"\s+(\d+)\s*$", q_base)
        if m_bare:
            q_base = q_base[: m_bare.start()].strip()
            q_pack = int(m_bare.group(1))

    name_lower = name_raw.lower()
    base_lower = item_base_raw.lower()
    item_id_clean = (item.get("id") or "").replace("_", " ").lower()
    kname = (item.get("kannadaName") or item.get("kannada_name") or "").lower()

    if q_clean == name_lower or q_clean == (item.get("id") or "").lower() or (kname and q_clean == kname):
        tier = "exact_pack" if (q_pack is not None and item_pack == q_pack) else "exact_base"
        return 1.0, tier, q_pack, item_pack

    q_toks = _norm_tokens(q_base)
    base_toks = _norm_tokens(base_lower)
    if not q_toks:
        return 0.0, "none", q_pack, item_pack

    if len(q_toks) == len(base_toks):
        pair_sims = [_word_similarity(qt, bt) for qt, bt in zip(q_toks, base_toks)]
        if all(s >= 0.85 for s in pair_sims):
            avg_sim = sum(pair_sims) / len(pair_sims)
            if q_pack is not None and item_pack == q_pack:
                return min(1.0, 0.995 + 0.005 * avg_sim), "exact_pack", q_pack, item_pack
            if q_pack is not None and item_pack != q_pack:
                return round(0.89 + 0.01 * avg_sim, 4), "phrase", q_pack, item_pack
            return round(0.97 + 0.02 * avg_sim, 4), "exact_base", q_pack, item_pack

    if len(q_toks) <= len(base_toks):
        for start in range(len(base_toks) - len(q_toks) + 1):
            window = base_toks[start : start + len(q_toks)]
            if all(_word_similarity(qt, bt) >= 0.85 for qt, bt in zip(q_toks, window)):
                if q_pack is not None and item_pack != q_pack:
                    return 0.87, "all_tokens", q_pack, item_pack
                return 0.93, "phrase", q_pack, item_pack

    id_toks = _norm_tokens(item_id_clean)
    name_all_toks = base_toks if base_toks else id_toks
    per_tok_best = [max((_word_similarity(qt, bt) for bt in name_all_toks), default=0.0) for qt in q_toks]
    if all(s >= 0.86 for s in per_tok_best):
        return round(0.86 + 0.04 * (sum(per_tok_best) / len(per_tok_best)), 4), "all_tokens", q_pack, item_pack

    if kname and q_clean in kname:
        return 0.93, "phrase", q_pack, item_pack

    return 0.0, "none", q_pack, item_pack


_QUERY_FILLER_TOKENS = frozenset({
    "only", "just", "purely", "solely", "with", "based", "items", "item",
    "options", "option", "varieties", "variety", "types", "type", "all",
    "me", "show", "give", "list", "find", "have", "what", "which", "any",
    "the", "a", "an", "in", "of", "for", "do", "you", "and", "or",
})


def _score_catalog_item(
    query: str,
    item: Dict[str, Any],
    section_names: Dict[str, Dict[str, str]],
) -> float:
    name_score, _, _, _ = _score_name_match(query, item)
    if name_score > 0.0:
        return name_score

    q_clean = re.sub(r"\s+", " ", (query or "").strip().lower())
    if not q_clean:
        return 0.0

    name = (item.get("name") or "").lower()
    item_id = (item.get("id") or "").replace("_", " ").lower()
    kname = (item.get("kannadaName") or item.get("kannada_name") or "").lower()
    sec_id = item.get("section_id") or ""
    sec_meta = section_names.get(sec_id, {})
    sec_en = (sec_meta.get("canonical_name") or "").lower()
    sec_kn = (sec_meta.get("kannada_name") or "").lower()
    cat_name = (item.get("category") or "").lower()

    q_toks = _norm_tokens(q_clean)
    if not q_toks:
        return 0.0

    item_toks = _norm_tokens(f"{name} {item_id} {kname}")
    ctx_toks = _norm_tokens(f"{sec_en} {sec_kn} {cat_name}")
    pk = item.get("product_knowledge") or {}
    pk_text = " ".join([
        str(item.get("description") or ""),
        " ".join(pk.get("common_ingredients") or []),
        str(pk.get("preparation_method") or ""),
        " ".join(pk.get("taste_profile") or []),
        str(pk.get("spice_level") or ""),
        str(pk.get("sweetness_level") or ""),
        str(pk.get("serving_temperature") or ""),
        str(pk.get("regional_context") or ""),
    ])
    pk_toks = _norm_tokens(pk_text)

    best_matches = []
    ctx_hits = 0
    pk_hits = 0
    for qt in q_toks:
        best_it = max((_word_similarity(qt, it_tok) for it_tok in item_toks), default=0.0)
        best_ctx = max((_word_similarity(qt, ct) for ct in ctx_toks), default=0.0)
        best_pk = max((_word_similarity(qt, pt, allow_translit=False) for pt in pk_toks), default=0.0)
        best_matches.append(best_it)
        if best_ctx >= 0.82:
            ctx_hits += 1
        if best_pk >= 0.88:
            pk_hits += 1

    avg_item = sum(best_matches) / len(q_toks)
    strong_item_hits = sum(1 for s in best_matches if s >= 0.78)
    coverage = strong_item_hits / len(q_toks)

    if strong_item_hits > 0:
        return round(
            0.40 * coverage
            + 0.28 * avg_item
            + 0.06 * (ctx_hits / len(q_toks))
            + 0.08 * (pk_hits / len(q_toks)),
            4,
        )
    if pk_hits == len(q_toks) or (len(q_toks) == 1 and pk_hits > 0):
        return round(0.45 + 0.22 * (pk_hits / len(q_toks)) + 0.05 * (ctx_hits / len(q_toks)), 4)
    if ctx_hits > 0 and ctx_hits == len(q_toks):
        return round(0.44 + 0.12 * avg_item, 4)

    seq_score = difflib.SequenceMatcher(None, q_clean, name).ratio()
    return round(seq_score * 0.72, 4) if seq_score >= 0.65 else 0.0


def _build_clarification_question(query: str, intended_quantity: int = 1) -> str:
    clean_q = re.sub(r"\s+", " ", (query or "").strip())
    if not clean_q:
        return "Which option would you like?"
    titled = " ".join(w.capitalize() if not w.isupper() else w for w in clean_q.split())
    return f"Which {titled} would you like?"


# Redundant container terms when a broad category/section has already been resolved.
# Kept strictly scoped to already-resolved container IDs so item-level filters are preserved.
_RESOLVED_CATEGORY_REDUNDANT_TERMS: Dict[str, frozenset[str]] = {
    "beverages_and_sweets": frozenset({"drink", "drinks"}),
    "hot_beverages": frozenset({"drink", "drinks"}),
}


_EXTRA_BROWSE_FILLER_TOKENS: frozenset[str] = frozenset({
    "i", "want", "need", "like", "would", "could", "please", "find", "get", "give", "looking",
    "dish", "dishes", "something", "anything", "that", "which",
    "contain", "contains", "containing", "including", "has", "have", "having", "made", "using",
})


def _extract_browse_subset_tokens(
    query: str,
    *,
    section_id: Optional[str],
    category_id: Optional[str],
    section_meta: Dict[str, Dict[str, str]],
    category_meta: Dict[str, Dict[str, Any]],
    matching_sections: List[Dict[str, Any]],
    matching_categories: List[Dict[str, Any]],
) -> List[str]:
    """
    Derives discriminating subset tokens at runtime by removing closed-class grammar fillers
    and container tokens when scoped to a section/category or when the entire query
    names a section/category (broad category browse).
    """
    q_toks = _norm_tokens(query)
    if not q_toks:
        return []

    non_filler_toks = [
        qt for qt in q_toks
        if qt not in _QUERY_FILLER_TOKENS and qt not in _EXTRA_BROWSE_FILLER_TOKENS
    ]
    if not non_filler_toks:
        return []

    if section_id and section_id in section_meta:
        sm = section_meta[section_id]
        sec_container = _norm_tokens(f"{sm.get('canonical_name') or ''} {sm.get('kannada_name') or ''}")
        redundant_terms = _RESOLVED_CATEGORY_REDUNDANT_TERMS.get(section_id, frozenset())
        return [
            qt for qt in non_filler_toks
            if qt not in redundant_terms
            and not any(_word_similarity(qt, ct) >= 0.85 for ct in sec_container)
        ]

    if category_id and category_id in category_meta:
        cm = category_meta[category_id]
        cat_en = (cm.get("title_english") or "").lower().strip()
        cat_kn = (cm.get("title_kannada") or "").lower().strip()
        q_clean = re.sub(r"\s+", " ", (query or "").strip().lower())
        if difflib.SequenceMatcher(None, q_clean, cat_en).ratio() >= 0.82 or (cat_kn and q_clean == cat_kn):
            return []
        redundant_terms = _RESOLVED_CATEGORY_REDUNDANT_TERMS.get(category_id, frozenset())
        remaining_toks = [qt for qt in non_filler_toks if qt not in redundant_terms]
        if not remaining_toks:
            return []
        for sid in cm.get("sections") or []:
            sm = section_meta.get(sid) or {}
            sec_container = _norm_tokens(f"{sm.get('canonical_name') or ''} {sm.get('kannada_name') or ''}")
            if sec_container and all(any(_word_similarity(qt, ct) >= 0.85 for ct in sec_container) for qt in remaining_toks):
                return []
        return remaining_toks

    matched_container_toks: set[str] = set()
    for ms in matching_sections or []:
        sid = ms.get("section_id")
        sm = section_meta.get(sid or "") or {}
        matched_container_toks.update(_norm_tokens(f"{sm.get('canonical_name') or ''} {sm.get('kannada_name') or ''}"))
    for mc in matching_categories or []:
        cid = mc.get("category_id")
        cm = category_meta.get(cid or "") or {}
        matched_container_toks.update(_norm_tokens(f"{cm.get('title_english') or ''} {cm.get('title_kannada') or ''}"))

    if matched_container_toks and all(
        any(_word_similarity(qt, ct) >= 0.85 for ct in matched_container_toks)
        for qt in non_filler_toks
    ):
        return []

    return non_filler_toks


def _filter_browse_subset_items(
    subset_toks: List[str],
    pool: List[Dict[str, Any]],
    section_meta: Dict[str, Dict[str, str]],
    category_meta: Dict[str, Dict[str, Any]],
    menu_order_map: Optional[Dict[str, int]] = None,
    *,
    include_unavailable: bool = False,
) -> List[Dict[str, Any]]:
    """
    Domain-agnostic subset matcher requiring every discriminating token to match
    item names, descriptions, culinary attributes, or item container context, with
    high-precision primary-name separation when multiple primary matches exist.
    """
    if not subset_toks:
        return list(pool)

    ord_map = menu_order_map or {}
    prim_matches: List[Tuple[float, int, Dict[str, Any]]] = []
    sec_matches: List[Tuple[float, int, Dict[str, Any]]] = []

    for it in pool:
        is_avail = it.get("available") is not False and it.get("requires_review") is not True
        if not include_unavailable and not is_avail:
            continue

        base_name, _ = _extract_pack_info(it.get("name") or "")
        id_clean = (it.get("id") or "").replace("_", " ").lower()
        kname = (it.get("kannadaName") or it.get("kannada_name") or "").lower()
        sec_id = it.get("section_id") or ""
        sm = section_meta.get(sec_id) or {}
        pcat = sm.get("parent_category") or ""
        cm = category_meta.get(pcat) or {}

        pk = it.get("product_knowledge") or {}
        desc_text = " ".join([
            str(it.get("description") or ""),
            " ".join(pk.get("common_ingredients") or []),
            str(pk.get("preparation_method") or ""),
            " ".join(pk.get("taste_profile") or []),
            str(pk.get("spice_level") or ""),
            str(pk.get("sweetness_level") or ""),
            str(pk.get("serving_temperature") or ""),
        ])

        prim_toks = _norm_tokens(f"{base_name} {id_clean} {kname}")
        desc_toks = _norm_tokens(desc_text)
        cont_toks = _norm_tokens(
            f"{sm.get('canonical_name') or ''} {sm.get('kannada_name') or ''} "
            f"{it.get('category') or ''} {cm.get('title_english') or ''} {cm.get('title_kannada') or ''}"
        )

        all_ok = True
        any_content_hit = False
        all_primary_or_cont = True
        score_sum = 0.0

        for qt in subset_toks:
            has_kn = any("\u0c80" <= ch <= "\u0cff" for ch in qt)
            s_prim = max((_word_similarity(qt, pt, allow_translit=True) for pt in prim_toks), default=0.0)
            s_desc = max((_word_similarity(qt, dt, allow_translit=False) for dt in desc_toks), default=0.0)
            s_cont = max((_word_similarity(qt, ct, allow_translit=True) for ct in cont_toks), default=0.0)
            if has_kn and kname and qt in kname:
                s_prim = max(s_prim, 0.96)
            if has_kn and qt in (sm.get("kannada_name") or "").lower():
                s_cont = max(s_cont, 0.96)

            prim_ok = s_prim >= 0.86
            desc_ok = s_desc >= 0.90
            cont_ok = s_cont >= 0.86

            if not (prim_ok or desc_ok or cont_ok):
                all_ok = False
                break
            if prim_ok or desc_ok:
                any_content_hit = True
            if not (prim_ok or cont_ok):
                all_primary_or_cont = False
            score_sum += max(s_prim if prim_ok else 0.0, 0.72 * s_desc if desc_ok else 0.0, 0.55 * s_cont if cont_ok else 0.0)

        if not (all_ok and any_content_hit):
            continue

        pos = ord_map.get(it["id"], 9999)
        avg_sc = score_sum / len(subset_toks)
        if all_primary_or_cont:
            prim_matches.append((avg_sc, pos, it))
        else:
            sec_matches.append((avg_sc, pos, it))

    prim_matches.sort(key=lambda r: (-round(r[0], 3), r[1], r[2]["name"]))
    sec_matches.sort(key=lambda r: (-round(r[0], 3), r[1], r[2]["name"]))

    from ingredient_knowledge import (
        evaluate_item_ingredient_match,
        extract_non_ingredient_tokens,
        resolve_active_ingredient_ids,
    )

    active_ing_ids = resolve_active_ingredient_ids(subset_toks, primary_match_count=len(prim_matches))

    # When query targets a canonical ingredient (e.g. 'paneer', 'cottage cheese', 'butter', 'spinach', 'ghee'),
    # resolve deterministically from structured ingredients + name/context and DO NOT drop non-name matches.
    if active_ing_ids:
        extra_toks = extract_non_ingredient_tokens(subset_toks, active_ing_ids)

        prim_scores = {r[2]["id"]: (r[0], r[1]) for r in prim_matches}
        ranked: List[tuple] = []
        for it in pool:
            is_avail = it.get("available") is not False and it.get("requires_review") is not True
            if not include_unavailable and not is_avail:
                continue
            ing_match = evaluate_item_ingredient_match(it, active_ing_ids)
            if not ing_match:
                continue
            if extra_toks:
                sm = section_meta.get(it.get("section_id") or "") or {}
                pk = it.get("product_knowledge") or {}
                item_ctx_toks = _norm_tokens(" ".join([
                    str(it.get("name") or ""),
                    str(it.get("category") or ""),
                    str(sm.get("canonical_name") or ""),
                    str(it.get("description") or ""),
                    " ".join(pk.get("taste_profile") or []),
                ]))
                if not all(any(_word_similarity(et, ct) >= 0.85 for ct in item_ctx_toks) for et in extra_toks):
                    continue
            pscore, porder = prim_scores.get(
                it["id"],
                (0.0, (menu_order_map or {}).get(it["id"], 9999)),
            )
            ranked.append((ing_match["tier"], -round(pscore, 3), porder, it["name"], it))

        ranked.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
        return [r[4] for r in ranked]

    # Single-token attribute queries (e.g. 'chocolate', 'crispy') include secondary knowledge matches too;
    # only multi-token compound dish queries ('Fried Rice', 'Masala Dosa') keep narrow name matches when >=2 exist.
    if len(prim_matches) >= 2 and len(subset_toks) >= 2:
        return [r[2] for r in prim_matches]
    return [r[2] for r in (prim_matches + sec_matches)]


def _compact_item_view(
    item: Dict[str, Any],
    section_names: Dict[str, Dict[str, str]],
    *,
    include_full_knowledge: bool = False,
    include_description: bool = False,
    include_section_name: bool = False,
    culinary_fields: Optional[Tuple[str, ...]] = None,
    ingredient_match: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    available = item.get("available") is not False and item.get("requires_review") is not True
    sec_id = item.get("section_id") or ""
    sec_meta = section_names.get(sec_id, {})
    view: Dict[str, Any] = {
        "id": item["id"],
        "name": item["name"],
        "price": float(item["price"]),
        "section_id": sec_id,
        "available": available,
    }
    if include_section_name:
        view["section_name"] = sec_meta.get("canonical_name") or item.get("category") or sec_id
    if item.get("kannadaName"):
        view["kannadaName"] = item["kannadaName"]
    if item.get("requires_review"):
        view["requires_review"] = True
        if item.get("review_reason"):
            view["review_reason"] = item["review_reason"]
    if include_description and item.get("description"):
        view["description"] = item["description"]

    if isinstance(ingredient_match, dict) and ingredient_match:
        confidence = ingredient_match.get("confidence", "definite")
        badge_type = ingredient_match.get("badge_type") or (
            "optional_or_variable" if confidence == "optional_or_variable" else (
                "explicitly_absent" if confidence == "explicitly_absent" else (
                    "unknown" if confidence == "unknown" else "contains"
                )
            )
        )
        view["ingredient_match"] = {
            "badge_type": badge_type,
            "matched_ingredients": list(ingredient_match.get("matched_ingredients") or []),
            "verified_absent_ingredients": list(ingredient_match.get("verified_absent_ingredients") or []),
            "confidence": confidence,
            "status": ingredient_match.get("status", "core"),
            "sources": list(ingredient_match.get("sources") or []),
            "is_optional_or_variable_recipe": bool(ingredient_match.get("is_optional_or_variable_recipe")),
            "knowledge_basis": ingredient_match.get("knowledge_basis", "public_culinary_reference"),
            "kitchen_verified": False,
            "absence_guarantee": False,
        }

    pk = item.get("product_knowledge")
    if isinstance(pk, dict) and pk:
        if include_full_knowledge:
            view["product_knowledge"] = pk
        elif culinary_fields:
            summary = {k: pk.get(k) for k in culinary_fields if pk.get(k) is not None}
            if summary:
                view["culinary_summary"] = summary
    return view


def _build_clarification_option(
    item: Dict[str, Any],
    section_names: Dict[str, Dict[str, str]],
    intended_quantity: int = 1,
    *,
    ingredient_match: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    view = _compact_item_view(
        item,
        section_names,
        include_section_name=True,
        include_description=True,
        culinary_fields=("taste_profile",),
        ingredient_match=ingredient_match,
    )
    view["image"] = item.get("image") or item.get("image_url")
    view["is_veg"] = bool(item.get("is_veg", True))
    _, pack_size = _extract_pack_info(item.get("name") or "")
    view["pack_size"] = pack_size

    qty = max(1, int(intended_quantity or 1))
    if pack_size is not None and pack_size > 1:
        pack_fit = qty // pack_size if (qty >= pack_size and qty % pack_size == 0) else None
        default_qty = pack_fit if pack_fit else 1
        opts: List[Dict[str, Any]] = []
        if pack_fit:
            opts.append({
                "order_quantity": pack_fit,
                "label": f"{pack_fit} pack ({qty} pcs total)",
            })
        if qty != default_qty:
            opts.append({
                "order_quantity": qty,
                "label": f"{qty} packs ({qty * pack_size} pcs total)",
            })
        elif pack_fit is None:
            opts.append({
                "order_quantity": 1,
                "label": f"1 pack ({pack_size} pcs per pack)",
            })
        view["default_order_quantity"] = default_qty
        view["pack_note"] = f"Sold as pack of {pack_size} pieces"
        view["quantity_options"] = opts
    else:
        view["default_order_quantity"] = qty
        view["pack_note"] = "1 piece per unit" if pack_size == 1 else None
        view["quantity_options"] = None
    return view


def _match_products_for_order(
    query: str,
    pool: List[Dict[str, Any]],
    section_names: Dict[str, Dict[str, str]],
    menu_order_map: Optional[Dict[str, int]] = None,
    *,
    intended_quantity: int = 1,
    include_unavailable: bool = True,
    include_attr_matches: bool = False,
) -> Dict[str, Any]:
    """
    Domain-agnostic matcher distinguishing exact single-variety matches from broader
    or multi-variety ambiguities without relying on cheapest-price tie-breaking.
    """
    order_map = menu_order_map or {}
    q_clean = re.sub(r"\s+", " ", (query or "").strip().lower())
    q_base, q_pack = _extract_pack_info(q_clean)
    q_toks = _norm_tokens(q_base)

    name_records: List[Dict[str, Any]] = []
    attr_records: List[Dict[str, Any]] = []

    non_filler_q = [qt for qt in q_toks if qt not in _QUERY_FILLER_TOKENS]

    for it in pool:
        is_avail = it.get("available") is not False and it.get("requires_review") is not True
        n_score, tier, _, item_pack = _score_name_match(query, it)
        pos = order_map.get(it["id"], 9999)
        if n_score >= 0.85:
            if is_avail or include_unavailable:
                base_raw, _ = _extract_pack_info(it.get("name") or "")
                name_records.append({
                    "item": it,
                    "score": n_score,
                    "tier": tier,
                    "base_key": " ".join(_norm_tokens(base_raw)),
                    "pack_size": item_pack,
                    "available": is_avail,
                    "pos": pos,
                })
        else:
            sec_meta = section_names.get(it.get("section_id") or "", {})
            sec_toks = [
                st for st in _norm_tokens(f"{sec_meta.get('canonical_name') or ''} {sec_meta.get('kannada_name') or ''}")
                if st not in _QUERY_FILLER_TOKENS
            ]
            sec_matched = bool(
                non_filler_q
                and sec_toks
                and all(any(_word_similarity(qt, st) >= 0.90 for st in sec_toks) for qt in non_filler_q)
            )
            if sec_matched:
                if is_avail or include_unavailable:
                    base_raw, _ = _extract_pack_info(it.get("name") or "")
                    name_records.append({
                        "item": it,
                        "score": 0.95,
                        "tier": "section_group",
                        "base_key": " ".join(_norm_tokens(base_raw)),
                        "pack_size": None,
                        "available": is_avail,
                        "pos": pos,
                    })
                continue
            sc = _score_catalog_item(query, it, section_names)
            if is_avail and sc >= 0.42:
                attr_records.append({"item": it, "score": sc, "tier": "attr", "available": is_avail, "pos": pos})
            elif not is_avail and include_unavailable and sc >= 0.72:
                attr_records.append({"item": it, "score": sc, "tier": "attr", "available": is_avail, "pos": pos})

    if include_attr_matches and (name_records or attr_records):
        seen_ids = set()
        merged_records: List[Dict[str, Any]] = []
        combined = sorted(
            name_records + attr_records,
            key=lambda r: (0 if r["available"] else 1, -r["score"], r["pos"], r["item"]["name"]),
        )
        for rec in combined:
            iid = rec["item"]["id"]
            if iid not in seen_ids:
                seen_ids.add(iid)
                merged_records.append(rec)
        return {
            "resolution_status": "attribute_matches",
            "exact_item_id": None,
            "effective_quantity": None,
            "candidates": [r["item"] for r in merged_records],
            "all_scores": [(r["score"], r["item"]) for r in merged_records],
            "clarification_question": None,
        }

    if name_records:
        name_records.sort(
            key=lambda r: (
                0 if r["available"] else 1,
                -r["score"],
                r["pos"],
                r["item"]["name"],
            )
        )
        avail_recs = [r for r in name_records if r["available"]]
        unavail_recs = [r for r in name_records if not r["available"]]
        exact_recs = [r for r in name_records if r["tier"] in ("exact_pack", "exact_base")]
        exact_avail = [r for r in exact_recs if r["available"]]

        avail_bases = {r["base_key"] for r in avail_recs}
        exact_avail_bases = {r["base_key"] for r in exact_avail}
        all_items_ordered = [r["item"] for r in name_records]

        resolution_status = "ambiguous"
        exact_item_id: Optional[str] = None
        effective_qty: Optional[int] = None
        candidates = all_items_ordered

        def _resolve_single_variety(recs: List[Dict[str, Any]]) -> Tuple[str, Optional[str], Optional[int], List[Dict[str, Any]]]:
            qty = max(1, int(intended_quantity or 1))
            if q_pack is not None:
                pack_hits = [r for r in recs if r["pack_size"] == q_pack]
                if len(pack_hits) == 1:
                    return "unambiguous", pack_hits[0]["item"]["id"], qty, [pack_hits[0]["item"]]
            if len(recs) == 1:
                only = recs[0]
                psz = only["pack_size"]
                if psz is None or psz == 1:
                    return "unambiguous", only["item"]["id"], qty, [only["item"]]
                return "pack_ambiguity", None, None, [only["item"]]

            single_sku = next((r for r in recs if r["pack_size"] == 1), None)
            multi_skus = [r for r in recs if (r["pack_size"] or 1) > 1]
            if single_sku and qty == 1:
                return "unambiguous", single_sku["item"]["id"], 1, [single_sku["item"]]
            if single_sku and qty > 1 and not any(qty % (m["pack_size"] or 2) == 0 for m in multi_skus):
                return "unambiguous", single_sku["item"]["id"], qty, [single_sku["item"]]
            return "pack_ambiguity", None, None, [r["item"] for r in recs]

        exact_pack_avail = [r for r in exact_avail if r["tier"] == "exact_pack"]
        if len(exact_pack_avail) == 1:
            chosen = exact_pack_avail[0]
            return {
                "resolution_status": "unambiguous",
                "exact_item_id": chosen["item"]["id"],
                "effective_quantity": max(1, int(intended_quantity or 1)),
                "candidates": [chosen["item"]],
                "all_scores": [(r["score"], r["item"]) for r in name_records],
                "clarification_question": None,
            }
        sec_avail = [r for r in avail_recs if r["tier"] == "section_group"]
        if len(sec_avail) >= 2 and not exact_avail:
            name_records = [r for r in name_records if r["tier"] == "section_group"]
            avail_recs = [r for r in name_records if r["available"]]
            unavail_recs = [r for r in name_records if not r["available"]]
            all_items_ordered = [r["item"] for r in name_records]
            candidates = all_items_ordered

        if not avail_recs and unavail_recs:
            resolution_status = "unavailable_only"
            candidates = all_items_ordered
        elif q_pack is not None and len(exact_avail) == 1 and exact_avail[0]["pack_size"] == q_pack:
            resolution_status = "unambiguous"
            exact_item_id = exact_avail[0]["item"]["id"]
            effective_qty = max(1, int(intended_quantity or 1))
            candidates = [exact_avail[0]["item"]]
        elif len(q_toks) == 1 and (len(avail_bases) > 1 or (avail_recs and unavail_recs)):
            resolution_status = "ambiguous"
            candidates = all_items_ordered
        elif len(exact_avail) > 0 and len(exact_avail_bases) == 1 and (len(q_toks) >= 2 or (len(avail_bases) == 1 and not unavail_recs)):
            resolution_status, exact_item_id, effective_qty, candidates = _resolve_single_variety(exact_avail)
        elif len(avail_recs) == 1 and len(unavail_recs) == 0:
            resolution_status, exact_item_id, effective_qty, candidates = _resolve_single_variety(avail_recs)
        else:
            resolution_status = "ambiguous"
            candidates = all_items_ordered

        return {
            "resolution_status": resolution_status,
            "exact_item_id": exact_item_id,
            "effective_quantity": effective_qty,
            "candidates": candidates,
            "all_scores": [(r["score"], r["item"]) for r in name_records],
            "clarification_question": (
                _build_clarification_question(query, intended_quantity)
                if resolution_status in ("ambiguous", "pack_ambiguity")
                else None
            ),
        }

    attr_records.sort(key=lambda r: (0 if r["available"] else 1, -r["score"], r["pos"], r["item"]["name"]))
    if attr_records:
        return {
            "resolution_status": "attribute_matches",
            "exact_item_id": None,
            "effective_quantity": None,
            "candidates": [r["item"] for r in attr_records],
            "all_scores": [(r["score"], r["item"]) for r in attr_records],
            "clarification_question": None,
        }

    return {
        "resolution_status": "not_found",
        "exact_item_id": None,
        "effective_quantity": None,
        "candidates": [],
        "all_scores": [],
        "clarification_question": None,
    }


# ------------------------------------------------------------------------------
# General Tri-State Catalogue Evidence Model (known_true / known_false / unknown)
# ------------------------------------------------------------------------------

_HEDGED_PHRASE_RE = re.compile(
    r"(?:\bor\b|\bvaries\b|\boptional\b|\bif\s+[a-z]+\b|\bmay\b|\bdepending\b|\bkitchen\b|\bcommon\s+in\b)",
    re.IGNORECASE,
)


def is_hedged_attribute_text(text: Optional[str]) -> bool:
    """Returns True when an attribute string expresses uncertainty/variability (e.g. 'ghee or oil')."""
    if not text:
        return False
    return bool(_HEDGED_PHRASE_RE.search(str(text)))


def _tokens_match_phrase(target_tokens: List[str], phrase: str, *, threshold: float = 0.88) -> bool:
    phrase_toks = _norm_tokens(phrase)
    if not target_tokens or not phrase_toks:
        return False
    return any(
        _word_similarity(tt, pt, allow_translit=False) >= threshold
        for tt in target_tokens
        for pt in phrase_toks
    )


def build_item_attribute_evidence(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Constructs a general tri-state evidence summary for a single catalogue item without
    inventing attributes or inferring kitchen absence from omitted fields.
    """
    pk = item.get("product_knowledge") or {}
    knowledge_basis = pk.get("knowledge_basis") or "public_culinary_reference"
    is_avail = item.get("available") is not False and item.get("requires_review") is not True
    ingredients = [str(x) for x in (pk.get("common_ingredients") or []) if x]
    confirmed_ref_ingredients = [ing for ing in ingredients if not is_hedged_attribute_text(ing)]
    variable_ingredients = [ing for ing in ingredients if is_hedged_attribute_text(ing)]
    _, pack_size = _extract_pack_info(item.get("name") or "")

    return {
        "knowledge_basis": knowledge_basis,
        "kitchen_verified": False,
        "authoritative_fields": {
            "price": "known_true",
            "available_for_ordering": "known_true" if is_avail else "known_false",
            "pure_veg": "known_true" if item.get("is_veg", True) else "known_false",
            "pack_size": "known_true" if pack_size is not None else "unknown",
        },
        "confirmed_reference_ingredients": confirmed_ref_ingredients,
        "variable_or_unconfirmed_ingredients": variable_ingredients,
        "unknown_dimensions": [
            "exact_kitchen_quantities_and_cooking_fat_substitutions",
            "unlisted_ingredients_or_custom_prep_modifications",
            "calories_and_nutritional_values",
            "portion_or_cup_sizes_beyond_named_pack_counts",
            "kitchen_certified_allergen_vegan_dairy_gluten_free_or_cross_contamination_status",
        ],
    }


def evaluate_exclusion_evidence(
    pool: List[Dict[str, Any]],
    excluded_tokens: List[str],
    section_meta: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Evaluates a negative ingredient/attribute exclusion constraint across `pool` using
    strict tri-state logic:
      - confirmed_matches: explicit policy/verified field confirms the excluded attribute is absent
      - unknown_candidates: attribute is hedged ('or'/'varies'/'if...') or simply unrecorded
      - confirmed_excluded: canonical dish name or unhedged recipe/attribute explicitly involves it
    Absence is proven ONLY when total_evaluated > 0, confirmed_matches == 0, and unknown_candidates == 0.
    """
    from ingredient_conditions import evaluate_pool_with_ingredient_conditions, parse_ingredient_conditions

    raw_excl = [str(t).strip() for t in (excluded_tokens or []) if str(t).strip()]
    cond = parse_ingredient_conditions("", exclude_ingredients=raw_excl)
    res = evaluate_pool_with_ingredient_conditions(
        pool,
        cond,
        section_meta=section_meta,
        include_unavailable=True,
        apply_extra_tokens=False,
    )
    confirmed_matches = res["confirmed_matches"]
    unknown_candidates = res["unknown_candidates"]
    confirmed_excluded = res["confirmed_excluded"]
    total_eval = res["total_evaluated"]
    absence_proven = bool(res["absence_proven"])
    norm_excl = list(cond.excluded_ingredients) + list(cond.unknown_excluded_terms)

    evidence_summary: Dict[str, Any] = {
        "constraint_type": "exclude_attribute",
        "excluded_terms": norm_excl or [t.lower() for t in raw_excl],
        "total_evaluated": total_eval,
        "confirmed_match_count": len(confirmed_matches),
        "unknown_count": len(unknown_candidates),
        "confirmed_excluded_count": len(confirmed_excluded),
        "absence_proven": absence_proven,
        "knowledge_basis": "public_culinary_reference",
        "unknown_candidate_names": [it["name"] for it in unknown_candidates[:8] if it.get("name")],
        "confirmed_excluded_names": [it["name"] for it in confirmed_excluded[:6] if it.get("name")],
    }
    return {
        "confirmed_matches": confirmed_matches,
        "unknown_candidates": unknown_candidates,
        "confirmed_excluded": confirmed_excluded,
        "evidence_summary": evidence_summary,
        "match_meta_by_id": res.get("match_meta_by_id") or {},
    }
