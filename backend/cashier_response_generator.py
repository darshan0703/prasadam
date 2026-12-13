"""
Prasadam Grounded Menu Fact Validator
Provides deterministic post-response verification against authoritative menu_data
catalogue prices, unavailable/review flags, and live cart totals.

Legacy Stage B phrase templates and separate response synthesis LLM calls have been
retired; conversation turns are handled end-to-end by the unified tool-calling loop.
"""

import re
import logging
from typing import Dict, Any, Optional, List, Tuple
from menu_data import ALL_ITEMS_BY_ID as ALL_ITEMS, UNAVAILABLE_MENU_ITEMS
from perf_instrumentation import perf_span

logger = logging.getLogger("prasadam.cashier")

# Known non-menu items that must never be offered positively as available on Prasadam's menu
_NON_MENU_FOODS = (
    "special mysore pak",
    "mysore pak",
    "gulab jamoon (2)",
    "holige",
    "pizza",
    "burger",
    "sandwich",
    "french fries",
    "filter coffee",
)

# Full traditional ghee dosa names that must not be shortened in positive offers
_GHEE_DOSA_CANONICAL_CHECKS = (
    ("plain dosa", "ghee plain dosa"),
    ("pudi masala dosa", "ghee pudi masala dosa"),
    ("pudi plain dosa", "ghee pudi plain dosa"),
    ("pudi set dosa", "ghee pudi set dosa"),
    ("set dosa", "ghee set dosa"),
    ("rava dosa", "ghee rava dosa"),
    ("rava masala dosa", "ghee rava masala dosa"),
    ("paper plain dosa", "ghee paper plain dosa"),
    ("paper masala dosa", "ghee paper masala dosa"),
    ("onion dosa", "ghee onion dosa"),
)

_NEGATION_MARKERS = (
    "don't serve",
    "do not serve",
    "don't have",
    "do not have",
    "unavailable",
    "out of stock",
    "isn't available",
    "not available",
    "not on",
    "isn't on",
    "no ",
    "ಇಲ್ಲ",
    "ಲಭ್ಯವಿಲ್ಲ",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|\n+")
_UNCERTAINTY_QUALIFIER_RE = re.compile(
    r"(?:cannot\s+confirm|can't\s+confirm|cannot\s+verify|unable\s+to\s+(?:confirm|verify)|"
    r"not\s+confirmed|unconfirmed|doesn't\s+confirm|does\s+not\s+confirm|not\s+specified|"
    r"not\s+recorded|not\s+certified|not\s+guaranteed|cannot\s+guarantee|can't\s+guarantee|"
    r"may\s+vary|varies|may\s+contain|may\s+use|might\s+(?:contain|use)|could\s+(?:contain|use)|"
    r"or\s+(?:oil|ghee|butter|cashews?)|check\s+with|confirm\s+with|ask\s+(?:the\s+)?(?:counter|kitchen|staff)|"
    r"counter\s+staff|kitchen\s+staff|public\s+culinary\s+reference|"
    r"ಖಚಿತಪಡಿಸಲು|ಖಚಿತವಾಗಿಲ್ಲ|ತಿಳಿದಿಲ್ಲ|ಕೌಂಟರ್|ಸಿಬ್ಬಂದಿ)",
    re.IGNORECASE,
)
_EPISTEMIC_HEDGE_CLAUSE_RE = re.compile(
    r"(?:cannot\s+confirm|can't\s+confirm|cannot\s+verify|unable\s+to\s+(?:confirm|verify)|"
    r"not\s+confirmed|unconfirmed|doesn't\s+confirm|does\s+not\s+confirm|not\s+certain|"
    r"whether\s+(?:any|all|every)|if\s+any\b|ಖಚಿತಪಡಿಸಲು|ಖಚಿತವಾಗಿಲ್ಲ|ತಿಳಿದಿಲ್ಲ)",
    re.IGNORECASE,
)
_UNIVERSAL_CLAIM_PATTERNS = (
    re.compile(r"\bnone\s+of\s+(?:our|the)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:all|every)\s+(?:of\s+)?(?:our|the)\s+[a-z\s]{1,32}?\b(?:are|have|has|contain|contains|use|uses|include|includes|come\s+with|made\s+with|cooked\s+with|cooked\s+in|prepared\s+with)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:no|don't\s+have\s+any|do\s+not\s+have\s+any|doesn't\s+have\s+any|does\s+not\s+have\s+any|"
        r"don't\s+serve\s+any|do\s+not\s+serve\s+any|don't\s+offer\s+any|do\s+not\s+offer\s+any|"
        r"there\s+(?:are|is)\s+no|nothing)\b[^.!?]{0,65}?\b(?:without|free\s+of|free\s+from)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:never\s+(?:use|add|include)|always\s+(?:contain|contains|use|uses|include|includes|made\s+with|cooked\s+with|cooked\s+in))\b",
        re.IGNORECASE,
    ),
    re.compile(r"ಯಾವುದೇ[^.!?]{0,50}?(?:ಇಲ್ಲ|ಲಭ್ಯವಿಲ್ಲ)"),
)
_UNCERTIFIED_DIET_ALLERGEN_RE = re.compile(
    r"\b(?:allergen[- ]free|gluten[- ]free|dairy[- ]free|lactose[- ]free|nut[- ]free|peanut[- ]free|"
    r"soy[- ]free|egg[- ]free|vegan|cross[- ]contamination[- ]free|organic|halal|keto)\b",
    re.IGNORECASE,
)
_NUTRITION_METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:kcal|calories?|cal\b|grams?\s+of\s+(?:protein|fat|carbs?|carbohydrates?|sugar|fiber))\b",
    re.IGNORECASE,
)
_CUSTOM_PREP_PROMISE_RE = re.compile(
    r"\b(?:we\s+can\s+(?:make|prepare|cook|customize)|kitchen\s+can\s+(?:make|prepare|omit|customize)|"
    r"available\s+in\s+(?:small|medium|large)\s+(?:size|sizes|cups?|glasses?))\b",
    re.IGNORECASE,
)
_DEFINITIVE_ABSENCE_FOR_ITEM_RE = re.compile(
    r"\b(?:doesn't\s+have|does\s+not\s+have|don't\s+contain|do\s+not\s+contain|doesn't\s+contain|"
    r"does\s+not\s+contain|has\s+no|have\s+no|is\s+made\s+without|are\s+made\s+without|"
    r"prepared\s+without|cooked\s+without|free\s+of|free\s+from)\b",
    re.IGNORECASE,
)


class CashierResponseGenerator:
    """Authoritative factual response guard shared by the unified conversation loop."""

    @staticmethod
    def _validate_evidence_claims(
        spoken: str,
        evidence_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """
        Validates that spoken claims respect retrieved tri-state evidence:
        - Never allows unsupported universal presence/absence assertions when absence is unproven
        - Never allows converting unknown/variable attributes into definitive absence guarantees
        - Never allows uncertified allergen/vegan/gluten/dairy-free or numeric nutrition guarantees
        """
        if not spoken or not evidence_context:
            return True, ""

        ev_flags = evidence_context.get("evidence_flags") or {}
        ev_recs = evidence_context.get("evidence_records") or []
        absence_proven = ev_flags.get("absence_proven")
        pure_veg_confirmed = bool(ev_flags.get("pure_veg_confirmed"))
        jain_policy_confirmed = bool(ev_flags.get("jain_policy_confirmed"))
        has_unknown_attr = bool(ev_flags.get("has_unknown_attributes")) or any(
            isinstance(r, dict) and (r.get("absence_proven") is False or r.get("knowledge_basis") == "public_culinary_reference")
            for r in ev_recs
        )
        unknown_names: List[str] = []
        for r in ev_recs:
            if isinstance(r, dict):
                unknown_names.extend(str(n) for n in (r.get("unknown_candidate_names") or []) if n)

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(spoken) if s and s.strip()]
        spoken_lower = spoken.lower()
        has_global_uncertainty = bool(_UNCERTAINTY_QUALIFIER_RE.search(spoken_lower))

        for sent in sentences:
            s_lower = sent.lower()
            is_hedged_clause = bool(_EPISTEMIC_HEDGE_CLAUSE_RE.search(s_lower))
            is_pure_veg_policy_sent = pure_veg_confirmed and any(
                m in s_lower for m in ("pure veg", "vegetarian", "non-veg", "non veg", "meat", "chicken", "egg", "fish")
            )
            is_jain_policy_sent = jain_policy_confirmed and "jain" in s_lower and ("onion" in s_lower or "garlic" in s_lower)
            is_menu_listing_only = any(
                m in s_lower for m in ("listed on our menu", "on our menu", "not on the menu", "not on our menu")
            ) and "without " not in s_lower

            # 1. Universal absence or presence claims when absence is NOT proven
            if absence_proven is not True and not is_hedged_clause and not is_pure_veg_policy_sent and not is_jain_policy_sent:
                if any(pat.search(s_lower) for pat in _UNIVERSAL_CLAIM_PATTERNS) and not is_menu_listing_only:
                    return (
                        False,
                        "Universal absence or exclusivity claim rejected: catalogue evidence has not proven kitchen-wide absence or universal presence. "
                        "Report only explicitly listed items vs items with unconfirmed/variable preparation, and advise checking with counter staff.",
                    )

            # 2. Converting known-unknown candidates into guaranteed absence
            if unknown_names and _DEFINITIVE_ABSENCE_FOR_ITEM_RE.search(s_lower) and not _UNCERTAINTY_QUALIFIER_RE.search(s_lower):
                if any(un.lower() in s_lower for un in unknown_names):
                    return (
                        False,
                        "Unsupported guarantee rejected: the named dish has unconfirmed/variable preparation in catalogue records; advise checking with counter staff instead of guaranteeing absence.",
                    )

            # 3. Uncertified dietary/allergen guarantees without explicit uncertainty or counter-check caveat
            if _UNCERTIFIED_DIET_ALLERGEN_RE.search(s_lower):
                has_disclaimer = bool(
                    _UNCERTAINTY_QUALIFIER_RE.search(s_lower)
                    or has_global_uncertainty
                    or any(w in s_lower for w in ("not ", "cannot ", "can't ", "don't ", "do not ", "unable "))
                )
                if not has_disclaimer:
                    return (
                        False,
                        "Uncertified dietary or allergen guarantee rejected: catalogue records represent public culinary reference, not a kitchen audit. State uncertainty and advise confirming with counter staff.",
                    )

            # 4. Unrecorded calorie/nutrition metrics or custom-prep/size promises
            if _NUTRITION_METRIC_RE.search(s_lower):
                return (
                    False,
                    "Unsupported nutritional claim rejected: calorie and nutritional values are not recorded in the catalogue.",
                )
            if has_unknown_attr and _CUSTOM_PREP_PROMISE_RE.search(s_lower) and not _UNCERTAINTY_QUALIFIER_RE.search(s_lower):
                return (
                    False,
                    "Unsupported customization/size promise rejected: kitchen prep substitutions and unlisted sizes are unconfirmed; advise asking counter staff.",
                )

        return True, ""

    @staticmethod
    def _has_unproven_toolless_attribute_claim(spoken: str) -> bool:
        """Detects factual ingredient/dietary/prep/nutrition/universal menu claims made without any POS tool call."""
        s = (spoken or "").strip()
        if not s:
            return False
        s_lower = s.lower()
        if any(pat.search(s_lower) for pat in _UNIVERSAL_CLAIM_PATTERNS):
            return True
        if _UNCERTIFIED_DIET_ALLERGEN_RE.search(s_lower) or _NUTRITION_METRIC_RE.search(s_lower) or _CUSTOM_PREP_PROMISE_RE.search(s_lower):
            return True
        if _DEFINITIVE_ABSENCE_FOR_ITEM_RE.search(s_lower):
            return True
        return False

    @staticmethod
    def _validate_spoken_menu_facts_detailed(
        spoken: str,
        expected_items: Optional[List[Dict[str, Any]]] = None,
        action_result: Optional[Dict[str, Any]] = None,
        cart_snapshot: Optional[Dict[str, Any]] = None,
        evidence_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """
        Validates generated cashier text against authoritative prices, availability,
        canonical dish names, cart totals, and tri-state attribute evidence.
        Returns (is_valid, reason).
        """
        if not spoken or len(spoken.strip()) < 2:
            return False, "Response was empty."

        with perf_span(
            "response_generation",
            "validate_spoken_menu_facts",
            meta={"spoken_chars": len(spoken), "catalog_items": len(ALL_ITEMS)},
        ):
            ok_basic = CashierResponseGenerator._validate_spoken_menu_facts_impl(
                spoken=spoken,
                expected_items=expected_items,
                action_result=action_result,
                cart_snapshot=cart_snapshot,
            )
            if not ok_basic:
                return False, "price_name_availability_or_cart_mismatch"
            if evidence_context is not None:
                ok_ev, ev_reason = CashierResponseGenerator._validate_evidence_claims(
                    spoken=spoken,
                    evidence_context=evidence_context,
                )
                if not ok_ev:
                    return False, ev_reason
            return True, ""

    @staticmethod
    def _validate_spoken_menu_facts(
        spoken: str,
        expected_items: Optional[List[Dict[str, Any]]] = None,
        action_result: Optional[Dict[str, Any]] = None,
        cart_snapshot: Optional[Dict[str, Any]] = None,
        evidence_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Validates that generated cashier text quotes accurate catalogue prices,
        accurate cart totals, canonical dish names, and never positively offers
        unavailable or non-menu dishes.
        """
        ok, _ = CashierResponseGenerator._validate_spoken_menu_facts_detailed(
            spoken=spoken,
            expected_items=expected_items,
            action_result=action_result,
            cart_snapshot=cart_snapshot,
            evidence_context=evidence_context,
        )
        return ok

    @staticmethod
    def _validate_spoken_menu_facts_impl(
        *,
        spoken: str,
        expected_items: Optional[List[Dict[str, Any]]] = None,
        action_result: Optional[Dict[str, Any]] = None,
        cart_snapshot: Optional[Dict[str, Any]] = None,
    ) -> bool:

        spoken_lower = spoken.lower()
        act_res = action_result or {}
        action = act_res.get("action") or act_res.get("action_type") or ""
        allow_unavailable_mention = (
            action in {"item_unavailable", "unsupported_cuisine", "beverage_inquiry", "allergen_query", "inquiry", "clarify_item"}
            or act_res.get("status") == "rejected"
        )
        is_negated = any(neg in spoken_lower for neg in _NEGATION_MARKERS)

        # 1. Non-menu food claims
        for dish in _NON_MENU_FOODS:
            if re.search(r"\b" + re.escape(dish) + r"\b", spoken_lower):
                if allow_unavailable_mention and is_negated:
                    continue
                if dish == "filter coffee" and is_negated:
                    continue
                logger.warning("Spoken validation rejected non-menu item offer: '%s'", dish)
                return False

        # 2. Unavailable/review items derived directly from live menu_data flags
        for unav in UNAVAILABLE_MENU_ITEMS:
            uname = (unav.get("name") or "").lower().strip()
            if not uname:
                continue
            if uname in spoken_lower:
                if is_negated:
                    continue
                logger.warning("Spoken validation rejected unavailable item offer: '%s'", uname)
                return False

        # 3. Prevent dropping 'Ghee' from canonical Dose Special names in positive offers (not disambiguation questions)
        if action != "clarify_item":
            for trunc, canonical in _GHEE_DOSA_CANONICAL_CHECKS:
                if re.search(r"\b" + re.escape(trunc) + r"\b", spoken_lower):
                    if trunc == "plain dosa" and any(
                        p in spoken_lower
                        for p in ("ghee plain dosa", "ghee paper plain dosa", "ghee pudi plain dosa", "paneer plain dosa", "cheese plain dosa")
                    ):
                        continue
                    if trunc == "set dosa" and any(p in spoken_lower for p in ("ghee set dosa", "ghee pudi set dosa")):
                        continue
                    if trunc == "rava dosa" and any(
                        p in spoken_lower
                        for p in ("ghee rava dosa", "ghee rava onion dosa", "ghee rava masala dosa", "ghee rava onion masala dosa")
                    ):
                        continue
                    if canonical not in spoken_lower:
                        logger.warning("Spoken validation rejected truncated dosa name: '%s' (expected '%s')", trunc, canonical)
                        return False

        # 4. Validate explicitly cited dish prices against authoritative menu catalogue
        # Check longest dish names first and ignore substring overlaps (e.g. 'Paneer Fried Rice' inside 'Schezwan Paneer Fried Rice')
        items_to_check = list(ALL_ITEMS.values())
        if expected_items:
            items_to_check.extend(expected_items)
        items_to_check.sort(key=lambda it: len(str(it.get("name") or "")), reverse=True)
        matched_spans: List[tuple[int, int]] = []

        for item in items_to_check:
            if "name" not in item or "price" not in item:
                continue
            name_lower = item["name"].lower()
            if name_lower in spoken_lower:
                actual_price = int(round(float(item["price"])))
                pat = r"(?<![a-z0-9])" + re.escape(name_lower) + r"(?![a-z0-9])([^0-9.!?]{0,25})(?:(?:₹|rs\.?|inr)\s*(\d+)|(?:costs?|priced?\s+at|price\s+is)\s*(?:₹|rs\.?|inr)?\s*(\d+)|(\d+)\s*(?:rupees|rs\b))"
                m = re.search(pat, spoken_lower)
                if m:
                    name_start = m.start()
                    name_end = name_start + len(name_lower)
                    if any(s <= name_start and name_end <= e for s, e in matched_spans):
                        continue
                    matched_spans.append((name_start, name_end))
                    between_text = m.group(1) or ""
                    after_text = spoken_lower[m.end():m.end() + 18]
                    if any(marker in between_text for marker in ("total", "cart", "bill", "tray", "subtotal", "ಒಟ್ಟು")):
                        continue
                    if re.match(r"^\s*\)?\s*(?:total|in\s+total|altogether|overall|ಒಟ್ಟು)\b", after_text):
                        continue
                    stated_str = next((g for g in m.groups()[1:] if g is not None), None)
                    if stated_str is not None:
                        stated_price = int(stated_str)
                        if stated_price != actual_price:
                            logger.warning(
                                "Spoken validation rejected price mismatch for '%s': stated ₹%d, actual ₹%d",
                                item["name"], stated_price, actual_price,
                            )
                            return False

        # 5. Validate explicitly stated cart totals against authoritative live cart snapshot
        if cart_snapshot and action in {
            "add_to_cart", "add", "add_multi_to_cart", "set_quantity",
            "update_quantity", "remove_from_cart", "remove", "replace_item",
            "view_cart", "checkout", "finish_order",
        }:
            expected_total = int(round(float(cart_snapshot.get("cart_total", 0.0))))
            total_match = re.search(
                r"(?:cart\s+total|total(?:\s+is|\s+to|\s+now|\s+comes\s+to)?|totaling|ಒಟ್ಟು(?:\s+ಮೊತ್ತ)?)[^0-9]{0,20}(?:₹|rs\.?|inr)?\s*(\d+)",
                spoken_lower,
            )
            if total_match and expected_total > 0:
                stated_total = int(total_match.group(1))
                if stated_total != expected_total:
                    logger.warning(
                        "Spoken validation rejected cart total mismatch: stated ₹%d, authoritative ₹%d",
                        stated_total, expected_total,
                    )
                    return False

        return True
