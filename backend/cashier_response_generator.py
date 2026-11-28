"""
Prasadam Grounded Menu Fact Validator
Provides deterministic post-response verification against authoritative menu_data
catalogue prices, unavailable/review flags, and live cart totals.

Legacy Stage B phrase templates and separate response synthesis LLM calls have been
retired; conversation turns are handled end-to-end by the unified tool-calling loop.
"""

import re
import logging
from typing import Dict, Any, Optional, List
from menu_knowledge import ALL_ITEMS, UNAVAILABLE_MENU_ITEMS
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


class CashierResponseGenerator:
    """Authoritative factual response guard shared by the unified conversation loop."""

    @staticmethod
    def _validate_spoken_menu_facts(
        spoken: str,
        expected_items: Optional[List[Dict[str, Any]]] = None,
        action_result: Optional[Dict[str, Any]] = None,
        cart_snapshot: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Validates that generated cashier text quotes accurate catalogue prices,
        accurate cart totals, canonical dish names, and never positively offers
        unavailable or non-menu dishes.
        """
        if not spoken or len(spoken.strip()) < 2:
            return False

        with perf_span(
            "response_generation",
            "validate_spoken_menu_facts",
            meta={"spoken_chars": len(spoken), "catalog_items": len(ALL_ITEMS)},
        ):
            return CashierResponseGenerator._validate_spoken_menu_facts_impl(
                spoken=spoken,
                expected_items=expected_items,
                action_result=action_result,
                cart_snapshot=cart_snapshot,
            )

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
                    if any(marker in between_text for marker in ("total", "cart", "bill", "tray", "subtotal", "ಒಟ್ಟು")):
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
