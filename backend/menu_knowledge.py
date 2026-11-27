"""
Prasadam Restaurant Menu Knowledge & Fact Grounding
Provides verified culinary facts derived strictly from authentic menu_data.py.

Legacy keyword-matching (`UNSUPPORTED_FOOD_PATTERNS` and phrase-sliced lookups)
has been retired in favor of dynamic POS tool calls (`browse_or_search_menu`,
`get_item_details`, `get_restaurant_policy_or_order`).
"""

from typing import Dict, List, Any, Optional
from menu_data import SECTION_ITEMS_DB

# Authoritative flat lookup built strictly from menu_data
ALL_ITEMS: Dict[str, Dict[str, Any]] = {}
for section_items in SECTION_ITEMS_DB.values():
    for item in section_items:
        ALL_ITEMS[item["id"]] = item

# Items explicitly unavailable or unstocked, derived dynamically from catalogue flags
UNAVAILABLE_MENU_ITEMS: List[Dict[str, Any]] = [
    item
    for items in SECTION_ITEMS_DB.values()
    for item in items
    if item.get("available") is False or item.get("requires_review") is True
]

JAIN_SECTION_ID = "north_indian_jain_items"


class MenuKnowledge:
    """Authoritative restaurant metadata and fact accessors derived from menu_data."""

    @staticmethod
    def get_item(item_id: str) -> Optional[Dict[str, Any]]:
        return ALL_ITEMS.get(item_id)

    @staticmethod
    def get_item_knowledge(item_id: str) -> Optional[Dict[str, Any]]:
        """Returns description and public culinary product knowledge for an item."""
        item = ALL_ITEMS.get(item_id)
        if not item:
            return None
        return {
            "id": item["id"],
            "name": item["name"],
            "description": item.get("description"),
            "product_knowledge": item.get("product_knowledge"),
        }

    @staticmethod
    def is_pure_veg() -> bool:
        """The Atom Prasadam is 100% pure vegetarian across the entire catalogue."""
        return all(it.get("is_veg", True) is not False for it in ALL_ITEMS.values())

    @staticmethod
    def get_jain_section() -> Dict[str, Any]:
        """Returns verified Jain items section from authentic catalogue."""
        jain_items = [
            it for it in SECTION_ITEMS_DB.get(JAIN_SECTION_ID, [])
            if it.get("available") is not False and it.get("requires_review") is not True
        ]
        return {
            "section_id": JAIN_SECTION_ID,
            "section_name": "North Indian Jain Items",
            "kannada_name": "ಉತ್ತರ ಭಾರತೀಯ ಜೈನ್ ಐಟಮ್ಸ್",
            "description": "Prepared without onion and garlic.",
            "items": [it["name"] for it in jain_items],
        }
