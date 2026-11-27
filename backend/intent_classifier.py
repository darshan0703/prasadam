"""
Canonical Menu Category & Section Ontology Metadata

Legacy deterministic intent classification (`_classify_deterministic`), alias
phrase dictionaries, and Stage A separate intent extraction have been retired in
favor of the unified LLM tool-calling cashier loop in conversation_service.py.
This module preserves structural hierarchy metadata only (without phrase aliases).
"""

CATEGORY_HIERARCHY = {
    "south_indian_favourites": {
        "id": "south_indian_favourites",
        "title_english": "South Indian Favourites",
        "title_kannada": "ದಕ್ಷಿಣ ಭಾರತೀಯ ವಿಶೇಷಗಳು",
        "sections": ["south_indian_breakfast", "dose_special", "bajji_pakoda_snacks"],
    },
    "meals_and_rice": {
        "id": "meals_and_rice",
        "title_english": "Meals & Rice",
        "title_kannada": "ಊಟ ಮತ್ತು ಅನ್ನದ ವಿಧಗಳು",
        "sections": ["meals", "chinese_rice_items", "north_indian_rice_items"],
    },
    "curries_and_main_course": {
        "id": "curries_and_main_course",
        "title_english": "Curries & Main Course",
        "title_kannada": "ಗ್ರೇವಿ ಮತ್ತು ಮುಖ್ಯ ಆಹಾರ",
        "sections": ["chinese_main_course", "dal_items", "kadai", "kofta", "north_indian_jain_items", "indian_curries"],
    },
    "starters_and_sides": {
        "id": "starters_and_sides",
        "title_english": "Starters & Sides",
        "title_kannada": "ಸ್ಟಾರ್ಟರ್ಸ್ ಮತ್ತು ಸೈಡ್ ಡಿಶ್ಗಳು",
        "sections": ["soups", "salads_raita_papad", "chinese_starters", "indian_starters"],
    },
    "indian_breads": {
        "id": "indian_breads",
        "title_english": "Indian Breads",
        "title_kannada": "ಭಾರತೀಯ ರೊಟ್ಟಿ ಮತ್ತು ಬ್ರೆಡ್",
        "sections": ["indian_breads_roti"],
    },
    "beverages_and_sweets": {
        "id": "beverages_and_sweets",
        "title_english": "Beverages & Sweets",
        "title_kannada": "ಪಾನೀಯಗಳು ಮತ್ತು ಸಿಹಿತಿಂಡಿಗಳು",
        "sections": ["hot_beverages", "sweet_items"],
    },
}

SECTION_HIERARCHY = {
    "south_indian_breakfast": {
        "id": "south_indian_breakfast",
        "parent_category": "south_indian_favourites",
        "canonical_name": "South Indian Breakfast",
        "kannada_name": "ದಕ್ಷಿಣ ಭಾರತೀಯ ಉಪಾಹಾರ",
    },
    "dose_special": {
        "id": "dose_special",
        "parent_category": "south_indian_favourites",
        "canonical_name": "Dose Special",
        "kannada_name": "ದೋಸೆ ವಿಶೇಷ",
    },
    "bajji_pakoda_snacks": {
        "id": "bajji_pakoda_snacks",
        "parent_category": "south_indian_favourites",
        "canonical_name": "Bajji / Pakoda / Snacks",
        "kannada_name": "ಬಜ್ಜಿ / ಪಕೋಡ / ತಿಂಡಿಗಳು",
    },
    "meals": {
        "id": "meals",
        "parent_category": "meals_and_rice",
        "canonical_name": "Meals",
        "kannada_name": "ಊಟ",
    },
    "chinese_rice_items": {
        "id": "chinese_rice_items",
        "parent_category": "meals_and_rice",
        "canonical_name": "Chinese Rice Items",
        "kannada_name": "ಚೈನೀಸ್ ರೈಸ್ ಐಟಮ್ಸ್",
    },
    "north_indian_rice_items": {
        "id": "north_indian_rice_items",
        "parent_category": "meals_and_rice",
        "canonical_name": "North Indian Rice Items",
        "kannada_name": "ಉತ್ತರ ಭಾರತೀಯ ರೈಸ್ ಐಟಮ್ಸ್",
    },
    "chinese_main_course": {
        "id": "chinese_main_course",
        "parent_category": "curries_and_main_course",
        "canonical_name": "Chinese Main Course",
        "kannada_name": "ಚೈನೀಸ್ ಮೇನ್ ಕೋರ್ಸ್",
    },
    "dal_items": {
        "id": "dal_items",
        "parent_category": "curries_and_main_course",
        "canonical_name": "Dal Items",
        "kannada_name": "ದಾಲ್ ಐಟಮ್ಸ್",
    },
    "kadai": {
        "id": "kadai",
        "parent_category": "curries_and_main_course",
        "canonical_name": "Kadai",
        "kannada_name": "ಕಡಾಯಿ",
    },
    "kofta": {
        "id": "kofta",
        "parent_category": "curries_and_main_course",
        "canonical_name": "Kofta",
        "kannada_name": "ಕೊಫ್ತಾ",
    },
    "north_indian_jain_items": {
        "id": "north_indian_jain_items",
        "parent_category": "curries_and_main_course",
        "canonical_name": "North Indian Jain Items",
        "kannada_name": "ಉತ್ತರ ಭಾರತೀಯ ಜೈನ್ ಐಟಮ್ಸ್",
    },
    "indian_curries": {
        "id": "indian_curries",
        "parent_category": "curries_and_main_course",
        "canonical_name": "Indian Curries",
        "kannada_name": "ಭಾರತೀಯ ಮೇಲೋಗರಗಳು (ಕರಿಗಳು)",
    },
    "soups": {
        "id": "soups",
        "parent_category": "starters_and_sides",
        "canonical_name": "Soups",
        "kannada_name": "ಸೂಪ್ಸ್",
    },
    "salads_raita_papad": {
        "id": "salads_raita_papad",
        "parent_category": "starters_and_sides",
        "canonical_name": "Salads / Raita / Papad",
        "kannada_name": "ಸಲಾಡ್ಸ್ / ರಾಯ್ತ / ಹಪ್ಪಳ",
    },
    "chinese_starters": {
        "id": "chinese_starters",
        "parent_category": "starters_and_sides",
        "canonical_name": "Chinese Starters",
        "kannada_name": "ಚೈನೀಸ್ ಸ್ಟಾರ್ಟರ್ಸ್",
    },
    "indian_starters": {
        "id": "indian_starters",
        "parent_category": "starters_and_sides",
        "canonical_name": "Indian Starters",
        "kannada_name": "ಭಾರತೀಯ ಸ್ಟಾರ್ಟರ್ಸ್",
    },
    "indian_breads_roti": {
        "id": "indian_breads_roti",
        "parent_category": "indian_breads",
        "canonical_name": "Indian Breads / Roti",
        "kannada_name": "ಭಾರತೀಯ ರೊಟ್ಟಿ ಮತ್ತು ಬ್ರೆಡ್",
    },
    "hot_beverages": {
        "id": "hot_beverages",
        "parent_category": "beverages_and_sweets",
        "canonical_name": "Hot Beverages",
        "kannada_name": "ಬಿಸಿ ಪಾನೀಯಗಳು",
    },
    "sweet_items": {
        "id": "sweet_items",
        "parent_category": "beverages_and_sweets",
        "canonical_name": "Sweet Items",
        "kannada_name": "ಸಿಹಿ ಪದಾರ್ಥಗಳು",
    },
}

VALID_CATEGORY_IDS = set(CATEGORY_HIERARCHY.keys())
VALID_SECTION_IDS = set(SECTION_HIERARCHY.keys())
