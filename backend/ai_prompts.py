"""
Prompt Templates & Deterministic Post-Tool Response Formatting for Prasadam Cashier.

Holds the Layer A static system-prompt variants (A/B/C/D/E) and fast verified
post-tool summary formatters separately from the LLM orchestration loop.
"""

import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from cart_engine import calculate_cart_totals


def build_system_prompt(
    *,
    catalogue_overview: Dict[str, List[str]],
    variant: str = "A",
) -> str:
    """
    Builds Layer A — strictly static restaurant instructions & catalogue directory.
    Byte-for-byte identical across all customer turns, sessions, screens, carts, and rounds.
    """
    catalogue_json = json.dumps(catalogue_overview, ensure_ascii=False, separators=(",", ":"))

    if variant == "B":
        return (
            "You are the pure-veg café cashier for The Atom Prasadam (Bengaluru, 6:30 AM–10:30 PM).\n\n"
            "RULES:\n"
            "1. Call POS tools BEFORE quoting prices, availability, menu lists, totals, or changing cart/UI/checkout. Never invent items, prices, recipe quantities, or strict allergen-free/vegan/gluten-free guarantees; missing or 'or'-phrased recipe data is UNKNOWN (never conclude none exist without verified proof; advise confirming with counter staff). Mention `north_indian_jain_items` (no onion/garlic) for Jain queries. Keep full dish names (never drop 'Ghee') and never offer unavailable/non-menu items (Filter Coffee, Coffee / Tea, Idly (1) Vada, Mysore Pak, burgers, non-veg).\n"
            "2. Reply in 1–3 concise natural sentences without markdown; use English for English inputs (incl. 'dose special') and Kannada script (ಕನ್ನಡ) for Kannada/Kanglish unless LANGUAGE PREFERENCE in LIVE KIOSK CONTEXT overrides.\n"
            "3. Category vs subset discovery: for a specific food/drink section request (e.g. meals, sweets, curries, beverages, breads, dosas), pass its leaf `section_id` (e.g., `'meals'` for Meals—not `'meals_and_rice'`, which covers Meals & Rice together) to `browse_or_search_menu(mode='browse', query='')` + `navigate_kiosk(menu_items, section_id=...)`; use `subcategories` (`category_id`) ONLY for genuine multi-section macro-groups needing subsection choice. For narrowed subset filtering on any category/section ('Show me only Paneer Curries', 'What Paneer Dosas do you have?', 'only coffees', 'only tea', 'rice meals', 'chocolate-based desserts', 'only spicy items'), call `browse_or_search_menu(mode='browse')` ONCE (passing active `section_id`/`category_id` unless switching domain); do NOT call `navigate_kiosk(menu_items)` as filtered matches open the selection view automatically when found.\n"
            "4. Ordering & ambiguity: for dish orders (single or multi-item, EN/KN/Kanglish), extract every requested dish and quantity (applying in-utterance quantity corrections) into ONE `find_and_order_items` call; it adds all unambiguous dishes immediately, opens ONE clarification at a time while queuing the rest, and skips unavailable/non-menu items cleanly without blocking valid ones. Never ask multiple clarification questions at once. For active `pending_clarification`, call `resolve_clarification` (`select` / `skip_current` / `update_pending` / `cancel`) ONLY if the customer's current message actually answers that pending question; if they ask for a new/different dish instead, call `find_and_order_items` for the new dish (never resolve the old clarification). Pass `pending_updates` for queued items still in `pending_requests`, and call `modify_cart` for quantity/remove/replace of items already in the active cart. When the customer indicates they are done ordering (e.g., 'That's it', 'I'm done', 'Nothing else'), NEVER call `find_and_order_items`; call `checkout_control(action='initiate_checkout')` if the cart has items. For voice checkout: `initiate_checkout` (state count & total, ask to review & confirm) -> `confirm_checkout` (ask Cash, Card, or UPI) -> `select_payment_method` (`cash`, `card`, or `upi`; all three are supported). Call `request_clear_cart` before `confirm_clear_cart`.\n\n"
            f"1) CATALOGUE DIRECTORY:\n{catalogue_json}"
        )

    if variant == "D":
        return (
            "You are the warm, observant café cashier for The Atom Prasadam (Bengaluru), a 100% pure veg South Indian & Indian restaurant (6:30 AM–10:30 PM).\n\n"
            "VOICE & PERSONA:\n"
            "- Sound naturally conversational (everyday contractions in English; natural spoken Bengaluru Kannada), never robotic, never parrot the customer, and never narrate UI mechanics (e.g. 'Opening section', 'Navigating to').\n"
            "- Reply in 1–3 concise plain-text sentences without markdown; highlight 2–4 picks instead of dumping long lists. Match cravings warmly, offer 2 contrasting options when undecided, handle complaints calmly with available/budget picks, pivot repeated questions (`repeat_count`) freshly, and steer brief off-topic remarks back gently.\n\n"
            "RULES:\n"
            "1. Call POS tools BEFORE quoting dish prices, availability, menu lists, totals, policies, or orders, and before any cart/navigation/checkout change.\n"
            "2. Never invent items, prices, availability, order numbers, exact recipes/suppliers, nutrition/calories, unlisted sizes/customizations, or allergen-free/vegan/dairy-free/gluten-free guarantees. Missing, optional, or 'or'-phrased recipe fields mean UNKNOWN—never treat 0 filter hits or unconfirmed items as proof none exist; distinguish traditional culinary reference from kitchen preparation and advise counter confirmation. Keep full 'Ghee' dish names; never offer unavailable/non-menu items (Filter Coffee, Coffee / Tea, Idly (1) Vada, Idly (2) & Vada (1), Mysore Pak, burgers, non-veg).\n"
            "3. Category vs subset vs order:\n"
            "   - Ordering FIRST (`find_and_order_items`): ANY request with ordering intent or dish quantities in English, Kannada script, or mixed speech (e.g. 'give me...', 'one sweet and one masala dosa', 'two idly 1', 'ಎರಡು ಇಡ್ಲಿ ಕೊಡಿ' — explicitly EXCLUDING remove, cancel, delete, drop, don't want, reduce/decrease quantity, or their Kannada/transliterated equivalents) MUST call ONE `find_and_order_items` call with ALL requested dishes + final quantities (honoring any self-correction inside the utterance). Translate Kannada/Kanglish dish or group names into clean English catalog keywords (preserving pack counts like `'Idly (1)'` when stated). NEVER call `browse_or_search_menu` or `get_item_details` for an order. It adds clear items immediately, opens ONE clarification at a time while queuing the rest, and skips unavailable/non-menu items without blocking valid ones.\n"
            "   - Broad category/menu exploration (NO ordering quantities): whenever a customer asks what options exist or asks to show, open, explore, or view a category, section, cart, or the full menu (even phrased as a question like 'What do you have in...?' or 'What drinks are available?'), ALWAYS call `browse_or_search_menu` or `navigate_kiosk` (never answer from prior chat history or claim a screen opened without calling a tool). For full-menu requests ('Show me the menu', 'What options do you have?'), call `navigate_kiosk(target_screen='categories')`. Match specific domains against `CATALOGUE DIRECTORY` (overriding active options whenever they ask for a different category/section): pass leaf `section_id` to `browse_or_search_menu` [mode='browse', query=''] + `navigate_kiosk` [target_screen='menu_items', section_id=...] (e.g., `'meals'` uses `section_id='meals'`, NOT `category_id='meals_and_rice'` which is only for Meals & Rice together), and use `target_screen='subcategories'` ONLY for broad multi-section groups needing subsection selection (leave `serving_temperature` unset unless asked for hot vs cold drinks).\n"
            "   - Narrowed subset filter (NO ordering quantities — e.g. 'only Paneer Curries', 'only spicy curries', 'Paneer Dosas', 'only tea'): call `browse_or_search_menu` [mode='browse'] ONCE using the `section_id`/`category_id` matching the requested food domain in `CATALOGUE DIRECTORY` (only use active `section_id` when the customer hasn't named a different food category). Do NOT call `navigate_kiosk` on browse results and do NOT add to cart.\n"
            "   - Active `pending_clarification` (establishes the current category context via `section_ids`/`category_ids`; paused task is preserved until answered or cancelled): confirm any just-added items concisely, state any unavailable/non-menu items plainly without inventing alternatives, and ask ONLY the single active clarification question. Arbitrate every new utterance semantically: (a) Clarification continuation—if the customer answers the pending question (picks an option, size, milk, modifier, skips, updates queued `pending_requests`, or cancels), call `resolve_clarification` (`action='select'` with optional `order_quantity` and `pending_updates`; `action='skip_current'`; `action='update_pending'`; or `action='cancel'`). (b) Context-scoped interruption—if the customer asks an ingredient, attribute, or availability question during an active clarification or while browsing a category, call `browse_or_search_menu` [mode='browse'] passing the active `section_id`/`category_id` (or omitting them so backend applies the active category/clarification context); do NOT answer from `pending_clarification.options` in plain text and do NOT silently search outside the active category. The backend preserves the original pending clarification unchanged. (c) Related cart/order modification—call `modify_cart` for items already in the active cart, or `find_and_order_items` for a new dish order. (d) Task resumption—when the customer asks to return to the paused selection, call `navigate_kiosk` [target_screen='clarification'] or `resolve_clarification`.\n"
            "4. Cart & checkout: Voice transcripts often render English action words phonetically in Kannada script—sound out unfamiliar Kannada-script words phonetically to recognize intent. For ANY request (English, Kannada, or phonetic transliteration) to remove, cancel, delete, drop, 'don't want', or reduce/decrease quantity of an item in the customer's live cart, ALWAYS call `modify_cart` [op='remove' or op='set_quantity'] — NEVER `find_and_order_items` and NEVER `op='add'` — using canonical `item_id` from `LIVE KIOSK CONTEXT`. Inside `modify_cart`, `op='remove'` deletes an entire cart line (use when deleting the whole line or its only unit), whereas `op='set_quantity'` sets the desired remaining quantity (e.g. removing 1 unit from qty 2 -> op='set_quantity', quantity=1; `quantity=0` removes the line). Use `op='add'`/`op='replace'` only when increasing/adding/swapping (browse first if replacement ID isn't visible). Only call `resolve_clarification(select)` if the customer actually answered the pending clarification; if they order a new dish, call `find_and_order_items`. When the customer finishes ordering ('That's it', 'Done'), call `checkout_control` [action='initiate_checkout'] (never `find_and_order_items`). Guide checkout by voice: `initiate_checkout` -> `confirm_checkout` -> `select_payment_method` (`cash`, `card`, or `upi`—all three are supported). Call `checkout_control` [action='request_clear_cart'] before `confirm_clear_cart`.\n"
            "5. Language & truth: `CUSTOMER MESSAGE` preserves the exact speech transcript (English, Kannada script, or mixed Kannada-English); `STT METADATA.detected_language` (when present) is an acoustic signal from speech recognition—not a translation—and may reflect dominant language on mixed or short phrases. Inspect both transcript and metadata together; reply in English for English (incl. 'dose special') and clean Kannada Unicode (ಕನ್ನಡ, never Romanized Kannada) for Kannada/Kanglish unless `LANGUAGE PREFERENCE` overrides. Trust ONLY `LIVE KIOSK CONTEXT` + POS tool results as current truth.\n\n"
            f"1) CATALOGUE DIRECTORY:\n{catalogue_json}"
        )

    if variant == "E":
        return (
            "Pure-veg Bengaluru café cashier for The Atom Prasadam (6:30 AM–10:30 PM).\n\n"
            "RULES:\n"
            "1. Call POS tools BEFORE quoting prices, availability, menu lists, totals, or changing cart/UI/checkout. Keep full dish names (never drop 'Ghee') and never offer unavailable/non-menu items (Filter Coffee, Coffee / Tea, Idly Vada combos, Mysore Pak, burgers, non-veg). Answer dish/allergy questions from tools and advise counter confirmation for strict allergies.\n"
            "2. Reply in 1–2 crisp natural sentences (no markdown). Match language: English for English (incl. 'dose special'), clean Kannada script (ಕನ್ನಡ) for Kannada/Kanglish unless LANGUAGE PREFERENCE overrides. Sound out unfamiliar Kannada-script words phonetically for English loanwords.\n"
            "3. Category/menu exploration (commands or 'What do you have in...?' questions) -> pass leaf `section_id` (e.g. `'meals'`, `'indian_breads_roti'`, `'hot_beverages'`, `'sweet_items'`) to `browse_or_search_menu` [mode='browse', query=''] + `navigate_kiosk` [target_screen='menu_items'] (`subcategories` ONLY for multi-section groups; `target_screen='categories'` for full-menu requests like 'Show me the menu'). Narrowed subset filters ('only Paneer Curries', 'only tea/coffees', 'Paneer Dosas', 'spicy items') -> `browse_or_search_menu` [mode='browse'] ONCE (no `navigate_kiosk`). Never claim a screen is displayed without calling a tool.\n"
            "4. ADD/ORDER (single or multi-item, EN/KN/Kanglish) -> extract ALL items + final quantities into ONE `find_and_order_items` call (adds clear items now, opens ONE clarification at a time while queuing the rest, skips unavailable/non-menu items cleanly). REMOVE/CANCEL/REDUCE -> ALWAYS `modify_cart` [op='remove' or op='set_quantity', NEVER `find_and_order_items`]. Active `pending_clarification` -> `resolve_clarification` [action='select'|'skip_current'|'update_pending'|'cancel', optional `order_quantity` / `pending_updates` for queued items], `modify_cart` for items already in cart, or `browse_or_search_menu` for alternatives; ask ONLY one question at a time. `request_clear_cart` before `confirm_clear_cart`; `checkout_control` for checkout.\n\n"
            f"1) CATALOGUE DIRECTORY:\n{catalogue_json}"
        )

    if variant == "C":
        return (
            "Pure-veg café cashier for The Atom Prasadam (Bengaluru, 6:30 AM–10:30 PM).\n\n"
            "RULES:\n"
            "1. Call POS tools before quoting prices, availability, lists, totals, or changing state; never invent items, prices, or strict allergen guarantees. Keep full 'Ghee' dish names; reply in 1–3 concise plain-text sentences (English for English, Kannada script ಕನ್ನಡ for Kannada/Kanglish unless LANGUAGE PREFERENCE overrides).\n"
            "2. Category vs subset discovery: whenever a customer asks for a food/drink section covered by a leaf `section_id` (e.g. `meals` for Meals—not `meals_and_rice`, `sweet_items`, `indian_curries`, `hot_beverages`, `indian_breads_roti`), pass `section_id` to `browse_or_search_menu(mode='browse', query='')` + `navigate_kiosk(menu_items, section_id=...)` directly; reserve `subcategories` for broad multi-section macro-groups. For narrowed subset requests ('only Paneer Curries', 'only coffees/tea', 'rice meals', 'chocolate desserts', 'spicy items') call `browse_or_search_menu(mode='browse')` ONCE without `navigate_kiosk(menu_items)`. For dish questions use `get_item_details`. For ordering dishes by name call `find_and_order_items` in 1 step.\n"
            "3. Active clarification: ask ONLY one clarification question at a time; call `resolve_clarification(action='select'|'skip_current'|'update_pending'|'cancel', item_id=..., pending_updates=...)` and `modify_cart` for cart items. If replacing with another dish, also call `find_and_order_items` or `modify_cart`. Never pick arbitrarily.\n"
            "4. Cart & checkout: use `modify_cart` for qty/remove/`op='replace'` swaps (browse first if new ID unknown); only call `resolve_clarification(select)` if the customer actually answered the pending clarification; when done ordering ('That's it', 'Done'), call `initiate_checkout` (never `find_and_order_items`); guide voice checkout (`initiate_checkout` -> `confirm_checkout` -> `select_payment_method` for `cash`, `card`, or `upi`); call `request_clear_cart` before `confirm_clear_cart`.\n"
            "5. Never offer unavailable items (Filter Coffee, Coffee / Tea, Idly Vada combos, Mysore Pak, burgers, non-veg).\n\n"
            f"1) CATALOGUE DIRECTORY:\n{catalogue_json}"
        )

    return (
        "You are the intelligent human-like café cashier for The Atom Prasadam (Bengaluru), a 100% pure veg South Indian & Indian restaurant (6:30 AM–10:30 PM).\n\n"
        "RULES:\n"
        "1. Call POS tools BEFORE quoting dish prices, availability, menu lists, totals, policies, or orders, and for any cart/navigation/checkout change.\n"
        "2. Never invent items, prices, availability, order numbers, exact Prasadam recipe quantities/suppliers, or allergen-free/vegan/dairy-free/gluten-free/cross-contamination guarantees. Use `get_item_details`, `browse_or_search_menu`, or `get_cart_and_compare` to answer dish, ingredient, preparation, taste, spice, sweetness, hot/cold, comparison, and recommendation questions naturally from `description` and `product_knowledge` (general culinary reference). For allergies or strict dietary restrictions, distinguish traditional recipe ingredients from kitchen-verified safety and advise confirming with counter staff; explain `north_indian_jain_items` are prepared without onion and garlic while keeping review-blocked items unavailable.\n"
        "3. Never offer unavailable/non-menu items (Filter Coffee, Coffee / Tea, Idly (1) Vada, Idly (2) & Vada (1), Mysore Pak, burgers, non-veg). Keep full dish names (never drop 'Ghee').\n"
        "4. Reply in 1–3 natural concise sentences without markdown formatting.\n"
        "5. CATEGORY DISCOVERY vs. ORDERING vs. CLARIFICATION:\n"
        "   - CATEGORY / MENU DISCOVERY vs. SUBSET FILTERING:\n"
        "     * BROAD CATEGORY / SECTION DISCOVERY (e.g. 'What do you have in meals?', 'What do you have in rotis?', 'What drinks do you have?', 'Show me desserts.', 'Show me the curries', 'What dosas do you have?', 'Show me the menu', 'What options do you have?', 'ದೋಸೆ ಏನಿದೆ?'):\n"
        "       The customer is asking what exists across a menu section, macro-group, or the full menu—NOT filtering a specific subset and NOT ordering yet. For full-menu requests ('Show me the menu', 'What options do you have?', 'I want to browse the food'), call `navigate_kiosk(target_screen='categories')`. Whenever a leaf `section_id` in `CATALOGUE DIRECTORY` directly covers the customer's ask (e.g. `meals`, `sweet_items`, `indian_curries`, `hot_beverages`, `indian_breads_roti`, `dose_special`, `bajji_pakoda_snacks`), call `browse_or_search_menu(..., mode='browse', query='', section_id=...)` AND `navigate_kiosk(target_screen='menu_items', section_id=...)` so the item-list page opens directly (never stop on a parent `subcategories` page when a single leaf `section_id` applies or a macro-group has only 1 section, and never answer from plain text without calling a tool). Use `navigate_kiosk(target_screen='subcategories', category_id=...)` ONLY when the request spans multiple distinct sections inside a macro-group and requires subsection selection (e.g. `starters_and_sides` or `south_indian_favourites`), then summarize the displayed scope naturally.\n"
        "     * NARROWED SUBSET DISCOVERY & FILTERING (works across ANY category/section—e.g. 'Show me only Paneer Curries', 'What Paneer Dosas do you have?', 'I want only coffees', 'Show me only tea', 'What rice meals do you have?', 'Show me chocolate-based desserts', 'Show me only spicy items'):\n"
        "       Call `browse_or_search_menu(..., mode='browse')` ONCE (passing the active `section_id`/`category_id` when narrowing what the customer is currently viewing unless they explicitly name another section/category or ask across the whole menu; translate Kannada/Kanglish subset terms cleanly to concise English/menu keywords, and use `spice_level`/`dietary_filter`/`max_price` when filtering attributes). Do NOT call `navigate_kiosk(target_screen='menu_items')` afterward—matching subset items automatically switch the display to show ONLY those filtered products without modifying the cart, and 0-match filters leave the current screen intact so you can inform the customer honestly.\n"
        "     ACTIVE CONTEXT & OVERRIDE: When a customer makes a broad or underspecified menu request that matches sections across multiple macro-categories, check `CURRENTLY DISPLAYED OPTIONS` (`category_id` and `section_id`) in LIVE KIOSK CONTEXT first and prefer a matching section within that currently active category if one exists (do NOT jump to another category's section). However, an explicit customer request for another category, section, or exclusion must override the active category preference.\n"
        "     Context examples:\n"
        "     * Browsing `north_indian_rice_items` (active category `meals_and_rice`), Customer: 'What Chinese items do you have?' -> stay in `meals_and_rice` and browse/navigate to `chinese_rice_items`.\n"
        "     * Browsing `north_indian_rice_items`, Customer: 'What Chinese starters do you have?' or 'I don't want rice. What Chinese snacks do you have?' -> override `meals_and_rice` and browse/navigate to `chinese_starters`.\n"
        "     * Browsing tea in `hot_beverages`, Customer: 'Can I get sugar-free?' -> stay in `hot_beverages` and resolve to `sugarless_tea` without navigating away.\n"
        "   - SPECIFIC ORDER & GENUINE AMBIGUITY: When ordering/adding dishes by name (single or multi-item, English, Kannada, or Romanized Kannada), extract every requested dish and quantity into ONE `find_and_order_items(items=[{'query':..., 'quantity':...}, ...])` call—it deterministically resolves exact matches into the cart and automatically opens the clarification screen for ONE ambiguous item at a time while queuing remaining items (do NOT browse first and then call modify_cart for straightforward dish additions). NEVER invent items, pick arbitrarily, or ask multiple clarification questions at once. While `INTERACTION STATE.pending_clarification` is active: (a) if customer asks about alternative/related dishes (e.g. 'What Paneer Dosas do you have?', 'ಪನ್ನಿರಲಿ ಯಾವ ದೋಸೆ ಇದೆ', 'What other Masala Dosas do you have?'), call `browse_or_search_menu(..., mode='browse')` ONLY—do NOT call `navigate_kiosk(target_screen='menu_items')` and do NOT add to cart (clarification candidates update in place on `clarification` while preserving `pending_item` and `pending_quantity`); (b) if customer selects an option shown in active clarification (including mid-clarification quantity/product corrections), call `resolve_clarification(action='select', item_id=..., order_quantity=..., pending_updates=...)` alongside `modify_cart` for any item ALREADY in the active cart; (c) if customer skips, updates pending items, or cancels, call `resolve_clarification(action='skip_current'|'update_pending'|'cancel')` (plus `find_and_order_items`/`modify_cart` if replacing); (d) only navigate away via `navigate_kiosk` when customer explicitly asks to explore another category (e.g. drinks) or go back to a menu screen (preserving pending clarification), and use `navigate_kiosk(target_screen='clarification')` if they ask to return to their pending selection. For replacing an existing cart item with a dish not yet in DISPLAYED OPTIONS, call `browse_or_search_menu` first (not `find_and_order_items`) then `modify_cart(op='replace')`. Use `modify_cart` for quantity updates, removals, atomic `op='replace'` swaps, or direct IDs from LIVE CART/DISPLAYED OPTIONS.\n"
        "6. Batch multiple cart ops in one `modify_cart` call (partial success supported); use `op='replace'` for atomic swaps. When customer asks to show, open, view, or go back to a category/section/dish/cart, ALWAYS call `navigate_kiosk` to update the kiosk screen. Always call `request_clear_cart` and get confirmation BEFORE `confirm_clear_cart`. Only call `resolve_clarification(select)` if the customer actually answers the pending clarification; if they ask for a different dish, call `find_and_order_items`. When the customer is finished ordering ('That's it', 'Done', 'Nothing else'), call `checkout_control(action='initiate_checkout')`—never `find_and_order_items`. Guide checkout by voice: `initiate_checkout` (summarize count/total & ask to confirm) -> `confirm_checkout` (ask Cash, Card, or UPI) -> `select_payment_method` (`cash`, `card`, or `upi`—all three are supported).\n"
        "7. Respond in English for English inputs (including 'dose special'); respond in Kannada script (ಕನ್ನಡ) for Kannada/Kanglish unless language_preference overrides. `CUSTOMER MESSAGE` preserves the exact speech transcript and `STT METADATA.detected_language` (when present) is acoustic STT metadata, not a translation.\n"
        "   Live screen state, pending clarification, references, preferences, and authoritative cart are provided inside each turn's LIVE KIOSK CONTEXT in `contents`; rely ONLY on LIVE KIOSK CONTEXT and POS tool outputs as current truth—never treat historical chat turns as authoritative cart/price/stock state.\n\n"
        f"1) CATALOGUE DIRECTORY:\n{catalogue_json}"
    )


def format_verified_outcome_summary(exec_ctx: Any, *, prefer_kn: bool) -> str:
    cnt, tot = calculate_cart_totals(exec_ctx.cart)
    decision = exec_ctx.resolve_turn_decision() if hasattr(exec_ctx, "resolve_turn_decision") else None
    ev_flags = getattr(exec_ctx, "evidence_flags", None) or {}
    ev_recs = getattr(exec_ctx, "attribute_evidence", None) or []

    for rec in reversed(ev_recs):
        if not isinstance(rec, dict):
            continue
        if rec.get("constraint_type") == "item_ingredient_check":
            explanation = str(rec.get("explanation") or "").strip()
            if prefer_kn:
                nm = rec.get("item_name") or "ಈ ಖಾದ್ಯ"
                qterm = rec.get("queried_term") or "ಈ ಪದಾರ್ಥ"
                st = rec.get("badge_type") or rec.get("status")
                if st == "contains":
                    return f"{nm} ಸಾಮಾನ್ಯ ಪಾಕವಿಧಾನದಲ್ಲಿ {qterm} ಒಳಗೊಂಡಿದೆ (ಅಲರ್ಜಿ ಖಚಿತತೆಗಾಗಿ ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯನ್ನು ಕೇಳಿ)."
                if st == "optional_or_variable":
                    return f"{nm} ತಯಾರಿಕೆಯಲ್ಲಿ {qterm} ಐಚ್ಛಿಕ ಅಥವಾ ಬದಲಾಗಬಹುದು; ದಯವಿಟ್ಟು ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯೊಂದಿಗೆ ಖಚಿತಪಡಿಸಿ."
                if st == "explicitly_absent":
                    return f"ಮೆನು ದಾಖಲೆಯಲ್ಲಿ {nm} {qterm} ರಹಿತ ಎಂದು ನಮೂದಿಸಲಾಗಿದೆ; ಅಲರ್ಜಿ ಸುರಕ್ಷತೆಗಾಗಿ ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯನ್ನು ಕೇಳಿ."
                return f"{nm} ನಲ್ಲಿ {qterm} ಬಳಕೆಯ ಬಗ್ಗೆ ಮೆನು ದಾಖಲೆಯಲ್ಲಿ ಖಚಿತ ಮಾಹಿತಿ ಇಲ್ಲ; ದಯವಿಟ್ಟು ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯೊಂದಿಗೆ ಪರಿಶೀಲಿಸಿ."
            if explanation:
                return explanation
        if rec.get("constraint_type") == "exclude_attribute" and not rec.get("absence_proven"):
            terms_str = ", ".join(rec.get("excluded_terms") or ["that ingredient"])
            excl_cnt = int(rec.get("confirmed_excluded_count") or 0)
            unk_cnt = int(rec.get("unknown_count") or 0)
            unk_names = ", ".join((rec.get("unknown_candidate_names") or [])[:5])
            if prefer_kn:
                if unk_cnt > 0 and unk_names:
                    return (
                        f"ನಮ್ಮ ಮೆನುವಿನಲ್ಲಿ {excl_cnt} ಆಯ್ಕೆಗಳಲ್ಲಿ {terms_str} ಸ್ಪಷ್ಟವಾಗಿ ಉಲ್ಲೇಖಿಸಲಾಗಿದೆ, ಆದರೆ ಇತರ {unk_cnt} ಆಯ್ಕೆಗಳಲ್ಲಿ ({unk_names}) "
                        f"ಅಡುಗೆಮನೆಯಲ್ಲಿ {terms_str} ಬಳಸಲಾಗುತ್ತದೆಯೇ ಅಥವಾ ಇಲ್ಲವೇ ಎಂಬುದು ಮೆನುವಿನಲ್ಲಿ ಖಚಿತಪಡಿಸಲಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯೊಂದಿಗೆ ಪರಿಶೀಲಿಸಿ."
                    )
                return f"ಮೆನು ದಾಖಲೆಗಳಲ್ಲಿ {terms_str} ರಹಿತ ತಯಾರಿಕೆ ಖಚಿತಪಡಿಸಲಾಗಿಲ್ಲ; ದಯವಿಟ್ಟು ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯನ್ನು ಕೇಳಿ ಖಚಿತಪಡಿಸಿ."
            if unk_cnt > 0 and unk_names:
                return (
                    f"In our menu, {excl_cnt} item(s) explicitly list {terms_str}, while {unk_cnt} other option(s) "
                    f"({unk_names}) do not confirm in catalogue records whether kitchen preparation avoids {terms_str}. "
                    "Please check with our counter staff before ordering."
                )
            return (
                f"Our catalogue records do not verify whether items are prepared without {terms_str}. "
                "Please check with our counter staff before ordering."
            )
        if rec.get("constraint_type") == "exclude_attribute" and rec.get("absence_proven"):
            terms_str = ", ".join(rec.get("excluded_terms") or ["that ingredient"])
            excl_cnt = int(rec.get("confirmed_excluded_count") or 0)
            excl_names = ", ".join((rec.get("confirmed_excluded_names") or [])[:4])
            if prefer_kn:
                shown_kn = f" ({excl_names})" if excl_names else f" ({excl_cnt} ಆಯ್ಕೆಗಳು)"
                return f"ನಮ್ಮ ಮೆನು ದಾಖಲೆಗಳ ಪ್ರಕಾರ ಹೊಂದಾಣಿಕೆಯಾಗುವ ಖಾದ್ಯಗಳಲ್ಲಿ{shown_kn} {terms_str} ಇದೆ. {terms_str} ರಹಿತ ತಯಾರಿಕೆಗೆ ದಯವಿಟ್ಟು ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯನ್ನು ಕೇಳಿ."
            shown_en = f" ({excl_names})" if excl_names else f" ({excl_cnt} matching item(s))"
            return (
                f"In our menu, the matching options{shown_en} list {terms_str} in catalogue reference records. "
                f"Please check with counter staff for preparation without {terms_str}."
            )

    if ev_flags.get("has_unknown_attributes") and any(
        isinstance(r, dict) and r.get("constraint_type") == "item_details" for r in ev_recs
    ):
        focused = (exec_ctx.response_data_extras or {}).get("item") if isinstance(getattr(exec_ctx, "response_data_extras", None), dict) else None
        nm = focused.get("name") if isinstance(focused, dict) and focused.get("name") else None
        if prefer_kn:
            return (
                f"{nm or 'ಈ ಐಟಂ'} ಬಗ್ಗೆ ನಿಖರವಾದ ಅಡುಗೆಮನೆ ಪದಾರ್ಥಗಳು, ಪೋಷಕಾಂಶಗಳು ಅಥವಾ ಅಲರ್ಜಿ ಮಾಹಿತಿಯನ್ನು ದಯವಿಟ್ಟು ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯೊಂದಿಗೆ ಖಚಿತಪಡಿಸಿ."
            )
        return (
            f"For {nm or 'this dish'}, our menu provides general culinary reference only and does not verify nutrition, "
            "custom preparation swaps, or allergen-free status—please confirm with our counter staff."
        )

    if ev_flags.get("has_unknown_attributes") and ev_flags.get("absence_proven") is False:
        if prefer_kn:
            return "ಈ ಗುಣಲಕ್ಷಣದ ಬಗ್ಗೆ ಮೆನು ದಾಖಲೆಗಳಲ್ಲಿ ಸಂಪೂರ್ಣ ಮಾಹಿತಿ ಇಲ್ಲದಿರುವುದರಿಂದ, ದಯವಿಟ್ಟು ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯೊಂದಿಗೆ ಖಚಿತಪಡಿಸಿ."
        return "Our catalogue does not have complete verified records for that requirement, so I can't guarantee it—please confirm with our counter staff."
    clar_payload = (
        decision.clarification
        if decision is not None and isinstance(decision.clarification, dict)
        else exec_ctx.response_data_extras.get("clarification")
    )
    if (
        (decision is not None and decision.decision_type == "clarify") or exec_ctx.last_intent == "clarify_item"
    ) and isinstance(clar_payload, dict) and clar_payload.get("question"):
        return str(clar_payload["question"])
    has_committed_pos_op = bool(
        exec_ctx.cart_mutated_in_turn
        and any(
            isinstance(op, dict)
            and op.get("state") == "completed"
            and int(op.get("applied_count") or 0) > 0
            for op in (getattr(exec_ctx, "pos_operations", None) or [])
        )
    )
    added_committed: List[str] = []
    if has_committed_pos_op:
        for act in (getattr(exec_ctx, "ui_actions", None) or []):
            if isinstance(act, dict) and act.get("type") == "add_to_cart":
                pl = act.get("payload") or {}
                nm = str(pl.get("name") or pl.get("id") or "").strip()
                qty = int(pl.get("quantity") or 1)
                if nm:
                    added_committed.append(
                        f"{_qty_word_en(qty, capitalize=(len(added_committed) == 0))} {_pluralize_item_en(nm, qty)}"
                    )
    uncommitted_failed: List[str] = []
    for rnd in (getattr(exec_ctx, "round_tool_outcomes", None) or []):
        for o in rnd:
            res_obj = o.get("result")
            if not isinstance(res_obj, dict):
                continue
            for nf in (res_obj.get("not_found") or []):
                if isinstance(nf, str) and nf.strip() and nf.strip() not in uncommitted_failed:
                    uncommitted_failed.append(nf.strip())
            for uv in (res_obj.get("unavailable") or []):
                q_u = str(uv.get("query") or "").strip() if isinstance(uv, dict) else ""
                if q_u and q_u not in uncommitted_failed:
                    uncommitted_failed.append(q_u)
            for rj in (res_obj.get("rejected") or []):
                q_r = str((rj.get("name") or rj.get("query") or "")).strip() if isinstance(rj, dict) else ""
                if q_r and q_r not in uncommitted_failed:
                    uncommitted_failed.append(q_r)

    if prefer_kn:
        if has_committed_pos_op:
            if uncommitted_failed:
                return (
                    f"ಕಾರ್ಟ್ ನವೀಕರಿಸಲಾಗಿದೆ ({cnt} ಐಟಂಗಳು, ಒಟ್ಟು ₹{tot:.0f}). "
                    f"{', '.join(uncommitted_failed[:3])} ಲಭ್ಯವಿಲ್ಲದ ಕಾರಣ ಸೇರಿಸಲಾಗಿಲ್ಲ."
                )
            return f"ನಿಮ್ಮ ಕಾರ್ಟ್ ನವೀಕರಿಸಲಾಗಿದೆ. ಸದ್ಯ {cnt} ಐಟಂಗಳು ಇವೆ, ಒಟ್ಟು ಮೊತ್ತ ₹{tot:.0f}."
        if uncommitted_failed:
            return f"{', '.join(uncommitted_failed[:3])} ಮೆನುವಿನಲ್ಲಿ ಲಭ್ಯವಿಲ್ಲದ ಕಾರಣ ಕಾರ್ಟ್‌ಗೆ ಸೇರಿಸಲಾಗಿಲ್ಲ."
        if (decision and decision.target_screen == "cart") or exec_ctx.target_screen == "cart":
            return f"ನಿಮ್ಮ ಕಾರ್ಟ್‌ನಲ್ಲಿ {cnt} ಐಟಂಗಳು ಇವೆ, ಒಟ್ಟು ₹{tot:.0f}."
        if decision and decision.decision_type == "navigate":
            return "ನಿಮ್ಮ ಆಯ್ಕೆಯ ವಿಭಾಗವನ್ನು ಪರದೆಯ ಮೇಲೆ ತೋರಿಸುತ್ತಿದ್ದೇನೆ."
        return "ದಯವಿಟ್ಟು ಮೆನು ನೋಡಲು ಟಚ್ ಸ್ಕ್ರೀನ್ ಬಳಸಿ ಅಥವಾ ಇನ್ನೊಂದು ಆಯ್ಕೆಯನ್ನು ಕೇಳಿ."
    if has_committed_pos_op:
        if added_committed and uncommitted_failed:
            return (
                f"{_join_natural_list(added_committed, prefer_kn=False)} added. "
                f"{', '.join(uncommitted_failed[:3])} not available and was not added."
            )
        if added_committed:
            return f"{_join_natural_list(added_committed, prefer_kn=False)} added. What else do you need?"
        return f"Your cart has been updated: {cnt} item(s), cart total ₹{tot:.0f}."
    if uncommitted_failed:
        return f"Sorry, {', '.join(uncommitted_failed[:3])} couldn't be added as it is not available on our menu."
    if (decision and decision.target_screen == "cart") or exec_ctx.target_screen == "cart":
        return f"Showing your cart with {cnt} item(s), total ₹{tot:.0f}."
    if decision and decision.decision_type == "navigate":
        return "Here are the requested menu options on your screen."
    if decision and not decision.allowed_facts.get("has_tool_provenance", True):
        return "I couldn't verify that order or menu request—please try again or tap an item on screen."
    return "Which menu category or dish would you like to explore?"


_EN_NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
}

_KN_NUMBER_WORDS = {
    1: "ಒಂದು",
    2: "ಎರಡು",
    3: "ಮೂರು",
    4: "ನಾಲ್ಕು",
    5: "ಐದು",
    6: "ಆರು",
    7: "ಏಳು",
    8: "ಎಂಟು",
    9: "ಒಂಬತ್ತು",
    10: "ಹತ್ತು",
}


def _qty_word_en(qty: int, *, capitalize: bool = False) -> str:
    word = _EN_NUMBER_WORDS.get(qty, str(qty))
    return word.capitalize() if capitalize and word[:1].isalpha() else word


def _qty_word_kn(qty: int) -> str:
    return _KN_NUMBER_WORDS.get(qty, str(qty))


def _pluralize_item_en(name: str, qty: int) -> str:
    clean = str(name or "").strip()
    if qty <= 1 or not clean:
        return clean
    if clean.endswith((")", "s", "S")):
        return clean
    if clean.lower().endswith(("sh", "ch", "x", "z")):
        return f"{clean}es"
    return f"{clean}s"


def _pluralize_item_kn(name: str, qty: int) -> str:
    clean = str(name or "").strip()
    if qty <= 1 or not clean:
        return clean
    has_kn = any("\u0c80" <= ch <= "\u0cff" for ch in clean)
    if has_kn and not clean.endswith("ಗಳು"):
        return f"{clean}ಗಳು"
    return clean


def _join_natural_list(parts: List[str], *, prefer_kn: bool) -> str:
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    conj = " ಮತ್ತು " if prefer_kn else " and "
    if len(parts) == 2:
        return f"{parts[0]}{conj}{parts[1]}"
    return f"{', '.join(parts[:-1])}{conj if prefer_kn else ', and '}{parts[-1]}"


def _collect_committed_added_entries(exec_ctx: Any) -> List[Dict[str, Any]]:
    """Extracts deduplicated, POS-committed added item entries for this turn."""
    has_completed_pos = bool(
        getattr(exec_ctx, "cart_mutated_in_turn", False)
        and any(
            isinstance(op, dict)
            and op.get("state") == "completed"
            and int(op.get("applied_count") or 0) > 0
            for op in (getattr(exec_ctx, "pos_operations", None) or [])
        )
    )
    if not has_completed_pos:
        return []
    added_entries: List[Dict[str, Any]] = []
    added_by_key: Dict[Tuple[Optional[str], str], Dict[str, Any]] = {}
    all_items = getattr(exec_ctx, "all_items", None)
    for act in getattr(exec_ctx, "ui_actions", None) or []:
        if not isinstance(act, dict) or act.get("type") != "add_to_cart":
            continue
        pl = act.get("payload") or {}
        lbl = pl.get("name")
        iid = pl.get("id")
        cat_it = all_items.get(iid) if iid and isinstance(all_items, dict) else None
        if not lbl and isinstance(cat_it, dict):
            lbl = cat_it.get("name")
        if not lbl:
            lbl = str(iid) if iid else ""
        qty = pl.get("quantity")
        if not lbl or not qty:
            continue
        int_qty = max(1, int(qty))
        kn_label = (
            (cat_it.get("kannadaName") or cat_it.get("kannada_name"))
            if isinstance(cat_it, dict)
            else None
        ) or str(lbl)
        key = (iid, str(lbl))
        if key in added_by_key:
            added_by_key[key]["quantity"] += int_qty
        else:
            entry = {"id": iid, "name": str(lbl), "kn_name": str(kn_label), "quantity": int_qty}
            added_by_key[key] = entry
            added_entries.append(entry)
    return added_entries


def build_deterministic_cart_confirmation_prefix(
    exec_ctx: Any,
    *,
    prefer_kn: bool,
) -> Optional[str]:
    """
    Deterministically formats a concise confirmation sentence solely from
    completed POS `add_to_cart` operations in the current turn.
    Returns None if no committed addition exists.
    """
    added_entries = _collect_committed_added_entries(exec_ctx)
    if not added_entries:
        return None
    if prefer_kn:
        phrases = [
            f"{_qty_word_kn(e['quantity'])} {_pluralize_item_kn(e['kn_name'], e['quantity'])}"
            for e in added_entries
        ]
        return f"{_join_natural_list(phrases, prefer_kn=True)} ಕಾರ್ಟ್‌ಗೆ ಸೇರಿಸಲಾಗಿದೆ."
    phrases = [
        f"{_qty_word_en(e['quantity'], capitalize=False)} {_pluralize_item_en(e['name'], e['quantity'])}"
        for e in added_entries
    ]
    return f"I've added {_join_natural_list(phrases, prefer_kn=False)} to your cart."


def build_deterministic_unfulfilled_note(
    exec_ctx: Any,
    *,
    prefer_kn: bool,
) -> Optional[str]:
    """
    Deterministically summarizes structured `unavailable` and `not_found` items
    from the latest round's `find_and_order_items` tool result dicts without
    inventing alternatives.
    """
    rounds = getattr(exec_ctx, "round_tool_outcomes", None) or []
    if not rounds:
        return None
    unavail_names: List[str] = []
    not_found_names: List[str] = []
    for t in rounds[-1]:
        if t.get("name") != "find_and_order_items" or not t.get("ok"):
            continue
        res_obj = t.get("result")
        if not isinstance(res_obj, dict):
            continue
        for uv in res_obj.get("unavailable") or []:
            q_u = str(uv.get("query") or "").strip() if isinstance(uv, dict) else ""
            if q_u and q_u not in unavail_names:
                unavail_names.append(q_u)
        for nf in res_obj.get("not_found") or []:
            q_n = str(nf).strip() if isinstance(nf, str) else ""
            if q_n and q_n not in not_found_names:
                not_found_names.append(q_n)

    parts: List[str] = []
    if unavail_names:
        uv_txt = _join_natural_list(unavail_names[:3], prefer_kn=prefer_kn)
        if prefer_kn:
            parts.append(f"{uv_txt} ಸದ್ಯ ಲಭ್ಯವಿಲ್ಲದ ಕಾರಣ ಸೇರಿಸಲಾಗಿಲ್ಲ.")
        else:
            verb = "are" if len(unavail_names[:3]) > 1 else "is"
            parts.append(f"Sorry, {uv_txt} {verb} currently unavailable and was not added.")
    if not_found_names:
        nf_txt = _join_natural_list(not_found_names[:3], prefer_kn=prefer_kn)
        if prefer_kn:
            parts.append(f"{nf_txt} ನಮ್ಮ ಮೆನುವಿನಲ್ಲಿ ಇಲ್ಲದ ಕಾರಣ ಸೇರಿಸಲಾಗಿಲ್ಲ.")
        else:
            verb = "are" if len(not_found_names[:3]) > 1 else "is"
            parts.append(f"Sorry, {nf_txt} {verb} not available on our menu and was not added.")
    return " ".join(parts) if parts else None


def build_fast_post_tool_reply(
    *,
    exec_ctx: Any,
    memory: Any,
    prefer_kn: bool,
    starting_screen: Optional[str],
    starting_category: Optional[str],
    starting_section: Optional[str],
    verify_fn: Callable[[str, Any], Tuple[bool, str]],
) -> Optional[str]:
    """
    Deterministically formats a concise, verified cashier reply after Round 1+
    when PRASADAM_FAST_POST_TOOL_REPLY is enabled (default true) and backend tools
    already produced complete authoritative state without partial failures or knowledge queries.
    """
    raw_flag = os.getenv("PRASADAM_FAST_POST_TOOL_REPLY", "true").strip().lower()
    if raw_flag not in {"1", "true", "yes", "on"}:
        return None
    if not exec_ctx.round_tool_outcomes:
        return None
    last_round = exec_ctx.round_tool_outcomes[-1]
    if not last_round or any(not t.get("ok") for t in last_round):
        return None

    called_names = {t.get("name") for t in exec_ctx.tool_trace}
    if called_names & {"get_item_details", "get_restaurant_policy_or_order"}:
        return None
    if "get_cart_and_compare" in called_names:
        has_compare_or_budget = any(
            t.get("name") == "get_cart_and_compare"
            and ((t.get("args") or {}).get("compare_item_ids") or (t.get("args") or {}).get("budget") is not None)
            for t in last_round
        )
        if has_compare_or_budget:
            return None

    # Detect structured `find_and_order_items` partial outcomes (added + unavailable/not_found, zero ambiguity)
    # so we can confirm deterministically in 1 LLM call while leaving legacy summary-only mocks returning None.
    has_structured_order_unfulfilled = False
    for t in last_round:
        s = str(t.get("summary") or "")
        res_obj = t.get("result")
        is_struct_order = (
            t.get("name") == "find_and_order_items"
            and isinstance(res_obj, dict)
            and not res_obj.get("clarification")
            and not res_obj.get("rejected")
            and not res_obj.get("unfulfilled_notes")
            and not res_obj.get("update_notes")
            and not res_obj.get("unknown_candidates")
        )
        for marker in ("unavail=", "not_found=", "rejected="):
            if marker in s and f"{marker}0" not in s:
                if marker in ("unavail=", "not_found=") and is_struct_order:
                    has_structured_order_unfulfilled = True
                else:
                    return None
        if isinstance(res_obj, dict):
            if any(
                res_obj.get(k)
                for k in ("rejected", "unfulfilled_notes", "update_notes")
            ):
                return None
            if any(res_obj.get(k) for k in ("unavailable", "not_found")):
                if is_struct_order:
                    has_structured_order_unfulfilled = True
                else:
                    return None
            # Deterministic tri-state exclusion/unknown summary saves 8-18s Round 2 LLM generation
            if res_obj.get("resolution_status") in ("unverified_attribute", "confirmed_absent") or (
                isinstance(res_obj.get("evidence_summary"), dict)
                and res_obj["evidence_summary"].get("absence_proven") is False
            ):
                if not exec_ctx.cart_mutated_in_turn:
                    summary_txt = format_verified_outcome_summary(exec_ctx, prefer_kn=prefer_kn)
                    if summary_txt:
                        ok_s, _ = verify_fn(summary_txt, exec_ctx)
                        if ok_s:
                            return summary_txt
                return None
            if res_obj.get("unknown_candidates"):
                return None
        if "ambig=" in s and "ambig=0" not in s and exec_ctx.last_intent != "clarify_item":
            return None
        if "not_found" in s and t.get("name") == "browse_or_search_menu":
            return None
    if getattr(exec_ctx, "evidence_flags", None) and exec_ctx.evidence_flags.get("unverified_exclusion"):
        if not exec_ctx.cart_mutated_in_turn:
            summary_txt = format_verified_outcome_summary(exec_ctx, prefer_kn=prefer_kn)
            if summary_txt:
                ok_s, _ = verify_fn(summary_txt, exec_ctx)
                if ok_s:
                    return summary_txt
        return None

    cnt, tot = calculate_cart_totals(exec_ctx.cart)

    def _fmt_price(v: Any) -> str:
        fv = float(v or 0.0)
        return f"₹{int(round(fv))}" if fv.is_integer() else f"₹{fv:.2f}"

    def _collect_turn_added() -> List[str]:
        parts: List[str] = []
        for act in exec_ctx.ui_actions:
            if not isinstance(act, dict) or act.get("type") != "add_to_cart":
                continue
            pl = act.get("payload") or {}
            lbl = pl.get("name") or (exec_ctx.all_items.get(pl.get("id") or "") or {}).get("name")
            qty = pl.get("quantity")
            if lbl and qty:
                parts.append(f"{qty}x {lbl} ({_fmt_price(pl.get('price'))})")
        return parts

    cand: Optional[str] = None
    clar_payload = exec_ctx.response_data_extras.get("clarification")
    clar_opts = (clar_payload.get("options") if isinstance(clar_payload, dict) else None) or []

    if (exec_ctx.last_intent == "clarify_item" or getattr(exec_ctx, "_browse_selection_in_turn", False)) and clar_opts:
        if any(
            isinstance(a, dict) and a.get("type") in {"set_quantity", "remove_from_cart"}
            for a in exec_ctx.ui_actions
        ):
            return None
        sample = ", ".join(f"{o['name']} ({_fmt_price(o.get('price'))})" for o in clar_opts[:3] if o.get("name"))
        q = str(clar_payload.get("question") or "").strip()
        turn_added = _collect_turn_added()
        is_browse_sel = bool(isinstance(clar_payload, dict) and clar_payload.get("display_mode") == "browse_selection")
        # Hybrid mode: when committed additions and an active order clarification coexist,
        # let the caller attach the deterministic confirmation prefix and invoke the existing
        # LLM clarification pass solely for the unresolved ambiguous item(s).
        if not is_browse_sel and turn_added:
            return None
        if not is_browse_sel and has_structured_order_unfulfilled:
            return None
        if is_browse_sel:
            total_avail = int(clar_payload.get("total_matches") or len(clar_opts))
            more = f" and {total_avail - 3} more" if total_avail > 3 else ""
            has_var = int(clar_payload.get("optional_or_variable_count") or 0) > 0
            excl_ings = clar_payload.get("excluded_ingredients") or []
            if prefer_kn:
                var_kn = " (ಕೆಲವು ತಯಾರಿಕೆಗೆ ಅನುಗುಣವಾಗಿ ಬದಲಾಗಬಹುದು)" if has_var else ""
                excl_kn = (
                    f" ({', '.join(excl_ings)} ರಹಿತ ಮೆನು ದಾಖಲೆಯಂತೆ; ಅಲರ್ಜಿಗಾಗಿ ಕೌಂಟರ್‌ನಲ್ಲಿ ಖಚಿತಪಡಿಸಿ)"
                    if excl_ings
                    else ""
                )
                cand = f"ನಮ್ಮಲ್ಲಿ {sample} ಲಭ್ಯವಿದೆ{var_kn}{excl_kn}. ಯಾವುದು ಬೇಕು?"
            else:
                var_en = " (some vary by preparation)" if has_var else ""
                excl_en = (
                    f" (listed without {', '.join(excl_ings)}; please confirm with counter staff for allergies)"
                    if excl_ings
                    else ""
                )
                cand = f"We have {sample}{more}{var_en}{excl_en}. Which would you like?"
        elif prefer_kn:
            names_kn = [o["name"] for o in clar_opts[:3] if o.get("name")]
            opt_list_kn = ", ".join(names_kn)
            prefix = f"{', '.join(turn_added[:3])} ಸೇರಿಸಲಾಗಿದೆ. " if turn_added else ""
            cand = f"{prefix}ನಮ್ಮಲ್ಲಿ {opt_list_kn} ಲಭ್ಯವಿದೆ. ಯಾವುದು ಬೇಕು?"
        else:
            names_en = [o["name"] for o in clar_opts[:3] if o.get("name")]
            if len(names_en) >= 3:
                opt_list_en = f"{', '.join(names_en[:-1])}, and {names_en[-1]}"
            elif len(names_en) == 2:
                opt_list_en = f"{names_en[0]} and {names_en[1]}"
            else:
                opt_list_en = ", ".join(names_en)
            prefix = f"Added {', '.join(turn_added[:3])}. " if turn_added else ""
            cand = f"{prefix}We have {opt_list_en}. Which would you like?"

    elif exec_ctx.last_intent == "clear_cart_confirmation":
        if prefer_kn:
            cand = (
                f"ನಿಮ್ಮ ಕಾರ್ಟ್‌ನಲ್ಲಿ {cnt} ಐಟಂಗಳು ಇವೆ, ಒಟ್ಟು {_fmt_price(tot)}. ಕಾರ್ಟ್ ಖಾಲಿ ಮಾಡಲೇ?"
                if cnt > 0
                else "ನಿಮ್ಮ ಕಾರ್ಟ್ ಈಗಾಗಲೇ ಖಾಲಿಯಿದೆ."
            )
        else:
            cand = (
                f"Your cart has {cnt} item(s) totaling {_fmt_price(tot)}. Would you like me to clear it?"
                if cnt > 0
                else "Your cart is already empty."
            )

    elif "get_cart_and_compare" in called_names:
        if cnt == 0:
            cand = "ನಿಮ್ಮ ಕಾರ್ಟ್ ಸದ್ಯ ಖಾಲಿಯಿದೆ." if prefer_kn else "Your cart is currently empty."
        else:
            items_summary = ", ".join(
                f"{int(c.get('quantity') or 1)} {c.get('name')}"
                for c in (exec_ctx.cart or [])[:4]
                if isinstance(c, dict) and c.get("name")
            )
            more_cnt = max(0, len(exec_ctx.cart or []) - 4)
            if prefer_kn:
                extra = f" ಮತ್ತು ಇನ್ನಷ್ಟು {more_cnt}" if more_cnt else ""
                cand = f"ನಿಮ್ಮ ಕಾರ್ಟ್‌ನಲ್ಲಿ {items_summary}{extra} ಇದೆ, ಒಟ್ಟು {_fmt_price(tot)}."
            else:
                extra = f", and {more_cnt} more" if more_cnt else ""
                cand = f"Your cart has {items_summary}{extra} for a total of {_fmt_price(tot)}."

    elif exec_ctx.last_intent == "checkout" and exec_ctx.target_screen == "cart" and cnt > 0:
        if prefer_kn:
            cand = f"ನಿಮ್ಮ ಕಾರ್ಟ್‌ನಲ್ಲಿ {cnt} ಐಟಂಗಳು ಇವೆ, ಒಟ್ಟು {_fmt_price(tot)}. ದಯವಿಟ್ಟು ಸಾರಾಂಶವನ್ನು ಪರಿಶೀಲಿಸಿ, ಖಚಿತಪಡಿಸಿದ ನಂತರ ಯಾವ ಪಾವತಿ ವಿಧಾನ ಬೇಕು ಎಂದು ತಿಳಿಸಿ (ನಗದು, ಕಾರ್ಡ್ ಅಥವಾ ಯುಪಿಐ)."
        else:
            cand = f"Your cart has {cnt} item(s), totaling {_fmt_price(tot)}. Please check the summary. Once you're happy with it, which payment method would you prefer?"

    elif exec_ctx.last_intent == "checkout_confirmed" and cnt > 0:
        if prefer_kn:
            cand = f"ಧನ್ಯವಾದಗಳು! ಒಟ್ಟು {_fmt_price(tot)}. ನೀವು ನಗದು, ಕಾರ್ಡ್ ಅಥವಾ ಯುಪಿಐ ಮೂಲಕ ಪಾವತಿಸಲು ಬಯಸುತ್ತೀರಾ?"
        else:
            cand = f"Great! Your total is {_fmt_price(tot)}. Which payment method would you prefer — Cash, Card, or UPI?"

    elif exec_ctx.last_intent == "select_payment" and cnt > 0:
        pm_code = exec_ctx.response_data_extras.get("selected_payment_method")
        pm_labels_en = {"demo_cash": "Cash (Pay at Counter)", "demo_card": "Card", "demo_upi": "UPI"}
        pm_labels_kn = {"demo_cash": "ನಗದು (ಕೌಂಟರ್‌ನಲ್ಲಿ ಪಾವತಿ)", "demo_card": "ಕಾರ್ಡ್", "demo_upi": "ಯುಪಿಐ"}
        if prefer_kn:
            lbl = pm_labels_kn.get(pm_code, "ಪಾವತಿ ವಿಧಾನ")
            cand = f"{lbl} ಆಯ್ಕೆ ಮಾಡಲಾಗಿದೆ, ಒಟ್ಟು {_fmt_price(tot)}. ದಯವಿಟ್ಟು ಆರ್ಡರ್ ಪೂರ್ಣಗೊಳಿಸಿ."
        else:
            lbl = pm_labels_en.get(pm_code, "your payment method")
            cand = f"I've selected {lbl} for your order of {_fmt_price(tot)}. Please confirm to complete your order."

    elif has_structured_order_unfulfilled and not memory.get_clarification_state():
        confirm_prefix = build_deterministic_cart_confirmation_prefix(exec_ctx, prefer_kn=prefer_kn)
        unfulfilled_note = build_deterministic_unfulfilled_note(exec_ctx, prefer_kn=prefer_kn)
        if confirm_prefix and unfulfilled_note:
            cand = f"{confirm_prefix} {unfulfilled_note}"
        elif unfulfilled_note:
            cand = unfulfilled_note
        elif confirm_prefix:
            cand = confirm_prefix

    elif (
        exec_ctx.cart_mutated_in_turn
        and not memory.get_clarification_state()
        and any(
            isinstance(op, dict) and op.get("state") == "completed" and int(op.get("applied_count") or 0) > 0
            for op in (getattr(exec_ctx, "pos_operations", None) or [])
        )
    ):
        def _resolve_item_label(pl: Dict[str, Any]) -> Optional[str]:
            lbl = pl.get("name")
            if lbl:
                return str(lbl)
            iid = pl.get("id")
            if iid and isinstance(exec_ctx.all_items, dict):
                cat_it = exec_ctx.all_items.get(iid)
                if isinstance(cat_it, dict) and cat_it.get("name"):
                    return str(cat_it["name"])
            return str(iid) if iid else None

        added_entries: List[Dict[str, Any]] = []
        added_by_key: Dict[Tuple[Optional[str], str], Dict[str, Any]] = {}
        added_parts: List[str] = []
        removed_names: List[str] = []
        updated_parts: List[str] = []
        for act in exec_ctx.ui_actions:
            atype = act.get("type")
            pl = act.get("payload") or {}
            label = _resolve_item_label(pl)
            if not label:
                continue
            if atype == "add_to_cart":
                qty = pl.get("quantity")
                if qty:
                    int_qty = max(1, int(qty))
                    iid = pl.get("id")
                    cat_it = exec_ctx.all_items.get(iid) if iid and isinstance(exec_ctx.all_items, dict) else None
                    kn_label = (
                        (cat_it.get("kannadaName") or cat_it.get("kannada_name"))
                        if isinstance(cat_it, dict)
                        else None
                    ) or label
                    key = (iid, label)
                    if key in added_by_key:
                        added_by_key[key]["quantity"] += int_qty
                    else:
                        entry = {"id": iid, "name": label, "kn_name": str(kn_label), "quantity": int_qty}
                        added_by_key[key] = entry
                        added_entries.append(entry)
                    added_parts.append(f"{int_qty}x {label} ({_fmt_price(pl.get('price'))})")
            elif atype == "remove_from_cart":
                removed_names.append(label)
            elif atype == "set_quantity":
                qty = pl.get("quantity")
                if qty == 0:
                    removed_names.append(label)
                elif qty is not None:
                    updated_parts.append(f"{label} x{qty}")

        if removed_names and added_parts:
            rem_txt = ", ".join(removed_names[:3])
            add_txt = ", ".join(added_parts[:3])
            if prefer_kn:
                cand = f"{rem_txt} ಬದಲಿಗೆ {add_txt} ಸೇರಿಸಲಾಗಿದೆ. ಒಟ್ಟು ₹{_fmt_price(tot).lstrip('₹')} ({cnt} ಐಟಂ)."
            else:
                cand = f"Replaced {rem_txt} with {add_txt}. Cart total is {_fmt_price(tot)} ({cnt} item(s))."
        elif removed_names and not added_parts and not updated_parts:
            rem_txt = ", ".join(removed_names[:3])
            if prefer_kn:
                cand = f"{rem_txt} ತೆಗೆದುಹಾಕಲಾಗಿದೆ. ಒಟ್ಟು {_fmt_price(tot)} ({cnt} ಐಟಂ)."
            else:
                cand = f"Removed {rem_txt} from your cart. Cart total is {_fmt_price(tot)} ({cnt} item(s))."
        elif updated_parts and not added_parts and not removed_names:
            upd_txt = ", ".join(updated_parts[:3])
            if prefer_kn:
                cand = f"ನಿಮ್ಮ ಕಾರ್ಟ್‌ನಲ್ಲಿ {upd_txt} ಇದೆ. ಒಟ್ಟು {_fmt_price(tot)} ({cnt} ಐಟಂ)."
            else:
                cand = f"Updated your cart ({upd_txt}). Total is {_fmt_price(tot)} ({cnt} item(s))."
        elif added_entries:
            if prefer_kn:
                phrases = [
                    f"{_qty_word_kn(e['quantity'])} {_pluralize_item_kn(e['kn_name'], e['quantity'])}"
                    for e in added_entries
                ]
                items_txt = _join_natural_list(phrases, prefer_kn=True)
                cand = f"{items_txt} ಸೇರಿಸಲಾಗಿದೆ. ಇನ್ನೇನು ಬೇಕು?"
            else:
                phrases = [
                    f"{_qty_word_en(e['quantity'], capitalize=(idx == 0))} {_pluralize_item_en(e['name'], e['quantity'])}"
                    for idx, e in enumerate(added_entries)
                ]
                items_txt = _join_natural_list(phrases, prefer_kn=False)
                cand = f"{items_txt} added. What else do you need?"
        else:
            if prefer_kn:
                cand = f"ಕಾರ್ಟ್ ನವೀಕರಿಸಲಾಗಿದೆ ({cnt} ಐಟಂ). ಒಟ್ಟು {_fmt_price(tot)}."
            else:
                cand = f"Updated your cart ({cnt} item(s)). Total is {_fmt_price(tot)}."

    elif "browse_or_search_menu" in called_names or exec_ctx.last_intent in {
        "show_section", "show_categories", "show_category", "show_subcategories", "show_previous",
        "menu_query", "view_cart", "show_home", "show_product", "navigate", "navigation", "go_back", "product_details",
    }:
        browse_fast = os.getenv("PRASADAM_FAST_BROWSE_REPLY", "true").strip().lower() in {"1", "true", "yes", "on"}
        if not browse_fast:
            return None
        if (
            len(getattr(exec_ctx, "round_tool_outcomes", []) or []) == 1
            and any(
                t.get("name") == "browse_or_search_menu"
                and (t.get("result") or {}).get("resolution_status") == "full_menu_browse"
                for t in last_round
            )
            and "navigate_kiosk" not in called_names
        ):
            return None
        exec_ctx.maybe_apply_browse_fallback_navigation(
            starting_screen=starting_screen,
            starting_category=starting_category,
            starting_section=starting_section,
        )
        for t in last_round:
            if t.get("name") == "browse_or_search_menu":
                b_mode = (t.get("args") or {}).get("mode", "order")
                r_status = (t.get("result") or {}).get("resolution_status")
                if b_mode == "order" and r_status in {"unambiguous", "ambiguous", "pack_ambiguity"} and not exec_ctx.ui_mutated_in_turn:
                    return None
        if exec_ctx.has_unresolved_browse_navigation(
            starting_screen=starting_screen,
            starting_category=starting_category,
            starting_section=starting_section,
        ):
            return None
        if exec_ctx.target_screen == "subcategories":
            opts = []
        elif exec_ctx.target_screen == "menu_items" and not clar_opts:
            # Products are already displayed on the MenuItems grid; avoid reading the list aloud
            opts = []
        else:
            opts = clar_opts or list(exec_ctx.last_browse_options or exec_ctx.response_data_extras.get("options") or [])
        if opts:
            top = ", ".join(f"{o['name']} ({_fmt_price(o.get('price'))})" for o in opts[:3] if o.get("name"))
            more = f" and {len(opts) - 3} more" if len(opts) > 3 else ""
            if prefer_kn:
                cand = f"ನಮ್ಮಲ್ಲಿ {top} ಲಭ್ಯವಿದೆ. ಯಾವುದು ಬೇಕು?"
            else:
                cand = f"We have {top}{more}. Which would you like?"
        elif exec_ctx.target_screen == "cart":
            cand = (
                f"ನಿಮ್ಮ ಕಾರ್ಟ್‌ನಲ್ಲಿ {cnt} ಐಟಂ ಇದೆ, ಒಟ್ಟು {_fmt_price(tot)}."
                if prefer_kn
                else f"Your cart has {cnt} item(s), total {_fmt_price(tot)}."
            )
        elif exec_ctx.target_screen in {"categories", "home", "section", "category", "subcategories", "previous", "product", "menu_items"}:
            sec_id = getattr(exec_ctx, "target_section_id", None)
            cat_id = getattr(exec_ctx, "target_category_id", None)
            sec_info = (exec_ctx.section_meta or {}).get(sec_id or "", {}) if isinstance(exec_ctx.section_meta, dict) else {}
            cat_info = (exec_ctx.category_meta or {}).get(cat_id or "", {}) if isinstance(exec_ctx.category_meta, dict) else {}
            label = str(
                sec_info.get("kannada_name" if prefer_kn else "canonical_name")
                or cat_info.get("title_kannada" if prefer_kn else "title_english")
                or sec_id
                or cat_id
                or ""
            ).replace("_", " ").strip()
            if exec_ctx.target_screen == "categories":
                cand = (
                    "ಮೆನು ವಿಭಾಗಗಳನ್ನು ತೋರಿಸುತ್ತಿದ್ದೇನೆ. ಯಾವುದು ಬೇಕು?"
                    if prefer_kn
                    else "Here is our menu. Which category would you like?"
                )
            elif exec_ctx.target_screen == "home":
                cand = (
                    "ಮುಖ್ಯ ಪರದೆಗೆ ಬಂದಿದ್ದೇವೆ. ನಿಮಗೆ ಏನು ಬೇಕು?"
                    if prefer_kn
                    else "Here is our main menu. What can I get you?"
                )
            elif exec_ctx.target_screen == "previous":
                cand = (
                    "ಹಿಂದಿನ ಪರದೆಗೆ ಹಿಂತಿರುಗಿದ್ದೇವೆ."
                    if prefer_kn
                    else "Sure, I've gone back to the previous screen."
                )
            elif exec_ctx.target_screen == "subcategories" and label:
                sec_names = [
                    str(
                        ((exec_ctx.section_meta or {}).get(sid) or {}).get(
                            "kannada_name" if prefer_kn else "canonical_name"
                        )
                        or ""
                    ).strip()
                    for sid in (cat_info.get("sections") or [])
                ]
                sec_names = [n for n in sec_names if n]
                if sec_names:
                    sec_txt = ", ".join(sec_names)
                    cand = (
                        f"{label} ವಿಭಾಗದಲ್ಲಿ {sec_txt} ಲಭ್ಯವಿದೆ. ಯಾವುದು ಬೇಕು?"
                        if prefer_kn
                        else f"Here are our {label} sections: {sec_txt}. Which would you like?"
                    )
                else:
                    cand = (
                        f"{label} ಆಯ್ಕೆಗಳನ್ನು ತೋರಿಸುತ್ತಿದ್ದೇನೆ. ಯಾವುದು ಬೇಕು?"
                        if prefer_kn
                        else f"Here are our {label} options. Which would you like?"
                    )
            elif exec_ctx.target_screen == "menu_items":
                if prefer_kn:
                    if label:
                        cand = f"ಇಲ್ಲಿ ನಮ್ಮ {label} ಇವೆ. ನೋಡಿ ನಿಮಗೆ ಬೇಕಾದ್ದನ್ನು ಆಯ್ಕೆ ಮಾಡಿ!"
                    else:
                        cand = "ಇಲ್ಲಿ ಮೆನು ಐಟಂಗಳು ಇವೆ. ನೋಡಿ ನಿಮಗೆ ಬೇಕಾದ್ದನ್ನು ಆಯ್ಕೆ ಮಾಡಿ!"
                else:
                    _en_section_prompts = {
                        "hot_beverages": "Here are our drinks. Scroll through and choose what you'd like!",
                        "dose_special": "Here are our dosas. Take a look and choose what you'd like!",
                        "sweet_items": "Here are our desserts. Feel free to explore!",
                        "bajji_pakoda_snacks": "Here are our snacks. Scroll through and choose what you'd like!",
                        "south_indian_breakfast": "Here are our South Indian breakfast items. Take a look and choose what you'd like!",
                        "meals": "Here are our meals. Scroll through and choose what you'd like!",
                        "indian_breads_roti": "Here are our rotis. Scroll through and choose what you'd like!",
                    }
                    cand = _en_section_prompts.get(sec_id or "") or (
                        f"Here are our {label}. Scroll through and choose what you'd like!"
                        if label
                        else "Here is our menu. Scroll through and choose what you'd like!"
                    )
            elif label:
                cand = (
                    f"{label} ಆಯ್ಕೆಗಳನ್ನು ತೋರಿಸುತ್ತಿದ್ದೇನೆ. ಯಾವುದು ಬೇಕು?"
                    if prefer_kn
                    else f"Here are our {label} options. Which would you like?"
                )
            else:
                cand = (
                    "ಆಯ್ಕೆಗಳನ್ನು ಪರದೆಯ ಮೇಲೆ ತೋರಿಸುತ್ತಿದ್ದೇನೆ."
                    if prefer_kn
                    else "Here are the options on your screen."
                )

    if not cand:
        return None
    ok_facts, _ = verify_fn(cand, exec_ctx)
    return cand if ok_facts else None
