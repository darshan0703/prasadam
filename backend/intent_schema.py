"""
Prasadam Intent & Action Schemas
Defines structured semantic understanding contracts for Stage A with full
backward compatibility for existing OrderIntent consumers.
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


VALID_DETECTED_LANGUAGES = {"en", "kn", "mixed_kn_en", "unknown"}

VALID_PRAGMATIC_REGISTERS = {
    "informational",
    "exploratory",
    "craving",
    "direct_request",
    "correction",
    "direct_query",
    "uncertain",
    "comparison",
    "complaint",
    "repeat_ask",
    "casual_chat",
    "transactional",
}

_LANGUAGE_MAP = {
    "en": "en",
    "english": "en",
    "kn": "kn",
    "kannada": "kn",
    "mixed_kn_en": "mixed_kn_en",
    "mixed": "mixed_kn_en",
    "kanglish": "mixed_kn_en",
    "unknown": "unknown",
}


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "1", "yes", "y"}:
            return True
        if low in {"false", "0", "no", "n", "", "none", "null"}:
            return False
    return default


def _coerce_int(val: Any, default: int = 1, minimum: int = 1, maximum: int = 99) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        parsed = int(float(val))
    except (TypeError, ValueError):
        return default
    if parsed < minimum:
        return default
    return min(parsed, maximum)


def _coerce_optional_int(val: Any, minimum: int = 1) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = int(float(val))
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= minimum else None


def _coerce_confidence(val: Any, default: float = 1.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, f))


def _normalize_optional_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"none", "null", "n/a", "na"}:
        return None
    return s


class SemanticCustomizationRef(BaseModel):
    """
    Extensible placeholder schema for future item customization option selections
    (e.g., spice level, oil/ghee, size, add-ons). Not executed in Phase 1.
    """

    model_config = ConfigDict(extra="ignore")

    group_id: Optional[str] = None
    option_id: Optional[str] = None
    raw_value: Optional[str] = None

    @field_validator("group_id", "option_id", "raw_value", mode="before")
    @classmethod
    def _clean_str(cls, v: Any) -> Optional[str]:
        return _normalize_optional_str(v)


class SemanticOperation(BaseModel):
    """
    Represents a single atomic semantic operation extracted by Stage A.
    Supports multi-item requests, removals, replacements, quantity updates,
    navigation, inquiries, and contextual references to displayed options.
    """

    model_config = ConfigDict(extra="ignore")

    operation: str = "unknown"
    target_type: Optional[str] = None  # "category", "subcategory", "item", "cart", "option_ref", "none"
    target_id: Optional[str] = None    # Canonical category_id, section_id, or item_id
    category_id: Optional[str] = None
    section_id: Optional[str] = None
    item_id: Optional[str] = None
    item_name: Optional[str] = None
    quantity: int = 1
    replace_target_id: Optional[str] = None
    replace_with_id: Optional[str] = None
    context_reference: Optional[str] = None  # "displayed_option", "last_mentioned", "last_added", "cheapest", etc.
    displayed_option_index: Optional[int] = None  # 1-based position into previously displayed options
    resolved_from_context: bool = False
    confidence: float = 1.0
    customizations: List[SemanticCustomizationRef] = Field(default_factory=list)
    notes: Optional[str] = None

    @field_validator("operation", mode="before")
    @classmethod
    def _clean_operation(cls, v: Any) -> str:
        s = _normalize_optional_str(v)
        return s.lower() if s else "unknown"

    @field_validator(
        "target_type", "target_id", "category_id", "section_id", "item_id",
        "item_name", "replace_target_id", "replace_with_id", "context_reference", "notes",
        mode="before",
    )
    @classmethod
    def _clean_optional_fields(cls, v: Any) -> Optional[str]:
        return _normalize_optional_str(v)

    @field_validator("quantity", mode="before")
    @classmethod
    def _clean_quantity(cls, v: Any) -> int:
        # Allow 0 on set_quantity-style operations; negative/invalid fall back to 1
        if v is None or isinstance(v, bool):
            return 1
        try:
            parsed = int(float(v))
        except (TypeError, ValueError):
            return 1
        if parsed < 0:
            return 1
        return min(parsed, 99)

    @field_validator("displayed_option_index", mode="before")
    @classmethod
    def _clean_opt_idx(cls, v: Any) -> Optional[int]:
        return _coerce_optional_int(v, minimum=1)

    @field_validator("resolved_from_context", mode="before")
    @classmethod
    def _clean_bool(cls, v: Any) -> bool:
        return _coerce_bool(v, False)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clean_conf(cls, v: Any) -> float:
        return _coerce_confidence(v, 1.0)

    @field_validator("customizations", mode="before")
    @classmethod
    def _clean_customizations(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        return [item for item in v if isinstance(item, (dict, SemanticCustomizationRef))]


class UnsupportedRequest(BaseModel):
    """Represents a customer request for an off-menu, non-vegetarian, or unsupported item."""

    model_config = ConfigDict(extra="ignore")

    requested_text: str = ""
    reason: Optional[str] = None
    suggested_section_id: Optional[str] = None
    suggested_item_ids: List[str] = Field(default_factory=list)

    @field_validator("requested_text", mode="before")
    @classmethod
    def _clean_req_text(cls, v: Any) -> str:
        return _normalize_optional_str(v) or ""

    @field_validator("reason", "suggested_section_id", mode="before")
    @classmethod
    def _clean_opt_str(cls, v: Any) -> Optional[str]:
        return _normalize_optional_str(v)

    @field_validator("suggested_item_ids", mode="before")
    @classmethod
    def _clean_id_list(cls, v: Any) -> List[str]:
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
        if isinstance(v, list):
            return [str(s).strip() for s in v if _normalize_optional_str(s)]
        return []


class OrderIntent(BaseModel):
    """
    Structured semantic interpretation of a customer request returned by Stage A.
    Grounded in canonical category, subcategory/section, and menu item IDs.
    Preserves all legacy top-level fields while supporting rich multi-operation semantics.
    """

    model_config = ConfigDict(extra="ignore")

    action: str = "unknown"
    # Supported canonical actions:
    # "show_category", "show_subcategory", "show_section",
    # "ask_about_menu", "search_menu_item", "show_product", "product_details",
    # "add_to_cart", "remove_from_cart", "replace_item", "modify_order", "set_quantity", "clear_cart",
    # "navigate_back", "go_back", "navigate_home", "view_cart", "checkout",
    # "clarify", "clarify_item", "greeting", "cancel",
    # "beverage_inquiry", "pairing_recommendation", "recommend_light", "recommendation",
    # "general_food_inquiry", "dosa_varieties", "budget_filter", "dietary_query",
    # "allergen_query", "price_comparison", "unsupported_item", "finish_order", "other", "unknown"

    intent_type: str = "inquiry"       # "action", "inquiry", "correction", "clarification", "chit_chat"
    target_type: Optional[str] = None  # "category", "subcategory", "item", "cart", "option_ref", "none"
    target_id: Optional[str] = None    # Canonical ID (e.g. "south_indian_favourites", "dose_special", "ghee_roast_masala_dosa")
    category: Optional[str] = None     # Canonical category ID (populated when targeting a category)
    section_id: Optional[str] = None   # Canonical section ID
    item_name: Optional[str] = None    # Customer-specified or resolved item name
    quantity: int = 1
    language: str = "en"               # "kn" (Kannada) or "en" (English)
    detected_language: str = "en"      # "en", "kn", "mixed_kn_en", "unknown"
    confidence: float = 1.0
    clarification_required: bool = False
    clarification_question: Optional[str] = None
    candidate_item_ids: List[str] = Field(default_factory=list)
    resolved_from_context: bool = False
    pragmatic_register: str = "direct_query"
    discourse_relation: str = "new_topic"
    attribute_filter: Optional[str] = None
    budget_max: Optional[float] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)

    # Structured multi-operation & semantic Phase 1 extensions
    operations: List[SemanticOperation] = Field(default_factory=list)
    is_correction: bool = False
    context_reference: Optional[str] = None
    unsupported_requests: List[UnsupportedRequest] = Field(default_factory=list)
    customizations: List[SemanticCustomizationRef] = Field(default_factory=list)
    schema_version: str = "2.0"

    response_text: Optional[str] = None
    response_kn: Optional[str] = None
    response_en: Optional[str] = None
    raw_response: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("action", mode="before")
    @classmethod
    def _clean_action(cls, v: Any) -> str:
        s = _normalize_optional_str(v)
        return s.lower() if s else "unknown"

    @field_validator("intent_type", mode="before")
    @classmethod
    def _clean_intent_type(cls, v: Any) -> str:
        s = _normalize_optional_str(v)
        return s.lower() if s else "inquiry"

    @field_validator(
        "target_type", "target_id", "category", "section_id", "item_name",
        "clarification_question", "attribute_filter", "context_reference",
        "response_text", "response_kn", "response_en", "raw_response",
        mode="before",
    )
    @classmethod
    def _clean_opt_strings(cls, v: Any) -> Optional[str]:
        return _normalize_optional_str(v)

    @field_validator("quantity", mode="before")
    @classmethod
    def _clean_quantity(cls, v: Any) -> int:
        return _coerce_int(v, default=1, minimum=1, maximum=99)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clean_confidence(cls, v: Any) -> float:
        return _coerce_confidence(v, default=1.0)

    @field_validator("clarification_required", "resolved_from_context", "is_correction", mode="before")
    @classmethod
    def _clean_bools(cls, v: Any) -> bool:
        return _coerce_bool(v, default=False)

    @field_validator("detected_language", mode="before")
    @classmethod
    def _clean_detected_language(cls, v: Any) -> str:
        s = _normalize_optional_str(v)
        if not s:
            return "en"
        low = s.lower()
        if low in _LANGUAGE_MAP:
            return _LANGUAGE_MAP[low]
        if "mixed" in low:
            return "mixed_kn_en"
        if "kn" in low or "kannada" in low:
            return "kn"
        if "en" in low or "english" in low:
            return "en"
        return "unknown"

    @field_validator("language", mode="before")
    @classmethod
    def _clean_language(cls, v: Any) -> str:
        s = _normalize_optional_str(v)
        if not s:
            return "en"
        low = s.lower()
        if "kn" in low or "kannada" in low or "mixed" in low:
            return "kn"
        return "en"

    @field_validator("pragmatic_register", mode="before")
    @classmethod
    def _clean_pragmatic_register(cls, v: Any) -> str:
        s = _normalize_optional_str(v)
        if not s:
            return "direct_query"
        low = s.lower().replace(" ", "_")
        return low

    @field_validator("discourse_relation", mode="before")
    @classmethod
    def _clean_discourse_relation(cls, v: Any) -> str:
        s = _normalize_optional_str(v)
        return s.lower().replace(" ", "_") if s else "new_topic"

    @field_validator("budget_max", mode="before")
    @classmethod
    def _clean_budget(cls, v: Any) -> Optional[float]:
        if v is None or isinstance(v, bool):
            return None
        try:
            f = float(v)
            return f if f > 0 else None
        except (TypeError, ValueError):
            return None

    @field_validator("candidate_item_ids", mode="before")
    @classmethod
    def _clean_candidates(cls, v: Any) -> List[str]:
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if _normalize_optional_str(s)]
        if isinstance(v, list):
            return [str(s).strip() for s in v if _normalize_optional_str(s)]
        return []

    @field_validator("parameters", "metadata", mode="before")
    @classmethod
    def _clean_dicts(cls, v: Any) -> Dict[str, Any]:
        return dict(v) if isinstance(v, dict) else {}

    @field_validator("operations", mode="before")
    @classmethod
    def _clean_operations(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        valid: List[Any] = []
        for item in v:
            if isinstance(item, (dict, SemanticOperation)):
                valid.append(item)
        return valid

    @field_validator("unsupported_requests", mode="before")
    @classmethod
    def _clean_unsupported(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        valid: List[Any] = []
        for item in v:
            if isinstance(item, (dict, UnsupportedRequest)):
                valid.append(item)
            elif isinstance(item, str) and item.strip():
                valid.append({"requested_text": item.strip()})
        return valid

    @field_validator("customizations", mode="before")
    @classmethod
    def _clean_customizations(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        return [item for item in v if isinstance(item, (dict, SemanticCustomizationRef))]

    @model_validator(mode="after")
    def _sync_operations_and_top_level(self) -> "OrderIntent":
        # Synchronize language from detected_language if language wasn't explicitly kn
        if self.detected_language in {"kn", "mixed_kn_en"} and self.language != "kn":
            self.language = "kn"

        # If operations list is provided and top-level action is unknown/unset, promote primary operation
        if self.operations:
            primary = self.operations[0]
            if self.action == "unknown" and primary.operation != "unknown":
                self.action = primary.operation
            if self.target_type is None and primary.target_type is not None:
                self.target_type = primary.target_type
            if self.target_id is None:
                self.target_id = primary.target_id or primary.item_id or primary.section_id or primary.category_id
            if self.category is None and primary.target_type == "category":
                self.category = primary.category_id or primary.target_id
            if self.section_id is None and (primary.section_id or primary.target_type == "subcategory"):
                self.section_id = primary.section_id or primary.target_id
            if self.item_name is None and primary.item_name:
                self.item_name = primary.item_name
            if self.quantity == 1 and primary.quantity > 1:
                self.quantity = primary.quantity
            if not self.resolved_from_context and primary.resolved_from_context:
                self.resolved_from_context = True
            if self.context_reference is None and primary.context_reference:
                self.context_reference = primary.context_reference
            if any(op.operation in {"replace_item", "set_quantity", "remove_from_cart"} for op in self.operations):
                if self.intent_type == "correction" or self.pragmatic_register == "correction":
                    self.is_correction = True

        # Ensure corrections flag aligns with intent_type/pragmatic_register
        if self.intent_type == "correction" or self.pragmatic_register == "correction":
            self.is_correction = True

        return self


def build_stage_a_json_schema_hint() -> Dict[str, Any]:
    """
    Returns a compact, provider-safe JSON schema descriptor for Stage A prompts.
    Avoids OpenAPI-incompatible $defs/anyOf constructs while describing the exact
    structured JSON contract expected from the LLM.
    """
    return {
        "action": "string (primary canonical action)",
        "intent_type": "action | inquiry | correction | clarification | chit_chat",
        "pragmatic_register": (
            "informational | exploratory | craving | direct_request | correction | "
            "direct_query | uncertain | comparison | complaint | repeat_ask | casual_chat | transactional"
        ),
        "discourse_relation": "new_topic | follow_up | repeat | correction | clarification_answer",
        "detected_language": "en | kn | mixed_kn_en",
        "is_correction": "boolean",
        "context_reference": "string or null (displayed_option | last_mentioned | last_added | cheapest | none)",
        "clarification_required": "boolean",
        "clarification_question": "string or null",
        "candidate_item_ids": ["canonical item_id or section_id strings when clarification_required=true"],
        "attribute_filter": "string or null (e.g. spicy, light, crispy, sweet, jain, budget)",
        "budget_max": "number or null",
        "confidence": "number between 0.0 and 1.0",
        "operations": [
            {
                "operation": "canonical action name",
                "target_type": "category | subcategory | item | cart | option_ref | none",
                "target_id": "canonical category_id, section_id, or item_id from context, or null",
                "category_id": "canonical category_id or null (only for category targets or reference)",
                "section_id": "canonical section_id or null",
                "item_id": "canonical item_id or null",
                "item_name": "raw dish phrase or null",
                "quantity": "integer >= 1 (or >= 0 for set_quantity)",
                "replace_target_id": "canonical item_id being replaced or null",
                "replace_with_id": "canonical replacement item_id or null",
                "context_reference": "displayed_option | last_mentioned | last_added | cheapest | null",
                "displayed_option_index": "1-based integer index into previously_displayed_options or null",
                "resolved_from_context": "boolean",
                "customizations": [{"group_id": "optional", "option_id": "optional", "raw_value": "optional"}],
            }
        ],
        "unsupported_requests": [
            {
                "requested_text": "string",
                "reason": "non_menu_item | non_vegetarian | out_of_scope",
                "suggested_section_id": "canonical section_id or null",
                "suggested_item_ids": ["canonical item_id"],
            }
        ],
    }
