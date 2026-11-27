# Prasadam — Repository Agent Instructions

This file defines mandatory, repository-wide rules automatically loaded for agents working in the Prasadam repository.

## Mandatory Skill: LLM-Driven Semantic Understanding

**Canonical project skill:** [.agents/skills/llm-semantic-option-resolution/SKILL.md](.agents/skills/llm-semantic-option-resolution/SKILL.md)

**Before making changes to Prasadam's language understanding, intent recognition, conversational interpretation, menu recognition, or customization resolution, the coding agent MUST read `.agents/skills/llm-semantic-option-resolution/SKILL.md` in full and follow it.**

This architectural requirement applies across Prasadam's entire conversational and understanding stack — not only to a single customization component. Affected areas include, without limitation:

- Intent & utterance understanding (`backend/intent_classifier.py`, `backend/intent_schema.py`)
- Conversational orchestration, carryover, & context resolution (`backend/conversation_service.py`, `backend/conversation_memory.py`)
- Transliteration / multilingual & colloquial understanding (`backend/kannada_transliteration.py`)
- Menu, category, ingredient, & item resolution (`backend/menu_knowledge.py`, catalog schemas)
- Cashier response generation inputs & context (`backend/cashier_response_generator.py`, `backend/api.py`)
- Voice transcript and frontend/touch option interpretation workflows

### Non-Negotiable Prohibitions

When working on any customer-language interpretation, conversational flow, menu lookup, or option resolution task, the agent **MUST NOT**:

1. **Add more dictionaries** to recognize customer expressions.
2. **Create synonym, phrase, transliteration, or alias collections** as substitutes for semantic understanding.
3. **Introduce regex-based natural-language interpretation.**
4. **Bypass the LLM with expanding keyword rules.**
5. **Ignore `.agents/skills/llm-semantic-option-resolution/SKILL.md`** when working on any related feature.

### Architectural Summary (Authoritative Details in the Skill)

- **LLM-First Semantic Extraction:** The LLM must understand customer intent, menu references, quantities, and customizations directly from the raw utterance, conversation history, and authoritative catalog/option schemas — across English, Kannada, Hinglish/Kanglish, and mixed speech.
- **Deterministic Backend Validation & Execution:** Every LLM-extracted item, option group, and option choice must be validated deterministically against the backend authoritative catalog before mutating cart/order state. Invalid or ambiguous selections must trigger natural clarification, never silent guessing.
- **Pricing & State Isolation:** Pricing, totals, and cart/order mutations remain strictly deterministic in the backend; never rely on LLM-calculated prices or let the LLM directly mutate cart state.
- **No Unbounded Prompt/Heuristic Drift:** Read the full skill document (`.agents/skills/llm-semantic-option-resolution/SKILL.md`) for complete architecture flows, validation rules, error-handling behavior, testing strategy, and anti-patterns before designing or editing NLU/conversational code.
