# PRASADAM Interaction Recording, Evaluation & Fine-Tuning Pipeline

## 1. Architecture & Data Flow

```text
Customer (Touch / Voice)
  │
  ├─► POST /session/start ──► interaction_archive.record_session_start()
  ├─► POST /stt           ──► interaction_archive.record_event("stt_completed")
  ├─► POST /message(/stream)
  │     └─► PrasadamConversationEngine._execute_turn_pipeline()
  │           ├── customer_message + turn_start pos_snapshot + context_assembled
  │           ├── model_invocations (per round + synthesis pass)
  │           ├── tool_executions (validation outcome, raw/validated args, result, returned_to_model)
  │           ├── post_mutation pos_snapshots (authoritative cart_before / cart_after / total)
  │           └── assistant_responses + turn_end pos_snapshot + assistant_response event
  ├─► POST /tts           ──► update_assistant_response_delivery(tts_status, provider, voice, latency)
  ├─► POST /cart/*        ──► pos_state_snapshots (boundary="touch_cart")
  ├─► POST /order/complete──► pos_state_snapshots (boundary="checkout") + session_outcome("completed")
  └─► POST /session/end   ──► interaction_archive.record_session_outcome()
                                      │
                                      ▼
                     PostgreSQL Canonical Archive (003_interaction_archive.sql)
                                      │
                                      ▼  (read-only export + PII redaction)
                     backend/archive_dataset_exporter.py
                       ├── sft_train.jsonl / sft_val.jsonl / heldout_eval.jsonl
                       ├── failure_analysis.jsonl
                       ├── preference_pairs.jsonl
                       └── dataset_manifest.json + dataset_audit_report.json
```

The existing anonymous behaviour analytics system (`backend/behavior_events_store.py`, `customer_behavior_events`) and performance instrumentation (`backend/perf_instrumentation.py`) remain intact and operational.

---

## 2. Database Schema & Migrations

Migration: `backend/migrations/003_interaction_archive.sql` (applied automatically on startup/connection by both `InteractionArchiveStore` and `BehaviorEventStore`, recorded as version `3` in `schema_migrations`).

Tables:
- `interaction_sessions`: Session lifecycle, channel (`touch` / `voice` / `mixed`), language, provider/model, consent/eligibility, outcome, completeness status, capture failure count.
- `interaction_events`: Strictly ordered (`UNIQUE (session_id, sequence_number)`) event log with `turn_id`, `interaction_id`, `parent_event_id`, `source_component`, `payload`, `idempotency_key`.
- `model_invocations`: Exact `system_prompt`, `request_messages`, `available_tools`, `kiosk_context`, `generation_settings`, `raw_response` (sanitized), `parsed_response`, `parse_errors`, `retry_info`, token usage, duration, `finish_reason`.
- `tool_executions`: Per-tool-call `tool_call_id`, `tool_name`, `raw_arguments`, `model_arguments`, `validated_arguments`, `validation_outcome` (`valid`, `malformed_json`, `schema_rejected`, `disallowed_tool`, `budget_exceeded`, `unknown_tool`), `status` (`success`, `partial_success`, `failure`, `rejected`, `timeout`, `cancelled`, `skipped_duplicate`), `result`, `returned_to_model`, `returned_payload`.
- `pos_state_snapshots`: Authoritative backend cart/order snapshots at `turn_start`, `post_mutation`, `turn_end`, `checkout`, and `touch_cart`.
- `assistant_responses`: Generated text, language, `invocation_id`, `tool_execution_ids`, `delivered_to_frontend`, `tts_status`, `tts_provider`, `tts_voice`, `tts_latency_ms`, `interrupted`, `cancelled`.
- `archive_audit_log`: Audit trail for `inspect_session`, `export_dataset`, and `retention_purge`.

---

## 3. Event Types & Capture Points

| Boundary | File & Function | Event / Table | Authoritative |
|---|---|---|---|
| Session start | `backend/api.py::start_session` | `interaction_sessions`, `session_start` | Yes |
| STT complete | `backend/api.py::speech_to_text` | `stt_completed` | Yes |
| Customer message & context | `backend/conversation_service.py::_execute_turn_pipeline` | `customer_message`, `context_assembled`, `pos_state_snapshots(turn_start)` | Yes |
| LLM call (rounds & synthesis) | `backend/conversation_service.py::_execute_turn_pipeline` | `model_invocations`, `model_invocation` | Yes |
| Tool validation & execution | `backend/conversation_service.py::_execute_turn_pipeline` | `tool_executions`, `pos_state_snapshots(post_mutation)` | Yes |
| Final / outage response | `backend/conversation_service.py::_execute_turn_pipeline` | `assistant_responses`, `pos_state_snapshots(turn_end)`, `assistant_response` | Yes |
| Delivery / barge-in | `backend/conversation_service.py::mark_turn_response_*` | `assistant_responses` (`delivered_to_frontend`, `interrupted`) | Yes |
| Turn cancel / error | `backend/conversation_service.py::_process_message_inner` | `turn_cancelled`, `turn_error` | Yes |
| TTS synthesis | `backend/api.py::text_to_speech` | `assistant_responses` (`tts_status`, `tts_provider`, `tts_voice`, `tts_latency_ms`) | Yes |
| Touch cart & checkout | `backend/api.py::add_to_cart`, `clear_cart`, `update_cart_item`, `complete_order` | `pos_state_snapshots(touch_cart/checkout)`, `session_outcome` | Yes |
| Explicit session end | `backend/api.py::end_session_outcome` | `interaction_sessions` (`outcome`), `session_outcome` | Yes |

---

## 4. Privacy, Consent & Redaction (`backend/archive_privacy.py`)

- **Never stored**: `reasoning_content`, `reasoning`, `thinking`, `thought`, `<think>...</think>` blocks, API keys, Bearer tokens, DB URLs, passwords, raw audio bytes.
- **Consent gate**: Controlled by `PRASADAM_INTERACTION_RECORDING_ENABLED` (default `true`), `PRASADAM_RECORDING_CONSENT_REQUIRED` (default `false`), and `x-recording-consent` request header. When ineligible/opted-out, POS and conversation continue normally with transcript/model capture skipped.
- **Export-time PII redaction**: `redact_pii_text()` redacts phone numbers, email addresses, UPI IDs, and 13-19 digit card numbers before any dataset export.

---

## 5. Retention Policy & Unresolved Legal Decisions

- Retention is configurable via `PRASADAM_ARCHIVE_RETENTION_DAYS` (unset by default) and `InteractionArchiveStore.purge_expired_sessions()`.
- **Unresolved legal decision**: No fixed retention period is hardcoded. Final retention windows, customer notice wording, and consent defaults must be reviewed against applicable Indian law (including the Digital Personal Data Protection Act, 2023 and its notified commencement dates) before production rollout.

---

## 6. Failure Handling & Operational Visibility

- `InteractionArchiveStore` (`backend/interaction_archive.py`) writes asynchronously via a bounded queue (`maxsize=2048`) and bounded retry buffer (`maxlen=512`) on a single daemon thread.
- DB outages or write errors never throw into customer/POS endpoints; errors increment `failed_writes` / `dropped_events` / `capture_failures`.
- Note: An in-memory queue can lose buffered events on hard process crash (`SIGKILL`); such sessions remain marked `recording` / `incomplete` in `interaction_sessions`.
- **Health endpoint**: `GET /archive/status` (and `interaction_archive` block in `GET /behavior/status`) exposes aggregate metrics without raw transcripts.
- **Single-session inspection**: `GET /archive/session/{session_id}` (requires `PRASADAM_ADMIN_TOKEN` when set, or localhost in dev; logs access to `archive_audit_log`).

---

## 7. Dataset Export, Validation & Loss-Mask Verification

### Export & Validate Command
```bash
backend/venv/bin/python backend/archive_dataset_exporter.py \
  --output-dir exports/archive_export_v1
```
Pass `--include-test-sessions` only when exporting test-mode sessions for verification.

### Loss-Mask Verification (with Qwen3.5 Tokenizer)
`experiments/qwen35_4b_lora_sprint/train_lora_round.py` computes loss only on tokens after `apply_chat_template(msgs[:-1], tools=tools, add_generation_prompt=True, enable_thinking=False)`. Therefore, `archive_dataset_exporter.py` emits one prefix-terminated row per verified assistant decision (`msgs[-1]`), with dict-typed `tool_calls[].function.arguments`.

To verify token-level supervision using the installed MLX/Transformers environment:
```bash
experiments/qwen35_4b_lora_sprint/.venv/bin/python -c "
import json, sys; sys.path.insert(0, 'backend')
from pathlib import Path
from archive_dataset_exporter import verify_token_loss_mask
rows = [json.loads(l) for l in Path('exports/archive_export_v1/sft_train.jsonl').read_text().splitlines() if l.strip()]
print(json.dumps(verify_token_loss_mask(rows), indent=2))
"
```

### Raw Evidence vs. Curated Training Data
- **Raw evidence**: PostgreSQL tables (`interaction_sessions`, `interaction_events`, `model_invocations`, `tool_executions`, `pos_state_snapshots`, `assistant_responses`) are append/update-only operational records and are never overwritten with curated training targets.
- **Curated derived data**: JSONL files (`sft_train.jsonl`, `sft_val.jsonl`, `heldout_eval.jsonl`, `failure_analysis.jsonl`, `preference_pairs.jsonl`) carry `session_id`, `turn_id`, and `invocation_id` provenance back to the canonical archive.
