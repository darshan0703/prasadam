"""
PRASADAM Canonical Archive -> Dataset Export, Validation & Loss-Mask Verification Pipeline.

Reads ONLY from the canonical PostgreSQL interaction archive (never mutating raw records)
and produces reproducible, PII-redacted, session-split JSONL artefacts:
  - sft_train.jsonl
  - sft_val.jsonl
  - heldout_eval.jsonl
  - failure_analysis.jsonl
  - preference_pairs.jsonl (only where verified chosen/rejected pairs exist)
  - dataset_manifest.json & dataset_audit_report.json

Aligned with `experiments/qwen35_4b_lora_sprint/train_lora_round.py` and
`experiments/qwen35_4b_lora_sprint/prepare_sft_data.py`:
  - Each SFT row terminates at a single verified assistant decision (`msgs[-1]`),
    with full preceding multi-turn history, tool calls, and tool results in `msgs[:-1]`.
  - Tool-call arguments are normalized to dicts (required by Qwen3.5 chat_template.jinja).
  - Token-level loss-mask verification checks `full_ids[len(prompt_ids):]` directly.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import psycopg
except Exception:  # pragma: no cover
    psycopg = None  # type: ignore[assignment]

from archive_privacy import redact_pii_text, sanitize_for_storage
from behavior_events_store import resolve_postgres_dsn
from cashier_tools import (
    BrowseOrSearchMenuArgs,
    CheckoutControlArgs,
    FindAndOrderItemsArgs,
    GetCartAndCompareArgs,
    GetItemDetailsArgs,
    GetRestaurantPolicyOrOrderArgs,
    ModifyCartArgs,
    NavigateKioskArgs,
    ResolveClarificationArgs,
)
from interaction_archive import interaction_archive
from tool_schemas import TOOL_DECLARATIONS

EXPORTER_VERSION = "1.0.0"

SCHEMA_BY_NAME = {
    "browse_or_search_menu": BrowseOrSearchMenuArgs,
    "get_item_details": GetItemDetailsArgs,
    "get_cart_and_compare": GetCartAndCompareArgs,
    "get_restaurant_policy_or_order": GetRestaurantPolicyOrOrderArgs,
    "modify_cart": ModifyCartArgs,
    "navigate_kiosk": NavigateKioskArgs,
    "resolve_clarification": ResolveClarificationArgs,
    "checkout_control": CheckoutControlArgs,
    "find_and_order_items": FindAndOrderItemsArgs,
}
KNOWN_TOOL_NAMES = set(SCHEMA_BY_NAME.keys())

_DEFAULT_TOKENIZER_REL = ".lmstudio/models/lmstudio-community/Qwen3.5-4B-MLX-4bit"
_ADD_CLAIM_RE = re.compile(r"\b(?:added|i['’]ve added|put|included)\b", re.IGNORECASE)


def resolve_default_tokenizer_dir() -> Optional[Path]:
    env_dir = (os.getenv("PRASADAM_TOKENIZER_DIR") or "").strip()
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    home_dir = Path.home() / _DEFAULT_TOKENIZER_REL
    if home_dir.is_dir():
        return home_dir
    return None


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def _detect_language_bucket(text: Optional[str], explicit_lang: Optional[str] = None) -> str:
    if explicit_lang:
        low = explicit_lang.strip().lower()
        if low.startswith("kn"):
            return "kn"
        if low.startswith("en"):
            return "en"
    if text and any("\u0c80" <= ch <= "\u0cff" for ch in text):
        return "kn"
    return "en"


def _normalize_tool_definitions(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalizes tool schemas to OpenAI function-calling format expected by Qwen/MLX."""
    out: List[Dict[str, Any]] = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(copy.deepcopy(t))
        elif "name" in t:
            out.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            })
    return out


def _normalize_messages_for_export(
    system_prompt: Optional[str],
    request_messages: List[Dict[str, Any]],
    assistant_msg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Constructs clean OpenAI-style messages with dict tool_call arguments
    and PII redaction applied at the export boundary.
    """
    redactions: List[str] = []
    msgs: List[Dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})

    for m in request_messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        nm: Dict[str, Any] = {"role": role}
        raw_content = m.get("content")
        if raw_content is None:
            nm["content"] = ""
        elif role == "user":
            red_txt, cats = redact_pii_text(str(raw_content))
            redactions.extend(cats)
            nm["content"] = red_txt
        else:
            nm["content"] = str(sanitize_for_storage(raw_content, redact_pii=True))

        if role == "tool":
            if m.get("tool_call_id"):
                nm["tool_call_id"] = str(m["tool_call_id"])
            if m.get("name"):
                nm["name"] = str(m["name"])

        if m.get("tool_calls"):
            norm_tcs = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                if "function" in tc and isinstance(tc["function"], dict):
                    fn_name = str(tc["function"].get("name") or "")
                    fn_args = tc["function"].get("arguments")
                else:
                    fn_name = str(tc.get("name") or "")
                    fn_args = tc.get("arguments")
                if isinstance(fn_args, str):
                    try:
                        fn_args = json.loads(fn_args) if fn_args.strip() else {}
                    except Exception:
                        fn_args = {}
                if not isinstance(fn_args, dict):
                    fn_args = {}
                norm_tcs.append({
                    "id": str(tc.get("id") or f"call_{len(norm_tcs)}"),
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": sanitize_for_storage(fn_args, redact_pii=True),
                    },
                })
            if norm_tcs:
                nm["tool_calls"] = norm_tcs
        msgs.append(nm)

    # Append the target assistant message
    target = copy.deepcopy(assistant_msg)
    if target.get("content") is None:
        target["content"] = ""
    else:
        target["content"] = str(sanitize_for_storage(target["content"], redact_pii=True))
    msgs.append(target)
    return msgs, sorted(set(redactions))


def validate_sft_example(row: Dict[str, Any]) -> List[str]:
    """Strict structural + Pydantic schema validation for an exported SFT row."""
    errors: List[str] = []
    msgs = row.get("messages") or []
    tools = row.get("tools") or []
    if not isinstance(msgs, list) or len(msgs) < 2:
        return ["messages must contain at least 2 entries"]

    tool_names_available = {
        (t.get("function", {}).get("name") if "function" in t else t.get("name"))
        for t in tools
        if isinstance(t, dict)
    }

    open_tool_call_ids: Set[str] = set()
    for idx, m in enumerate(msgs):
        role = m.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            errors.append(f"msg[{idx}]: invalid role '{role}'")
            continue
        if role == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                tname = fn.get("name")
                targs = fn.get("arguments")
                tc_id = tc.get("id")
                if not tc_id:
                    errors.append(f"msg[{idx}]: missing tool_call id")
                else:
                    open_tool_call_ids.add(str(tc_id))
                if tname not in KNOWN_TOOL_NAMES:
                    errors.append(f"msg[{idx}]: unknown tool '{tname}'")
                    continue
                if tool_names_available and tname not in tool_names_available:
                    errors.append(f"msg[{idx}]: tool '{tname}' missing from available tools schema")
                if not isinstance(targs, dict):
                    errors.append(f"msg[{idx}]: tool '{tname}' arguments must be dict")
                    continue
                # Enforce strict Pydantic schema validation on the supervised target (msgs[-1]);
                # earlier history messages may contain a rejected call that the target is recovering from.
                if idx == len(msgs) - 1:
                    try:
                        SCHEMA_BY_NAME[tname].model_validate(targs)
                    except Exception as exc:
                        errors.append(f"msg[{idx}]: Pydantic validation failed for '{tname}': {exc}")
        elif role == "tool":
            tc_id = str(m.get("tool_call_id") or "")
            if not tc_id or tc_id not in open_tool_call_ids:
                errors.append(f"msg[{idx}]: tool message tool_call_id '{tc_id}' has no matching assistant tool_call")

    last = msgs[-1]
    if last.get("role") != "assistant":
        errors.append("last message must be role='assistant'")
    elif not last.get("tool_calls") and not str(last.get("content") or "").strip():
        errors.append("assistant target has neither content nor tool_calls")
    return errors


def _assign_session_split(session_id: str, val_ratio: float = 0.15, eval_ratio: float = 0.15) -> str:
    """Deterministic session-level split so turns from one session never leak across splits."""
    h = int(hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < eval_ratio:
        return "eval"
    if h < eval_ratio + val_ratio:
        return "val"
    return "train"


def _classify_example_category(
    *,
    request_messages: List[Dict[str, Any]],
    assistant_msg: Dict[str, Any],
    tool_execs_for_inv: List[Dict[str, Any]],
) -> str:
    has_prior_tools = any(m.get("role") == "tool" for m in request_messages)
    has_tc = bool(assistant_msg.get("tool_calls"))
    if has_tc:
        return "multi_turn_tool_call" if has_prior_tools else "tool_call"
    if has_prior_tools:
        # Check if tool returned unavailable/partial_success/clarification/navigation
        for m in reversed(request_messages):
            if m.get("role") == "tool":
                try:
                    payload = json.loads(str(m.get("content") or "{}"))
                except Exception:
                    payload = {}
                if payload.get("partial_success"):
                    return "partial_success_recovery"
                if payload.get("clarification"):
                    return "clarification"
                if payload.get("unavailable") or payload.get("resolution_status") == "unavailable":
                    return "unavailable_product"
                if m.get("name") in {"browse_or_search_menu", "navigate_kiosk", "get_item_details"}:
                    return "product_discovery"
                break
        return "post_tool_reply"
    return "direct_reply"


def verify_token_loss_mask(
    rows: List[Dict[str, Any]],
    *,
    tokenizer_dir: Optional[Path] = None,
    max_seq_length: int = 6144,
) -> Dict[str, Any]:
    """
    Verifies token-level supervision using the exact Qwen3.5 tokenizer and
    `train_lora_round.py` / `ChatDataset(mask_prompt=True)` offset logic.
    """
    tok_dir = tokenizer_dir or resolve_default_tokenizer_dir()
    if tok_dir is None or not tok_dir.is_dir():
        return {
            "verified": False,
            "reason": "tokenizer_not_found",
            "tokenizer_dir": str(tok_dir) if tok_dir else None,
        }
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    except Exception as exc:
        return {
            "verified": False,
            "reason": f"tokenizer_load_failed: {type(exc).__name__}: {exc}",
            "tokenizer_dir": str(tok_dir),
        }

    counts: Counter[str] = Counter()
    samples_preview: List[Dict[str, Any]] = []
    truncated_ids: List[str] = []
    no_target_ids: List[str] = []

    for row in rows:
        rid = str(row.get("id") or "")
        cat = str(row.get("category") or "unknown")
        msgs = row.get("messages") or []
        tools = row.get("tools") or []
        try:
            full_ids = tok.apply_chat_template(msgs, tools=tools, return_dict=False)
            try:
                prompt_ids = tok.apply_chat_template(
                    msgs[:-1],
                    tools=tools,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=False,
                )
            except TypeError:
                prompt_ids = tok.apply_chat_template(
                    msgs[:-1],
                    tools=tools,
                    add_generation_prompt=True,
                    return_dict=False,
                )
        except Exception as exc:
            counts["template_error"] += 1
            no_target_ids.append(rid)
            continue

        offset = len(prompt_ids)
        total_len = len(full_ids)
        sup_len = total_len - offset

        if total_len > max_seq_length:
            counts["excluded_by_truncation"] += 1
            truncated_ids.append(rid)
            continue
        if sup_len <= 0:
            counts["no_valid_target"] += 1
            no_target_ids.append(rid)
            continue

        sup_text = tok.decode(full_ids[offset:], skip_special_tokens=False)
        last_msg = msgs[-1]
        if last_msg.get("tool_calls"):
            first_tc = last_msg["tool_calls"][0]["function"]
            tc_name = str(first_tc.get("name") or "")
            if tc_name not in sup_text:
                counts["tool_call_missing_from_supervised_tokens"] += 1
                no_target_ids.append(rid)
                continue
            counts["supervised_tool_call_targets"] += 1
        elif cat == "post_tool_reply":
            counts["supervised_post_tool_reply_targets"] += 1
        elif cat == "clarification":
            counts["supervised_clarification_targets"] += 1
        elif cat == "partial_success_recovery":
            counts["supervised_failure_recovery_targets"] += 1
        else:
            counts["supervised_direct_response_targets"] += 1

        counts[f"supervised_cat_{cat}"] += 1
        if len(samples_preview) < 4:
            samples_preview.append({
                "id": rid,
                "category": cat,
                "total_tokens": total_len,
                "prompt_masked_tokens": offset,
                "supervised_tokens": sup_len,
                "supervised_text_preview": sup_text[:240],
            })

    return {
        "verified": True,
        "tokenizer_dir": str(tok_dir),
        "max_seq_length": max_seq_length,
        "counts": dict(counts),
        "truncated_ids": truncated_ids,
        "no_target_ids": no_target_ids,
        "samples_preview": samples_preview,
    }


def export_archive_datasets(
    *,
    output_dir: Path,
    dsn: Optional[str] = None,
    session_ids: Optional[List[str]] = None,
    include_test_sessions: bool = False,
    tokenizer_dir: Optional[Path] = None,
    max_seq_length: int = 6144,
    val_ratio: float = 0.15,
    eval_ratio: float = 0.15,
    actor: str = "cli_exporter",
) -> Dict[str, Any]:
    """
    Exports canonical PostgreSQL archive records into validated SFT, eval,
    failure analysis, and preference JSONL datasets + manifest/audit report.
    """
    if psycopg is None:
        raise RuntimeError("psycopg is not installed")
    target_dsn = resolve_postgres_dsn(dsn)
    output_dir.mkdir(parents=True, exist_ok=True)

    with psycopg.connect(target_dsn, connect_timeout=3.0) as conn:
        with conn.cursor() as cur:
            where_clauses = ["recording_eligible = TRUE"]
            params: List[Any] = []
            if not include_test_sessions:
                where_clauses.append("consent_status != 'test_mode'")
            if session_ids:
                where_clauses.append("session_id = ANY(%s)")
                params.append(session_ids)

            cur.execute(
                f"SELECT row_to_json(s) FROM interaction_sessions s WHERE {' AND '.join(where_clauses)} ORDER BY started_at ASC",
                params,
            )
            sessions = [r[0] for r in cur.fetchall()]

            sids = [s["session_id"] for s in sessions]
            if not sids:
                invocations_by_sid: Dict[str, List[Dict[str, Any]]] = {}
                tools_by_inv: Dict[str, List[Dict[str, Any]]] = {}
                snaps_by_turn: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
                resps_by_turn: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
            else:
                cur.execute(
                    "SELECT row_to_json(m) FROM model_invocations m WHERE session_id = ANY(%s) ORDER BY started_at ASC, invocation_order ASC",
                    (sids,),
                )
                invocations_by_sid = {}
                for r in cur.fetchall():
                    m = r[0]
                    invocations_by_sid.setdefault(m["session_id"], []).append(m)

                cur.execute(
                    "SELECT row_to_json(t) FROM tool_executions t WHERE session_id = ANY(%s) ORDER BY started_at ASC, execution_order ASC",
                    (sids,),
                )
                tools_by_inv = {}
                for r in cur.fetchall():
                    t = r[0]
                    if t.get("invocation_id"):
                        tools_by_inv.setdefault(str(t["invocation_id"]), []).append(t)

                cur.execute(
                    "SELECT row_to_json(p) FROM pos_state_snapshots p WHERE session_id = ANY(%s) ORDER BY created_at ASC",
                    (sids,),
                )
                snaps_by_turn = {}
                for r in cur.fetchall():
                    p = r[0]
                    if p.get("turn_id"):
                        snaps_by_turn.setdefault((p["session_id"], p["turn_id"]), []).append(p)

                cur.execute(
                    "SELECT row_to_json(a) FROM assistant_responses a WHERE session_id = ANY(%s) ORDER BY generated_at ASC",
                    (sids,),
                )
                resps_by_turn = {}
                for r in cur.fetchall():
                    a = r[0]
                    if a.get("turn_id"):
                        resps_by_turn.setdefault((a["session_id"], a["turn_id"]), []).append(a)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "eval": []}
    failures: List[Dict[str, Any]] = []
    preferences: List[Dict[str, Any]] = []
    exclusion_reasons: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    seen_split_fingerprints: Dict[str, Set[str]] = {"train": set(), "val": set(), "eval": set()}
    valid_sft_inv_ids: Set[str] = set()
    rejected_pref_inv_ids: Set[str] = set()
    invalid_schema_count = 0

    for sess in sessions:
        sid = sess["session_id"]
        split = _assign_session_split(sid, val_ratio=val_ratio, eval_ratio=eval_ratio)
        invs = invocations_by_sid.get(sid, [])

        # Group invocations by turn_id to detect verified corrections for preference pairs
        invs_by_turn: Dict[str, List[Dict[str, Any]]] = {}
        for inv in invs:
            tid = str(inv.get("turn_id") or "")
            invs_by_turn.setdefault(tid, []).append(inv)

            inv_id = str(inv["invocation_id"])
            inv_tools = tools_by_inv.get(inv_id, [])
            turn_snaps = snaps_by_turn.get((sid, tid), [])
            parsed = inv.get("parsed_response") or {}
            cand_text = str(parsed.get("content") or "").strip()
            raw_tcs = parsed.get("tool_calls") or []

            # Build target assistant message
            target_msg: Dict[str, Any] = {"role": "assistant", "content": cand_text}
            if raw_tcs:
                norm_tcs = []
                for tc in raw_tcs:
                    if not isinstance(tc, dict):
                        continue
                    targs = tc.get("arguments")
                    if isinstance(targs, str):
                        try:
                            targs = json.loads(targs) if targs.strip() else {}
                        except Exception:
                            targs = {}
                    norm_tcs.append({
                        "id": str(tc.get("id") or f"call_{len(norm_tcs)}"),
                        "type": "function",
                        "function": {
                            "name": str(tc.get("name") or ""),
                            "arguments": sanitize_for_storage(targs if isinstance(targs, dict) else {}, redact_pii=True),
                        },
                    })
                target_msg["tool_calls"] = norm_tcs

            avail_tools = _normalize_tool_definitions(inv.get("available_tools") or TOOL_DECLARATIONS)
            msgs, redactions = _normalize_messages_for_export(
                inv.get("system_prompt"),
                inv.get("request_messages") or [],
                target_msg,
            )
            lang = _detect_language_bucket(cand_text or str(msgs[-2].get("content") or ""), sess.get("primary_language"))
            cat = _classify_example_category(
                request_messages=inv.get("request_messages") or [],
                assistant_msg=target_msg,
                tool_execs_for_inv=inv_tools,
            )

            # Semantic & failure gates: NEVER label failed/rejected/unverified invocations as positive SFT
            failed_tools = [
                t for t in inv_tools
                if t.get("status") in {"failure", "rejected", "timeout", "cancelled"}
                or t.get("validation_outcome") != "valid"
            ]
            has_pos_commit = any(
                s.get("boundary") == "post_mutation" and s.get("success") is True
                for s in turn_snaps
            )
            unverified_add_claim = bool(
                not raw_tcs
                and _ADD_CLAIM_RE.search(cand_text)
                and not has_pos_commit
                and any(
                    (s.get("mutation_requested") or {}).get("tool") in {"find_and_order_items", "modify_cart"}
                    for s in turn_snaps
                )
            )

            if not inv.get("ok"):
                exclusion_reasons["model_invocation_failed"] += 1
                failures.append({
                    "id": f"{sid}__{inv_id}__fail",
                    "session_id": sid,
                    "turn_id": tid,
                    "invocation_id": inv_id,
                    "failure_type": "model_invocation_failed",
                    "error_detail": inv.get("error_detail"),
                    "messages": msgs,
                    "tools": avail_tools,
                    "has_verified_correction": False,
                })
                continue

            if failed_tools:
                exclusion_reasons["failed_or_rejected_tool_execution"] += 1
                rejected_pref_inv_ids.add(inv_id)
                failures.append({
                    "id": f"{sid}__{inv_id}__tool_fail",
                    "session_id": sid,
                    "turn_id": tid,
                    "invocation_id": inv_id,
                    "failure_type": "tool_execution_failure_or_rejection",
                    "failed_tools": [
                        {
                            "tool_name": t.get("tool_name"),
                            "status": t.get("status"),
                            "validation_outcome": t.get("validation_outcome"),
                            "error_detail": t.get("error_detail") or t.get("validation_error"),
                        }
                        for t in failed_tools
                    ],
                    "messages": msgs,
                    "tools": avail_tools,
                    "has_verified_correction": False,
                })
                continue

            if unverified_add_claim:
                exclusion_reasons["unverified_pos_claim"] += 1
                rejected_pref_inv_ids.add(inv_id)
                failures.append({
                    "id": f"{sid}__{inv_id}__unverified_claim",
                    "session_id": sid,
                    "turn_id": tid,
                    "invocation_id": inv_id,
                    "failure_type": "unverified_pos_claim",
                    "messages": msgs,
                    "tools": avail_tools,
                    "has_verified_correction": False,
                })
                continue

            row_obj = {
                "id": f"{sid}__{tid}__{inv_id}",
                "session_id": sid,
                "turn_id": tid,
                "invocation_id": inv_id,
                "category": cat,
                "language": lang,
                "pii_redactions": redactions,
                "messages": msgs,
                "tools": avail_tools,
            }
            val_errors = validate_sft_example(row_obj)
            if val_errors:
                invalid_schema_count += 1
                exclusion_reasons["structural_or_schema_validation_failed"] += 1
                failures.append({
                    "id": f"{sid}__{inv_id}__invalid",
                    "session_id": sid,
                    "turn_id": tid,
                    "invocation_id": inv_id,
                    "failure_type": "validation_error",
                    "validation_errors": val_errors,
                    "messages": msgs,
                    "tools": avail_tools,
                    "has_verified_correction": False,
                })
                continue

            fp = hashlib.sha256(
                json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            # Prevent duplicate leakage across splits
            if any(fp in seen_split_fingerprints[other] for other in ("train", "val", "eval") if other != split):
                exclusion_reasons["cross_split_duplicate"] += 1
                continue
            seen_split_fingerprints[split].add(fp)

            splits[split].append(row_obj)
            valid_sft_inv_ids.add(inv_id)
            category_counts[cat] += 1
            language_counts[lang] += 1

        # Preference pairs: only when a turn has a failed/unverified invocation followed by a verified invocation
        for tid, turn_invs in invs_by_turn.items():
            if len(turn_invs) < 2:
                continue
            chosen_invs = [inv for inv in turn_invs if str(inv["invocation_id"]) in valid_sft_inv_ids]
            if not chosen_invs:
                continue
            inv_cho = chosen_invs[-1]
            for i, inv_rej in enumerate(turn_invs):
                rej_id = str(inv_rej["invocation_id"])
                if rej_id in rejected_pref_inv_ids and rej_id != str(inv_cho["invocation_id"]):
                    preferences.append({
                        "id": f"{sid}__{tid}__pref_{i}",
                        "session_id": sid,
                        "turn_id": tid,
                        "chosen_invocation_id": str(inv_cho["invocation_id"]),
                        "rejected_invocation_id": rej_id,
                        "prompt_messages": sanitize_for_storage(inv_rej.get("request_messages") or [], redact_pii=True),
                        "chosen": sanitize_for_storage(inv_cho.get("parsed_response") or {}, redact_pii=True),
                        "rejected": sanitize_for_storage(inv_rej.get("parsed_response") or {}, redact_pii=True),
                        "basis": "verified_correction_in_same_turn",
                    })

    def _write_jsonl(path: Path, items: List[Dict[str, Any]]) -> str:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return str(path)

    paths = {
        "sft_train": _write_jsonl(output_dir / "sft_train.jsonl", splits["train"]),
        "sft_val": _write_jsonl(output_dir / "sft_val.jsonl", splits["val"]),
        "heldout_eval": _write_jsonl(output_dir / "heldout_eval.jsonl", splits["eval"]),
        "failure_analysis": _write_jsonl(output_dir / "failure_analysis.jsonl", failures),
        "preference_pairs": _write_jsonl(output_dir / "preference_pairs.jsonl", preferences),
    }

    all_sft = splits["train"] + splits["val"] + splits["eval"]
    loss_mask_report = verify_token_loss_mask(
        all_sft,
        tokenizer_dir=tokenizer_dir,
        max_seq_length=max_seq_length,
    )

    manifest = {
        "dataset_version": f"archive_export_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "exporter_version": EXPORTER_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_sessions_count": len(sessions),
        "source_session_ids": [s["session_id"] for s in sessions],
        "split_strategy": f"deterministic_sha256_session_level(train={1-val_ratio-eval_ratio:.2f},val={val_ratio:.2f},eval={eval_ratio:.2f})",
        "counts": {
            "sft_train": len(splits["train"]),
            "sft_val": len(splits["val"]),
            "heldout_eval": len(splits["eval"]),
            "failure_analysis": len(failures),
            "preference_pairs": len(preferences),
            "by_category": dict(category_counts),
            "by_language": dict(language_counts),
            "invalid_tool_schema_rows": invalid_schema_count,
        },
        "exclusion_reasons": dict(exclusion_reasons),
        "paths": paths,
        "loss_mask_verification": loss_mask_report,
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    audit_report = {
        "exporter_version": EXPORTER_VERSION,
        "generated_at": manifest["generated_at"],
        "split_leakage_check": {
            "passed": len(set(r["session_id"] for r in splits["train"]) & set(r["session_id"] for r in splits["val"])) == 0
            and len(set(r["session_id"] for r in splits["train"]) & set(r["session_id"] for r in splits["eval"])) == 0
            and len(set(r["session_id"] for r in splits["val"]) & set(r["session_id"] for r in splits["eval"])) == 0,
        },
        "counts": manifest["counts"],
        "exclusion_reasons": manifest["exclusion_reasons"],
        "loss_mask_verification": loss_mask_report,
    }
    audit_path = output_dir / "dataset_audit_report.json"
    audit_path.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8")

    interaction_archive.record_audit_log(
        action="export_dataset",
        actor=actor,
        details={
            "output_dir": str(output_dir),
            "source_sessions": len(sessions),
            "counts": manifest["counts"],
        },
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and validate PRASADAM interaction archive datasets.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write JSONL and manifest files.")
    parser.add_argument("--dsn", type=str, default=None, help="Optional PostgreSQL DSN override.")
    parser.add_argument("--include-test-sessions", action="store_true", help="Include test_mode sessions.")
    parser.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional Qwen tokenizer directory.")
    parser.add_argument("--max-seq-length", type=int, default=6144)
    args = parser.parse_args()

    manifest = export_archive_datasets(
        output_dir=args.output_dir,
        dsn=args.dsn,
        include_test_sessions=args.include_test_sessions,
        tokenizer_dir=args.tokenizer_dir,
        max_seq_length=args.max_seq_length,
    )
    print(json.dumps({
        "dataset_version": manifest["dataset_version"],
        "source_sessions_count": manifest["source_sessions_count"],
        "counts": manifest["counts"],
        "loss_mask_verified": manifest["loss_mask_verification"].get("verified"),
        "loss_mask_counts": manifest["loss_mask_verification"].get("counts"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
