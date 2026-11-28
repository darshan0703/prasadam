#!/usr/bin/env python3
"""
Reproducible Multi-Runtime Performance Benchmark for Prasadam FastAPI Cashier.

Measures real `/message` end-to-end interactions + `/perf/trace/{interaction_id}`
telemetry across Workload A (Common Simple Interactions) and Workload B (Complex,
Ambiguous, & Multilingual Interactions), separating Cold vs. Warm repetitions,
verifying POS accuracy & safety invariants, and exporting experiment JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


def percentile(vals: List[float], pct: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 1)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 1)


def _check_expected(resp_body: Dict[str, Any], expect: Dict[str, Any]) -> tuple[bool, str]:
    data = resp_body.get("data") or {}
    if expect.get("no_outage") and (resp_body.get("intent") == "provider_unavailable" or data.get("provider_outage")):
        return False, "provider_unavailable"
    if "cart_count" in expect and data.get("cart_count") != expect["cart_count"]:
        return False, f"cart_count={data.get('cart_count')}!=expected({expect['cart_count']})"
    if "cart_total" in expect and float(data.get("cart_total") or 0) != float(expect["cart_total"]):
        return False, f"cart_total={data.get('cart_total')}!=expected({expect['cart_total']})"
    if "min_cart_count" in expect and int(data.get("cart_count") or 0) < int(expect["min_cart_count"]):
        return False, f"cart_count={data.get('cart_count')}<{expect['min_cart_count']}"
    if "intent_in" in expect and resp_body.get("intent") not in expect["intent_in"]:
        return False, f"intent={resp_body.get('intent')} not in {expect['intent_in']}"
    if "screen" in expect and resp_body.get("screen") != expect["screen"]:
        return False, f"screen={resp_body.get('screen')}!=expected({expect['screen']})"
    if "item_id_in_cart" in expect:
        ids = {it.get("id") or it.get("item_id") for it in (data.get("cart") or [])}
        if expect["item_id_in_cart"] not in ids:
            return False, f"missing item {expect['item_id_in_cart']} in cart={ids}"
    if expect.get("require_kannada"):
        msg = resp_body.get("message") or ""
        if not any("\u0c80" <= ch <= "\u0cff" for ch in msg):
            return False, f"expected Kannada script response, got: {msg[:60]}"
    return True, "ok"


def run_step(
    base_url: str,
    session_id: str,
    message: str,
    expect: Dict[str, Any],
    language_preference: str = "AUTO",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    resp = requests.post(
        f"{base_url}/message",
        json={
            "message": message,
            "session_id": session_id,
            "language_preference": language_preference,
        },
        timeout=120,
    )
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    body = resp.json()
    iid = resp.headers.get("X-Interaction-ID")
    trace: Dict[str, Any] = {}
    if iid:
        tr = requests.get(f"{base_url}/perf/trace/{iid}", timeout=10)
        if tr.ok:
            trace = tr.json().get("trace") or {}

    ok, reason = _check_expected(body, expect)
    st = trace.get("stages_ms") or {}
    tu = trace.get("token_usage") or {}
    tp = trace.get("throughput") or {}
    prov = trace.get("provider_provenance") or {}
    calls = trace.get("llm_calls") or []
    return {
        "user_message": message,
        "ok": ok,
        "reason": reason,
        "status_code": resp.status_code,
        "interaction_id": iid,
        "e2e_ms": round(e2e_ms, 1),
        "endpoint_ms": st.get("message_endpoint_total"),
        "llm_ms": st.get("llm_processing"),
        "prefill_ms": st.get("llm_prefill"),
        "decode_ms": st.get("llm_decode"),
        "ttft_first_ms": st.get("ttft_first_call"),
        "request_prep_ms": st.get("request_prep"),
        "serialization_ms": st.get("response_serialization"),
        "prompt_tok_per_s": tp.get("prompt_tok_per_s"),
        "gen_tok_per_s": tp.get("gen_tok_per_s"),
        "cache_hit_ratio": tp.get("cache_hit_ratio"),
        "llm_rounds": trace.get("llm_rounds"),
        "tool_rounds": trace.get("tool_calling_rounds"),
        "llm_call_count": trace.get("llm_call_count"),
        "tool_call_count": trace.get("tool_call_count"),
        "tool_calls": [
            {"tool": t.get("name") or t.get("operation"), "ms": t.get("duration_ms"), "summary": (t.get("meta") or {}).get("summary") or t.get("summary")}
            for t in (trace.get("tool_calls") or [])
        ],
        "prompt_tokens": tu.get("prompt_tokens"),
        "cached_tokens": tu.get("cached_tokens"),
        "output_tokens": tu.get("output_tokens"),
        "reasoning_tokens": tu.get("reasoning_tokens"),
        "memory_mb": trace.get("memory_mb"),
        "provider": prov.get("actual_provider"),
        "model": prov.get("model"),
        "intent": body.get("intent"),
        "screen": body.get("screen"),
        "cart_count": (body.get("data") or {}).get("cart_count"),
        "cart_total": (body.get("data") or {}).get("cart_total"),
        "reply_preview": (body.get("message") or "")[:120],
        "calls_detail": [
            {
                "round": c.get("round"),
                "http_ms": c.get("http_ms"),
                "ttft_ms": c.get("ttft_ms"),
                "prefill_ms": c.get("prefill_ms"),
                "decode_ms": c.get("decode_ms"),
                "prompt_tok": c.get("prompt_tokens"),
                "cached_tok": c.get("cached_tokens"),
                "out_tok": c.get("output_tokens"),
                "gen_tps": c.get("gen_tok_per_s"),
                "sys_tok_est": c.get("system_prompt_tokens_est"),
                "tool_schema_tok_est": c.get("tool_schema_tokens_est"),
                "hist_tok_est": c.get("history_tokens_est"),
                "dyn_tok_est": c.get("dynamic_context_tokens_est"),
            }
            for c in calls
        ],
    }


def run_suite(base_url: str, repetitions: int) -> Dict[str, Any]:
    workload_a_cold: List[Dict[str, Any]] = []
    workload_a_warm: List[Dict[str, Any]] = []
    workload_b: List[Dict[str, Any]] = []

    total_runs = 1 + repetitions  # run 0 = cold, runs 1..repetitions = warm
    for run_idx in range(total_runs):
        sid = f"bench-a-{run_idx}-{uuid.uuid4().hex[:6]}"
        requests.post(f"{base_url}/session/start", json={}, timeout=10).raise_for_status()
        steps = [
            ("One Paneer Masala Dosa.", {"no_outage": True, "cart_count": 1, "cart_total": 130, "item_id_in_cart": "paneer_masala_dosa"}),
            ("Add another one.", {"no_outage": True, "cart_count": 2, "cart_total": 260, "item_id_in_cart": "paneer_masala_dosa"}),
            ("Take me to checkout.", {"no_outage": True, "cart_count": 2, "cart_total": 260, "intent_in": ["checkout"], "screen": "cart"}),
            ("Show me hot beverages.", {"no_outage": True, "cart_count": 2, "cart_total": 260}),
        ]
        target_list = workload_a_cold if run_idx == 0 else workload_a_warm
        for msg, exp in steps:
            rec = run_step(base_url, sid, msg, exp)
            rec["run_idx"] = run_idx
            rec["phase"] = "cold" if run_idx == 0 else "warm"
            target_list.append(rec)

    # Workload B: Complex multi-round / clarification / browse safety / Kannada
    sid_b = f"bench-b-{uuid.uuid4().hex[:6]}"
    complex_steps = [
        ("Two Masala Dosa.", {"no_outage": True, "intent_in": ["clarify_item"], "cart_count": 0}),
        ("Ghee Roast Masala Dosa please.", {"no_outage": True, "cart_count": 2, "cart_total": 190, "item_id_in_cart": "ghee_roast_masala_dosa"}),
        ("Show me only spicy curries.", {"no_outage": True, "cart_count": 2, "cart_total": 190}),
        ("Also ಒಂದು Black Coffee ಕೊಡಿ", {"no_outage": True, "cart_count": 3, "cart_total": 215, "item_id_in_cart": "black_coffee"}),
    ]
    for msg, exp in complex_steps:
        rec = run_step(base_url, sid_b, msg, exp)
        rec["phase"] = "complex"
        workload_b.append(rec)

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        e2es = [r["e2e_ms"] for r in rows if r.get("e2e_ms") is not None]
        llms = [r["llm_ms"] for r in rows if r.get("llm_ms") is not None]
        ttfts = [r["ttft_first_ms"] for r in rows if r.get("ttft_first_ms") is not None]
        prefills = [r["prefill_ms"] for r in rows if r.get("prefill_ms") is not None]
        decodes = [r["decode_ms"] for r in rows if r.get("decode_ms") is not None]
        gtps = [r["gen_tok_per_s"] for r in rows if r.get("gen_tok_per_s") is not None]
        ptps = [r["prompt_tok_per_s"] for r in rows if r.get("prompt_tok_per_s") is not None]
        ptoks = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        ctoks = sum(int(r.get("cached_tokens") or 0) for r in rows)
        passed = sum(1 for r in rows if r.get("ok"))
        return {
            "count": len(rows),
            "pos_accuracy": f"{passed}/{len(rows)}",
            "e2e_p50_ms": percentile(e2es, 50),
            "e2e_p95_ms": percentile(e2es, 95),
            "e2e_mean_ms": round(statistics.mean(e2es), 1) if e2es else None,
            "llm_p50_ms": percentile(llms, 50),
            "ttft_p50_ms": percentile(ttfts, 50),
            "prefill_p50_ms": percentile(prefills, 50),
            "decode_p50_ms": percentile(decodes, 50),
            "prompt_tok_per_s_mean": round(statistics.mean(ptps), 1) if ptps else None,
            "gen_tok_per_s_mean": round(statistics.mean(gtps), 1) if gtps else None,
            "cache_hit_ratio": round(ctoks / ptoks, 4) if ptoks > 0 else 0.0,
            "avg_llm_rounds": round(statistics.mean(r["llm_rounds"] or 0 for r in rows), 2) if rows else None,
        }

    return {
        "summary": {
            "workload_a_cold": _agg(workload_a_cold),
            "workload_a_warm": _agg(workload_a_warm),
            "workload_b_complex": _agg(workload_b),
        },
        "workload_a_cold": workload_a_cold,
        "workload_a_warm": workload_a_warm,
        "workload_b_complex": workload_b,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="experiment")
    parser.add_argument("--api-url", default=None)
    parser.add_argument("--port", type=int, default=18009)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    proc = None
    base_url = args.api_url
    if not base_url:
        env = dict(os.environ)
        env["PRASADAM_PERF_MEMORY"] = "true"
        env["PRASADAM_PERF_VERBOSE"] = "false"
        backend_dir = str(Path(__file__).resolve().parent)
        env["PYTHONPATH"] = backend_dir
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(args.port)],
            cwd=backend_dir,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base_url = f"http://127.0.0.1:{args.port}"
        for _ in range(40):
            try:
                if requests.get(f"{base_url}/health", timeout=1).ok:
                    break
            except Exception:
                pass
            time.sleep(0.5)

    try:
        res = run_suite(base_url, repetitions=args.repetitions)
        res["label"] = args.label
        res["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        text = json.dumps(res, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(json.dumps({"label": args.label, "summary": res["summary"]}, ensure_ascii=False, indent=2))
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
