"""
Phase 6 Verification Suite for Prasadam's Anonymous Behaviour Learning Foundation
and Page-Aware DynamicSTTVocabularyBuilder.
"""

import io
import json
import sqlite3
import struct
import time
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import api
from behavior_learning import (
    BehaviorLearningEngine,
    canonical_page_key,
    resolve_configured_mode,
)
from multilingual_stt_service import PRASADAM_ENGLISH_ACOUSTIC_PROMPT
from stt_vocabulary_builder import DynamicSTTVocabularyBuilder


def _make_wav_bytes(duration_ms: int = 300, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    num_frames = int(sample_rate * (duration_ms / 1000.0))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * num_frames, *([0] * num_frames)))
    return buf.getvalue()


def test_1_default_test_mode_produces_zero_production_data_and_ignores_client_spoof(tmp_path):
    """Scenario 1: Default TEST mode never writes to production tables even if client claims production."""
    db_file = tmp_path / "beh_s1.sqlite3"
    engine = BehaviorLearningEngine(db_path=db_file)
    assert engine.get_operating_mode() == "test"

    with patch.object(api, "behavior_learning_engine", engine):
        client = TestClient(api.app)
        # Client tries to spoof production mode via header -> backend MUST force 'test'
        start_res = client.post("/session/start", headers={"X-Kiosk-Mode": "production"}).json()
        assert start_res["success"] is True
        assert start_res["learning_mode"] == "test"
        sid = start_res["session_id"]

        client.post("/screen", json={"screen": "categories", "seq": 1, "session_id": sid})
        client.post(
            "/screen",
            json={"screen": "menu_items", "section_id": "meals", "category_id": "meals_and_rice", "seq": 2, "session_id": sid},
        )
        client.post("/cart/add", json={"item_id": "south_meals", "quantity": 1, "session_id": sid})
        client.post("/order/complete", json={"session_id": sid, "customer_name": "Darshan Private", "payment_method": "demo_upi"})

        status = client.get("/behavior/status").json()
        assert status["operating_mode"] == "test"
        assert status["production"] == {
            "sessions": 0,
            "navigation_events": 0,
            "product_added_events": 0,
            "order_completed_events": 0,
        }
        assert status["test"]["navigation_events"] >= 2
        assert status["test"]["product_added_events"] == 1
        assert status["test"]["order_completed_events"] == 1

    # Verify zero PII (customer name) is stored anywhere in SQLite
    raw_bytes = db_file.read_bytes()
    assert b"Darshan" not in raw_bytes
    engine.close()


def test_2_and_3_test_navigation_cart_and_fake_orders_do_not_affect_production_predictions(tmp_path):
    """Scenarios 2 & 3: Heavy TEST navigation, cart adds, and fake orders never contaminate production predictions."""
    engine = BehaviorLearningEngine(
        db_path=tmp_path / "beh_s23.sqlite3",
        mode="test",
        min_total_observations=3,
        min_unique_sessions=2,
        min_candidate_observations=2,
    )
    now = time.time()
    for i in range(6):
        sid = f"real-like-uuid-{i}"
        mode = engine.register_session(sid, client_claimed_mode="production")
        assert mode == "test"
        engine.record_navigation(
            session_id=sid,
            prev_page="subcategories:meals_and_rice",
            curr_page="menu_items:meals",
            category_id="meals_and_rice",
            section_id="meals",
            timestamp=now - 60 + i,
        )
        engine.record_product_added(session_id=sid, item_id="south_meals", quantity=1, timestamp=now)
        engine.record_order_completed(
            session_id=sid,
            validated_items=[{"id": "south_meals", "quantity": 1}],
            total_amount=100.0,
            timestamp=now,
        )

    # Production predictions remain completely empty
    prod_pred = engine.predict_next_pages("subcategories:meals_and_rice", data_scope="production", now=now)
    assert prod_pred["sufficient_evidence"] is False
    assert prod_pred["predictions"] == []
    assert prod_pred["total_observations"] == 0
    assert engine.get_popular_items_for_section("meals", data_scope="production", now=now) == []

    # Separate test simulation allows developer inspection without contaminating production
    sim_pred = engine.predict_next_pages("subcategories:meals_and_rice", data_scope="test_simulation", now=now)
    assert sim_pred["simulation_only"] is True
    assert sim_pred["sufficient_evidence"] is True
    assert sim_pred["predictions"][0]["page_key"] == "menu_items:meals"
    engine.close()


def test_4_and_5_production_mode_isolation_dedup_recency_and_time_of_day(tmp_path):
    """Scenarios 4 & 5: PRODUCTION mode validates eligible sessions, isolates test rows, deduplicates refreshes, and weights recency."""
    db_file = tmp_path / "beh_s45.sqlite3"
    engine = BehaviorLearningEngine(
        db_path=db_file,
        mode="production",
        min_total_observations=5,
        min_unique_sessions=3,
        min_candidate_observations=2,
        half_life_seconds=3600.0,  # 1 hour half-life to verify recency weighting clearly
    )
    now = time.time()

    # 1. Test-tagged / client-marked / unregistered sessions MUST STILL go to TEST even in PRODUCTION mode!
    assert engine.register_session("test-user-1", allow_during_pytest=True) == "test"
    assert engine.register_session("prod-uuid-but-test-flag", client_requested_test=True, allow_during_pytest=True) == "test"
    assert engine.resolve_session_mode("unregistered-random-id") == "test"

    for s_fake in ("test-user-1", "prod-uuid-but-test-flag", "unregistered-random-id"):
        engine.record_navigation(
            session_id=s_fake,
            prev_page="subcategories:meals_and_rice",
            curr_page="menu_items:chinese_rice_items",
            category_id="meals_and_rice",
            section_id="chinese_rice_items",
            timestamp=now,
        )

    # 2. Eligible production sessions:
    #    - 4 older observations (1.5 hours ago, decayed weight) to north_indian_rice_items
    #    - 4 fresh observations (now) to meals
    for idx in range(4):
        sid_old = f"7a111111-0000-0000-0000-00000000000{idx}"
        assert engine.register_session(sid_old, allow_during_pytest=True) == "production"
        engine.record_navigation(
            session_id=sid_old,
            prev_page="subcategories:meals_and_rice",
            curr_page="menu_items:north_indian_rice_items",
            category_id="meals_and_rice",
            section_id="north_indian_rice_items",
            timestamp=now - 1.5 * 3600.0,
        )

    for idx in range(4):
        sid_new = f"8b222222-0000-0000-0000-00000000000{idx}"
        assert engine.register_session(sid_new, allow_during_pytest=True) == "production"
        res1 = engine.record_navigation(
            session_id=sid_new,
            prev_page="subcategories:meals_and_rice",
            curr_page="menu_items:meals",
            category_id="meals_and_rice",
            section_id="meals",
            timestamp=now - 10 + idx,
        )
        assert res1["recorded"] is True
        # Duplicate refresh / repeat sync MUST be deduplicated and not inflate counts
        dup = engine.record_navigation(
            session_id=sid_new,
            prev_page="subcategories:meals_and_rice",
            curr_page="menu_items:meals",
            category_id="meals_and_rice",
            section_id="meals",
            timestamp=now - 9 + idx,
        )
        assert dup["recorded"] is False
        # Self-transition must also be rejected
        self_tr = engine.record_navigation(
            session_id=sid_new,
            prev_page="menu_items:meals",
            curr_page="menu_items:meals",
            timestamp=now - 8 + idx,
        )
        assert self_tr["recorded"] is False

    # Verify TEST data ('chinese_rice_items') never appears in production stats, and recency ranks 'meals' #1
    prod_pred = engine.predict_next_pages("subcategories:meals_and_rice", data_scope="production", now=now)
    assert prod_pred["sufficient_evidence"] is True
    assert prod_pred["total_observations"] == 8
    pred_keys = [p["page_key"] for p in prod_pred["predictions"]]
    assert "menu_items:chinese_rice_items" not in pred_keys
    assert pred_keys[0] == "menu_items:meals"
    assert prod_pred["predictions"][0]["probability"] > prod_pred["predictions"][1]["probability"]

    # Check config file mode resolution without touching .env
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps({"mode": "production"}), encoding="utf-8")
    assert resolve_configured_mode(config_path=cfg_file) == "production"
    cfg_file.write_text("{invalid json", encoding="utf-8")
    assert resolve_configured_mode(config_path=cfg_file) == "test"
    engine.close()


def test_6_insufficient_data_produces_no_misleading_prediction(tmp_path):
    """Scenario 6: Fewer observations/sessions than threshold must return sufficient_evidence=False, predictions=[]."""
    engine = BehaviorLearningEngine(
        db_path=tmp_path / "beh_s6.sqlite3",
        mode="production",
        min_total_observations=5,
        min_unique_sessions=3,
    )
    now = time.time()
    for i in range(2):
        sid = f"9c333333-0000-0000-0000-00000000000{i}"
        engine.register_session(sid, allow_during_pytest=True)
        engine.record_navigation(
            session_id=sid,
            prev_page="categories",
            curr_page="menu_items:hot_beverages",
            section_id="hot_beverages",
            timestamp=now,
        )
    pred = engine.predict_next_pages("categories", data_scope="production", now=now)
    assert pred["sufficient_evidence"] is False
    assert pred["predictions"] == []
    engine.close()


def test_7_and_8_dynamic_vocab_priority_and_prediction_adaptation(tmp_path):
    """Scenarios 7 & 8: Current page ALWAYS keeps highest priority; predicted next-page terms update dynamically."""
    engine = BehaviorLearningEngine(
        db_path=tmp_path / "beh_s78.sqlite3",
        mode="production",
        min_total_observations=3,
        min_unique_sessions=2,
        min_candidate_observations=2,
        half_life_seconds=3600.0,
    )
    builder = DynamicSTTVocabularyBuilder(learning_engine=engine, max_chars=880, max_tokens=195)
    now = time.time()

    # On Meals page with zero predictions yet: Tier 1 (current page) MUST lead and fit budget
    meta_meals = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        previous_screen="subcategories",
        previous_category_id="meals_and_rice",
        screen_updated_at=now,
        now=now,
    )
    assert meta_meals["is_fallback"] is False
    assert len(meta_meals["prompt"]) <= 880
    assert "North Indian Meals" in meta_meals["tiers"]["current_page"]
    assert "South Meals" in meta_meals["tiers"]["current_page"]
    assert meta_meals["tiers"]["predicted_next"] == []
    # Current page terms appear BEFORE previous page terms
    p = meta_meals["prompt"]
    assert p.index("South Meals") < p.index("Chinese Rice Items")

    # Add production navigation patterns from menu_items:meals -> menu_items:hot_beverages
    for i in range(4):
        sid = f"aa444444-0000-0000-0000-00000000000{i}"
        engine.register_session(sid, allow_during_pytest=True)
        engine.record_navigation(
            session_id=sid,
            prev_page="menu_items:meals",
            curr_page="menu_items:hot_beverages",
            category_id="beverages_and_sweets",
            section_id="hot_beverages",
            timestamp=now - 1800,
        )

    meta_pred1 = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        screen_updated_at=now,
        now=now,
    )
    assert meta_pred1["sufficient_prediction_evidence"] is True
    assert meta_pred1["predicted_pages"][0]["section_id"] == "hot_beverages"
    assert any("Coffee" in t for t in meta_pred1["tiers"]["predicted_next"])
    # Tier 1 current page terms remain intact and non-evicted
    assert "North Indian Meals" in meta_pred1["tiers"]["current_page"]

    # Now newer production customers overwhelmingly go from menu_items:meals -> menu_items:sweet_items
    for i in range(8):
        sid = f"bb555555-0000-0000-0000-00000000000{i}"
        engine.register_session(sid, allow_during_pytest=True)
        engine.record_navigation(
            session_id=sid,
            prev_page="menu_items:meals",
            curr_page="menu_items:sweet_items",
            category_id="beverages_and_sweets",
            section_id="sweet_items",
            timestamp=now - 5 + i,
        )

    meta_pred2 = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        screen_updated_at=now,
        now=now,
    )
    assert meta_pred2["predicted_pages"][0]["section_id"] == "sweet_items"
    assert any("Jamoon" in t or "Sweet Items" in t for t in meta_pred2["tiers"]["predicted_next"])
    assert meta_pred2["prompt"] != meta_pred1["prompt"]
    engine.close()


def test_9_missing_or_stale_screen_context_uses_safe_fallback(tmp_path):
    """Scenario 9: Missing, invalid, or stale screen context uses balanced fallback vocabulary."""
    engine = BehaviorLearningEngine(db_path=tmp_path / "beh_s9.sqlite3")
    builder = DynamicSTTVocabularyBuilder(learning_engine=engine, stale_seconds=60.0)
    now = time.time()

    missing = builder.build_prompt_with_metadata(screen=None, now=now)
    assert missing["is_fallback"] is True
    assert missing["prompt"] == PRASADAM_ENGLISH_ACOUSTIC_PROMPT

    invalid_sec = builder.build_prompt_with_metadata(screen="menu_items", section_id="nonexistent_sec", now=now)
    assert invalid_sec["is_fallback"] is True
    assert invalid_sec["prompt"] == PRASADAM_ENGLISH_ACOUSTIC_PROMPT

    stale = builder.build_prompt_with_metadata(
        screen="menu_items",
        section_id="dose_special",
        screen_updated_at=now - 120.0,
        now=now,
    )
    assert stale["is_fallback"] is True
    assert stale["fallback_reason"] == "stale_screen_context"
    assert stale["prompt"] == PRASADAM_ENGLISH_ACOUSTIC_PROMPT
    engine.close()


def test_10_stt_endpoint_page_aware_english_and_kannada_compatibility(tmp_path):
    """Scenario 10: /stt applies page-aware English prompt for active session while keeping Kannada clean."""
    engine = BehaviorLearningEngine(db_path=tmp_path / "beh_s10.sqlite3", mode="test")
    builder = DynamicSTTVocabularyBuilder(learning_engine=engine)
    mock_en_model = MagicMock()
    mock_en_model.is_multilingual = False
    mock_en_model.transcribe.return_value = {"text": "North Indian Meals", "language": "en"}

    mock_kn_model = MagicMock()
    mock_kn_model.is_multilingual = True
    mock_kn_model.transcribe.return_value = {"text": "ಎರಡು ಮಸಾಲೆ ದೋಸೆ ಕೊಡಿ", "language": "kn"}

    with patch.object(api, "behavior_learning_engine", engine), \
         patch.object(api, "dynamic_stt_vocab_builder", builder):
        client = TestClient(api.app)
        sid = client.post("/session/start").json()["session_id"]
        client.post(
            "/screen",
            json={"screen": "menu_items", "section_id": "meals", "category_id": "meals_and_rice", "seq": 1, "session_id": sid},
        )

        wav_bytes = _make_wav_bytes()

        with patch.object(api.multilingual_stt_service, "get_model", return_value=mock_en_model):
            res_en = client.post(
                "/stt?language=en",
                headers={"X-Session-ID": sid},
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            ).json()
        assert res_en["success"] is True
        used_prompt = mock_en_model.transcribe.call_args.kwargs["initial_prompt"]
        assert "North Indian Meals" in used_prompt
        assert "South Meals" in used_prompt

        with patch.object(api.multilingual_stt_service, "get_model", return_value=mock_kn_model):
            res_kn = client.post(
                "/stt?language=kn",
                headers={"X-Session-ID": sid},
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            ).json()
        assert res_kn["success"] is True
        assert "initial_prompt" not in mock_kn_model.transcribe.call_args.kwargs
    engine.close()


def test_time_of_day_patterns_and_separate_purchase_signal(tmp_path):
    """Time-of-day transition blending works separately from purchase/cart affinity signals."""
    from datetime import datetime as _dt

    engine = BehaviorLearningEngine(
        db_path=tmp_path / "beh_tod.sqlite3",
        mode="production",
        min_total_observations=4,
        min_unique_sessions=2,
        min_candidate_observations=2,
        min_bucket_observations=4,
    )
    morning_ts = _dt(2026, 12, 8, 8, 30).timestamp()
    dinner_ts = _dt(2026, 12, 8, 20, 30).timestamp()

    # Morning visitors from categories -> south_indian_breakfast
    for i in range(5):
        sid = f"cc666666-0000-0000-0000-00000000000{i}"
        engine.register_session(sid, allow_during_pytest=True)
        engine.record_navigation(
            session_id=sid,
            prev_page="categories",
            curr_page="menu_items:south_indian_breakfast",
            section_id="south_indian_breakfast",
            timestamp=morning_ts + i,
        )

    # Dinner visitors from categories -> meals
    for i in range(5):
        sid = f"dd777777-0000-0000-0000-00000000000{i}"
        engine.register_session(sid, allow_during_pytest=True)
        engine.record_navigation(
            session_id=sid,
            prev_page="categories",
            curr_page="menu_items:meals",
            section_id="meals",
            timestamp=dinner_ts + i,
        )

    # Separate purchase signals: North Meals (Limited) & Curd Rice bought in meals
    for i in range(4):
        sid = f"ee888888-0000-0000-0000-00000000000{i}"
        engine.register_session(sid, allow_during_pytest=True)
        engine.record_order_completed(
            session_id=sid,
            validated_items=[{"id": "north_meals_limited", "quantity": 1}],
            total_amount=160.0,
            timestamp=dinner_ts + i,
        )

    pred_morning = engine.predict_next_pages("categories", data_scope="production", now=morning_ts + 60)
    pred_dinner = engine.predict_next_pages("categories", data_scope="production", now=dinner_ts + 60)
    assert pred_morning["predictions"][0]["section_id"] == "south_indian_breakfast"
    assert pred_dinner["predictions"][0]["section_id"] == "meals"

    popular_meals = engine.get_popular_items_for_section("meals", data_scope="production", now=dinner_ts + 60)
    assert popular_meals[0] == "north_meals_limited"
    engine.close()
