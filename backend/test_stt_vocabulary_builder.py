"""
Focused Unit & Regression Tests for Prasadam's Five-Tier Dynamic Whisper Vocabulary,
Deduplication, Protected Token Budgeting, Caching, Token-ID Passing, and Kannada Isolation.
"""

import io
import struct
import time
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import whisper
import whisper.tokenizer
from fastapi.testclient import TestClient

import api
import multilingual_stt_service as stt_mod
from behavior_learning import BehaviorLearningEngine
from menu_data import MENU_STRUCTURE, VALID_SECTION_IDS
from stt_vocabulary_builder import DynamicSTTVocabularyBuilder, TIER_ORDER


def _make_wav_bytes(duration_ms: int = 300, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    num_frames = int(sample_rate * (duration_ms / 1000.0))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * num_frames, *([0] * num_frames)))
    return buf.getvalue()


def test_five_tiers_order_and_215_token_boundary_across_all_screens(tmp_path):
    engine = BehaviorLearningEngine(db_path=tmp_path / "vocab_bounds.sqlite3", mode="test")
    builder = DynamicSTTVocabularyBuilder(learning_engine=engine)
    tok = whisper.tokenizer.get_tokenizer(multilingual=False, language="en", task="transcribe")

    # Test every canonical section, every category, home, cart, clarification, and fallback
    pages = [{"screen": "home"}, {"screen": "categories"}]
    pages.extend({"screen": "subcategories", "category_id": g["id"]} for g in MENU_STRUCTURE)
    pages.extend({"screen": "menu_items", "section_id": sid} for sid in VALID_SECTION_IDS)
    pages.append({"screen": "cart", "cart_items": [{"id": "north_meals_limited", "name": "North Meals (Limited)"}]})
    pages.append({"screen": None})

    for pg in pages:
        meta = builder.build_prompt_with_metadata(**pg, data_scope="production")
        prompt = meta["prompt"]
        expected_ids = tok.encode(" " + prompt.strip())
        assert meta["token_ids"] == expected_ids
        assert meta["token_count"] == len(expected_ids)
        assert meta["char_count"] == len(prompt)
        assert meta["token_count"] <= 215
        assert meta["token_count"] < 223
        assert meta["char_count"] <= 880
        # Verify exact 5-tier sequential placement in assembled text
        cursor = len("Prasadam South and North Indian pure-veg kiosk order. Menu dishes: ")
        for tname in TIER_ORDER:
            for term in meta["tiers"][tname]:
                idx = prompt.index(term, cursor)
                assert idx >= cursor
                cursor = idx + len(term)
        # Verify no partial mid-phrase truncation
        body = prompt.split("Menu dishes: ", 1)[1].rstrip(".")
        assembled_terms = [t for tn in TIER_ORDER for t in meta["tiers"][tn]]
        assert body == ", ".join(assembled_terms)
    engine.close()


def test_protected_allocations_and_cascading_on_curries_with_predictions(tmp_path):
    engine = BehaviorLearningEngine(
        db_path=tmp_path / "vocab_alloc.sqlite3",
        mode="production",
        min_total_observations=5,
        min_unique_sessions=3,
        min_candidate_observations=2,
        min_probability=0.15,
    )
    now = time.time()
    # Record 5 transitions indian_curries -> hot_beverages across 5 unique production sessions
    for i in range(5):
        sid = f"aa111111-0000-0000-0000-00000000000{i}"
        assert engine.register_session(sid, allow_during_pytest=True) == "production"
        engine.record_navigation(
            session_id=sid,
            prev_page="menu_items:indian_curries",
            curr_page="menu_items:hot_beverages",
            category_id="beverages_and_sweets",
            section_id="hot_beverages",
            timestamp=now - 10 + i,
        )

    builder = DynamicSTTVocabularyBuilder(learning_engine=engine)
    meta = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="curries_and_main_course",
        section_id="indian_curries",
        previous_screen="menu_items",
        previous_category_id="indian_breads",
        previous_section_id="indian_breads_roti",
        data_scope="production",
        now=now,
    )

    assert meta["token_count"] <= 215
    assert meta["predictions_used"] is True
    assert meta["tier_tokens"]["current_page"] >= 100
    assert meta["tier_tokens"]["previous_page"] > 0
    assert meta["tier_tokens"]["predicted_next"] > 0
    assert meta["tier_tokens"]["general_speech"] > 0
    assert len(meta["tiers"]["previous_page"]) > 0
    assert len(meta["tiers"]["predicted_next"]) > 0
    assert "one" in meta["tiers"]["general_speech"]
    assert "Curries" in meta["tiers"]["current_page"]
    assert len(meta["excluded_by_tier"]["current_page"]) > 0
    assert meta["excluded_terms"]
    assert "token_budget_exceeded" in meta["exclusion_reasons"] or "char_limit_exceeded" in meta["exclusion_reasons"]

    # Cascading check: on small 'meals' page without predictions, unused Tier 1/3 space flows to Tier 2 & Tier 4
    meta_meals = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        previous_screen="subcategories",
        previous_category_id="meals_and_rice",
        data_scope="production",
        now=now,
    )
    assert meta_meals["tier_tokens"]["current_page"] < 120
    assert meta_meals["tier_tokens"]["remaining_restaurant"] > 0
    assert meta_meals["tier_tokens"]["general_speech"] > 0
    engine.close()


def test_deduplication_normalization_aliases_and_distinct_products(tmp_path):
    engine = BehaviorLearningEngine(db_path=tmp_path / "vocab_dedup.sqlite3", mode="test")
    builder = DynamicSTTVocabularyBuilder(learning_engine=engine)

    built = builder._build_budgeted_prompt(
        prefix="Prasadam South and North Indian pure-veg kiosk order. Menu dishes: ",
        raw_tiers=[
            (
                "current_page",
                [
                    "Masala Dosa",
                    "  masala   dosa  ",          # whitespace + case duplicate
                    "Masala Dosa.",               # trailing punctuation equivalent
                    "Kulcha-Curry",
                    "Kulcha - Curry",             # hyphen spacing duplicate
                    "Bajji / Pakoda",
                    "Bajji/Pakoda",               # slash spacing duplicate
                    "Chef's Special Biriyani",
                    "Chef’s Special Biriyani",    # smart quote equivalent
                    "North Meals (Limited)",
                    "North Meals",                # intentional alias
                    "North Indian Meals",         # intentional alias
                    "Mangalore Bun's",
                    "Mangalore Buns",             # intentional acoustic variant
                    "Idly (1)",
                    "Idly (2)",                   # distinct pack counts
                    "Idly",                       # distinct bare form
                    "Paneer Butter Masala",
                    "Paneer Butter Masala Jain",  # distinct menu product
                ],
            ),
            ("previous_page", ["MASALA DOSA", "Roti"]),
            ("predicted_next", ["roti", "Badam Milk"]),
            ("remaining_restaurant", ["Badam Milk", "Vada"]),
            ("general_speech", ["one", "ONE"]),
        ],
    )

    accepted = [t for tn in TIER_ORDER for t in built["tiers"][tn]]
    # Verify exact deduplication counts and preserved distinct variants
    assert accepted.count("Masala Dosa") == 1
    assert "masala   dosa" not in accepted
    assert "Masala Dosa." not in accepted
    assert "Kulcha - Curry" not in accepted
    assert "Bajji/Pakoda" not in accepted
    assert "Chef’s Special Biriyani" not in accepted
    assert "North Meals (Limited)" in accepted
    assert "North Meals" in accepted
    assert "North Indian Meals" in accepted
    assert "Mangalore Bun's" in accepted
    assert "Mangalore Buns" in accepted
    assert "Idly (1)" in accepted
    assert "Idly (2)" in accepted
    assert "Idly" in accepted
    assert "Paneer Butter Masala" in accepted
    assert "Paneer Butter Masala Jain" in accepted
    assert built["tiers"]["previous_page"] == ["Roti"]
    assert built["tiers"]["predicted_next"] == ["Badam Milk"]
    assert built["tiers"]["remaining_restaurant"] == ["Vada"]
    assert built["tiers"]["general_speech"] == ["one"]
    assert built["exclusion_reasons"].get("duplicate", 0) >= 8
    engine.close()


def test_caching_invalidation_and_scope_isolation(tmp_path):
    engine = BehaviorLearningEngine(
        db_path=tmp_path / "vocab_cache.sqlite3",
        mode="production",
        min_total_observations=3,
        min_unique_sessions=2,
        min_candidate_observations=2,
    )
    builder = DynamicSTTVocabularyBuilder(learning_engine=engine, prediction_cache_ttl_seconds=30.0)
    t0 = time.time()

    # 1. Cold miss -> Warm hit
    m1 = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        data_scope="production",
        now=t0,
    )
    m2 = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        data_scope="production",
        now=t0 + 1.0,
    )
    assert m1["cache_hit"] is False
    assert m2["cache_hit"] is True
    assert m2["prediction_cache_hit"] is True
    assert m2["prompt"] == m1["prompt"]
    assert m2["token_ids"] == m1["token_ids"]

    # 2. TEST vs PRODUCTION cache isolation
    m_test = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        data_scope="test_simulation",
        now=t0 + 1.5,
    )
    assert m_test["cache_hit"] is False
    assert m_test["data_scope"] == "test_simulation"

    # 3. Context change misses & refreshes
    m_dosa = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="south_indian_favourites",
        section_id="dose_special",
        data_scope="production",
        now=t0 + 2.0,
    )
    assert m_dosa["cache_hit"] is False
    assert m_dosa["prompt"] != m1["prompt"]

    # 4. Recording TEST transitions must NOT invalidate PRODUCTION cache or pollute PRODUCTION predictions
    for i in range(4):
        sid = f"test-only-cache-{i}"
        engine.register_session(sid, allow_during_pytest=True)
        engine.record_navigation(
            session_id=sid,
            prev_page="menu_items:meals",
            curr_page="menu_items:dose_special",
            section_id="dose_special",
            timestamp=t0 + 3.0 + i,
        )
    m3_prod = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        data_scope="production",
        now=t0 + 5.0,
    )
    assert m3_prod["cache_hit"] is True
    assert m3_prod["predictions_used"] is False

    # 5. Recording eligible PRODUCTION transitions invalidates PRODUCTION cache immediately
    for i in range(4):
        sid = f"cc777777-0000-0000-0000-00000000000{i}"
        assert engine.register_session(sid, allow_during_pytest=True) == "production"
        engine.record_navigation(
            session_id=sid,
            prev_page="menu_items:meals",
            curr_page="menu_items:hot_beverages",
            section_id="hot_beverages",
            timestamp=t0 + 10.0 + i,
        )
    m4_prod = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        data_scope="production",
        now=t0 + 15.0,
    )
    assert m4_prod["cache_hit"] is False
    assert m4_prod["predictions_used"] is True
    assert m4_prod["prompt"] != m1["prompt"]

    # 6. TTL expiry forces prediction cache refresh
    m5_ttl = builder.build_prompt_with_metadata(
        screen="menu_items",
        category_id="meals_and_rice",
        section_id="meals",
        data_scope="production",
        now=t0 + 60.0,
    )
    assert m5_ttl["prediction_cache_hit"] is False
    engine.close()


def test_whisper_decode_receives_exact_cached_token_ids_and_kannada_stays_untouched(tmp_path):
    engine = BehaviorLearningEngine(db_path=tmp_path / "vocab_decode.sqlite3", mode="test")
    builder = DynamicSTTVocabularyBuilder(learning_engine=engine)
    tok = whisper.tokenizer.get_tokenizer(multilingual=False, language="en", task="transcribe")
    wav_bytes = _make_wav_bytes(duration_ms=400, sample_rate=16000)

    captured_prompts = []

    def spy_decode(model, audio_features, options):
        captured_prompts.append(getattr(options, "prompt", None))
        return whisper.DecodingResult(
            audio_features=audio_features,
            language="en",
            tokens=[],
            text="Indian Curries",
            avg_logprob=-0.1,
            no_speech_prob=0.1,
            temperature=0.0,
            compression_ratio=1.0,
        )

    with patch.object(api, "behavior_learning_engine", engine), \
         patch.object(api, "dynamic_stt_vocab_builder", builder), \
         patch.object(stt_mod.whisper, "decode", side_effect=spy_decode):
        client = TestClient(api.app)
        start = client.post("/session/start").json()
        sid = start["session_id"]

        # Immediate STT right after /session/start uses Home context cleanly
        res0 = client.post("/stt?language=en", headers={"X-Session-ID": sid}, files={"file": ("a.wav", wav_bytes, "audio/wav")})
        assert res0.status_code == 200
        assert isinstance(captured_prompts[-1], list)
        decoded_home = tok.decode(captured_prompts[-1]).strip()
        assert "Meals & Rice" in decoded_home

        # Navigate to indian_curries and call STT twice (second call reuses cached bundle/tokens)
        client.post(
            "/screen",
            json={"session_id": sid, "screen": "menu_items", "category_id": "curries_and_main_course", "section_id": "indian_curries", "seq": 1},
        )
        res1 = client.post("/stt?language=en", headers={"X-Session-ID": sid}, files={"file": ("a.wav", wav_bytes, "audio/wav")})
        res2 = client.post("/stt?language=en", headers={"X-Session-ID": sid}, files={"file": ("a.wav", wav_bytes, "audio/wav")})
        assert res1.status_code == 200 and res2.status_code == 200
        assert captured_prompts[-1] == captured_prompts[-2]
        assert isinstance(captured_prompts[-1], list)
        assert len(captured_prompts[-1]) <= 215
        decoded_curries = tok.decode(captured_prompts[-1]).strip()
        assert "Indian Curries" in decoded_curries
        assert "Curries" in decoded_curries

        # Session isolation: fresh session on home does NOT inherit previous session's curries context
        sid2 = client.post("/session/start").json()["session_id"]
        client.post("/stt?language=en", headers={"X-Session-ID": sid2}, files={"file": ("a.wav", wav_bytes, "audio/wav")})
        assert captured_prompts[-1] != captured_prompts[-2]
        assert "Indian Curries, Mixed Veg Curry" not in tok.decode(captured_prompts[-1])

    # Verify Kannada STT still receives prompt=None / no initial_prompt
    kn_model = MagicMock()
    kn_model.is_multilingual = True
    kn_model.dims.n_mels = 80
    kn_model.device = "cpu"
    kn_model.detect_language.return_value = (None, {"kn": 0.94, "en": 0.04, "hi": 0.02})
    kn_model.transcribe.return_value = {"text": "ಒಂದು ಮಸಾಲೆ ದೋಸೆ", "language": "kn"}
    svc = stt_mod.MultilingualSTTService()
    with patch.object(svc, "get_model", return_value=kn_model), \
         patch.object(stt_mod.whisper, "log_mel_spectrogram", return_value=np.zeros((80, 3000), dtype=np.float32)), \
         patch.object(stt_mod.whisper, "pad_or_trim", side_effect=lambda x, *_: x):
        out_kn = svc.transcribe_audio(
            wav_bytes,
            filename="a.wav",
            language="kn",
            prompt_override="SHOULD NOT APPEAR",
            prompt_tokens_override=[1, 2, 3],
        )
    assert out_kn["success"] is True
    assert "initial_prompt" not in kn_model.transcribe.call_args.kwargs
    engine.close()
