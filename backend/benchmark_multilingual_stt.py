#!/usr/bin/env python3
"""
Repeatable Non-Mutating Multilingual STT Benchmark Harness for Prasadam (M2 Mac).

Evaluates local Whisper models (`base.en` baseline, `base`, `small`) across:
- Native Bengaluru Kannada (synthesized offline via macOS `Soumya` kn_IN)
- Indian English (synthesized offline via macOS `Rishi` en_IN)
- Mixed Kannada-English code-switched utterances (`Soumya` / mixed phrases)
- Short commands, numbers/quantities, negation, corrections, speaking speeds, and additive noise

NOTE: Because no recorded customer WAV corpus exists in the repo, this harness uses
offline TTS-synthesized 16 kHz mono WAV fixtures in `/tmp/prasadam_stt_bench`
(clearly labeled as synthetic audio; live microphone testing is still required).
Does NOT mutate live carts, orders, or sessions.
"""

from __future__ import annotations

import argparse
import math
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import whisper


SAMPLES: List[Dict[str, Any]] = [
    # --- Indian English ---
    {"id": "en_order_1", "category": "english", "expected_lang": "en", "voice": "Rishi", "rate": 175,
     "text": "Give me two masala dosas."},
    {"id": "en_remove_1", "category": "english", "expected_lang": "en", "voice": "Rishi", "rate": 175,
     "text": "Remove one Black Coffee."},
    {"id": "en_negation_1", "category": "english", "expected_lang": "en", "voice": "Rishi", "rate": 175,
     "text": "No sugar, I do not want idli."},
    {"id": "en_correction_1", "category": "english", "expected_lang": "en", "voice": "Rishi", "rate": 175,
     "text": "Actually make it three ghee roast dosas instead of two."},
    {"id": "en_short_1", "category": "english", "expected_lang": "en", "voice": "Rishi", "rate": 175,
     "text": "Checkout."},
    {"id": "en_fast_1", "category": "english", "expected_lang": "en", "voice": "Rishi", "rate": 215,
     "text": "Add two Filter Coffee and one Vada."},

    # --- Native Kannada ---
    {"id": "kn_order_1", "category": "kannada", "expected_lang": "kn", "voice": "Soumya", "rate": 175,
     "text": "ಎರಡು ಮಸಾಲೆ ದೋಸೆ ಕೊಡಿ."},
    {"id": "kn_order_2", "category": "kannada", "expected_lang": "kn", "voice": "Soumya", "rate": 175,
     "text": "ಒಂದು ಬಿಸಿ ಕಾಫಿ ಕೊಡಿ."},
    {"id": "kn_negation_1", "category": "kannada", "expected_lang": "kn", "voice": "Soumya", "rate": 175,
     "text": "ಬೇಡ, ತೆಗೆದುಹಾಕಿ."},
    {"id": "kn_number_1", "category": "kannada", "expected_lang": "kn", "voice": "Soumya", "rate": 155,
     "text": "ಮೂರು ಇಡ್ಲಿ ಮತ್ತು ಎರಡು ವಡೆ ಕೊಡಿ."},
    {"id": "kn_fast_1", "category": "kannada", "expected_lang": "kn", "voice": "Soumya", "rate": 210,
     "text": "ಬಿಲ್ ಕೊಡಿ, ಚೆಕ್ಔಟ್ ಮಾಡಿ."},

    # --- Mixed Kannada + English ---
    {"id": "mix_1", "category": "mixed", "expected_lang": "kn", "voice": "Soumya", "rate": 175,
     "text": "ಒಂದು Black Coffee ಕೊಡಿ."},
    {"id": "mix_2", "category": "mixed", "expected_lang": "kn", "voice": "Soumya", "rate": 175,
     "text": "Two masala dosa ಬೇಕು."},
    {"id": "mix_3", "category": "mixed", "expected_lang": "kn", "voice": "Soumya", "rate": 175,
     "text": "No sugar ಹಾಕಿ."},
    {"id": "mix_4", "category": "mixed", "expected_lang": "kn", "voice": "Soumya", "rate": 175,
     "text": "ಇನ್ನೊಂದು coffee add ಮಾಡಿ."},
    {"id": "mix_5", "category": "mixed", "expected_lang": "kn", "voice": "Soumya", "rate": 175,
     "text": "Black Coffee remove ಮಾಡಿ."},
]


def percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (pct / 100.0)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return round(s[lo], 1)
    return round(s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo), 1)


def _generate_audio_fixtures(out_dir: Path, include_noise: bool = True) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    fixtures: List[Dict[str, Any]] = []
    rng = np.random.default_rng(42)

    for sample in SAMPLES:
        wav_path = out_dir / f"{sample['id']}.wav"
        if not wav_path.exists():
            aiff_path = out_dir / f"{sample['id']}.aiff"
            subprocess.run(
                ["say", "-v", sample["voice"], "-r", str(sample["rate"]), "-o", str(aiff_path), sample["text"]],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(aiff_path),
                 "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
                check=True,
                capture_output=True,
            )
            aiff_path.unlink(missing_ok=True)

        fixtures.append({**sample, "wav_path": wav_path, "noisy": False})

        if include_noise and sample["id"] in {"en_order_1", "kn_order_1", "mix_1"}:
            noisy_path = out_dir / f"{sample['id']}_noisy.wav"
            if not noisy_path.exists():
                audio, sr = sf.read(str(wav_path), dtype="float32")
                rms = float(np.sqrt(np.mean(audio ** 2))) or 0.05
                # Add synthetic café-band ambient floor (~14 dB SNR)
                noise = rng.normal(0.0, rms * 0.20, size=audio.shape).astype(np.float32)
                mixed = np.clip(audio + noise, -1.0, 1.0)
                sf.write(str(noisy_path), mixed, sr, subtype="PCM_16")
            fixtures.append({**sample, "id": f"{sample['id']}_noisy", "wav_path": noisy_path, "noisy": True})

    return fixtures


def _transcribe_with_auto_lang(
    model: whisper.Whisper,
    audio_float32: np.ndarray,
    *,
    force_language: Optional[str] = None,
    initial_prompt: Optional[str] = None,
    prompt_mode: str = "en_only",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    detected_lang = force_language
    lang_prob: Optional[float] = None
    method = "forced" if force_language else "whisper_auto"

    if force_language is None and model.is_multilingual:
        mel = whisper.log_mel_spectrogram(audio_float32, model.dims.n_mels, padding=whisper.audio.N_SAMPLES)
        mel_seg = whisper.pad_or_trim(mel, whisper.audio.N_FRAMES).to(model.device)
        if next(model.parameters()).dtype == torch.float16:
            mel_seg = mel_seg.half()
        _, probs = model.detect_language(mel_seg)
        detected_lang = max(probs, key=probs.get)
        lang_prob = round(float(probs[detected_lang]), 4)
        lang_to_use = detected_lang
    elif not model.is_multilingual:
        detected_lang = "en"
        lang_to_use = "en"
        method = "english_only_model"
    else:
        lang_to_use = force_language

    effective_prompt = (
        initial_prompt
        if (prompt_mode == "always" or (prompt_mode == "en_only" and lang_to_use == "en"))
        else None
    )

    result = model.transcribe(
        audio_float32,
        language=lang_to_use,
        fp16=(model.device.type == "mps"),
        temperature=0.0,
        condition_on_previous_text=False,
        initial_prompt=effective_prompt,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "text": (result.get("text") or "").strip(),
        "detected_language": result.get("language") or detected_lang,
        "language_probability": lang_prob,
        "language_detection_method": method,
        "latency_ms": round(elapsed_ms, 1),
    }


def benchmark_model(
    model_name: str,
    fixtures: List[Dict[str, Any]],
    *,
    device: str = "cpu",
    initial_prompt: Optional[str] = None,
    prompt_mode: str = "en_only",
) -> Dict[str, Any]:
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t_load0 = time.perf_counter()
    model = whisper.load_model(model_name, device=device)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # Cold first inference (1st utterance)
    first_audio, _ = sf.read(str(fixtures[0]["wav_path"]), dtype="float32")
    cold_res = _transcribe_with_auto_lang(
        model,
        first_audio,
        force_language=("en" if model_name.endswith(".en") else None),
        initial_prompt=initial_prompt,
        prompt_mode=prompt_mode,
    )

    rows: List[Dict[str, Any]] = []
    warm_latencies: List[float] = []
    for fx in fixtures:
        audio, _ = sf.read(str(fx["wav_path"]), dtype="float32")
        res = _transcribe_with_auto_lang(
            model,
            audio,
            force_language=("en" if model_name.endswith(".en") else None),
            initial_prompt=initial_prompt,
            prompt_mode=prompt_mode,
        )
        warm_latencies.append(res["latency_ms"])
        rows.append({
            "id": fx["id"],
            "category": fx["category"],
            "noisy": fx["noisy"],
            "expected": fx["text"],
            "expected_lang": fx["expected_lang"],
            "actual": res["text"],
            "detected_lang": res["detected_language"],
            "prob": res["language_probability"],
            "latency_ms": res["latency_ms"],
        })

    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    summary_cat: Dict[str, Any] = {}
    for cat, cat_rows in by_cat.items():
        lang_ok = sum(1 for r in cat_rows if r["detected_lang"] == r["expected_lang"])
        lats = [r["latency_ms"] for r in cat_rows]
        summary_cat[cat] = {
            "count": len(cat_rows),
            "lang_match": f"{lang_ok}/{len(cat_rows)}",
            "p50_ms": percentile(lats, 50),
            "p95_ms": percentile(lats, 95),
        }

    del model
    return {
        "model": model_name,
        "device": device,
        "load_ms": round(load_ms, 1),
        "cold_first_ms": cold_res["latency_ms"],
        "rss_delta_mb": round(max(0, rss_after - rss_before) / (1024 * 1024), 1),
        "warm_p50_ms": percentile(warm_latencies, 50),
        "warm_p95_ms": percentile(warm_latencies, 95),
        "categories": summary_cat,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["base.en", "base", "small"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prompt-mode", choices=["en_only", "always", "none"], default="en_only")
    parser.add_argument("--no-noise", action="store_true")
    args = parser.parse_args()

    out_dir = Path("/tmp/prasadam_stt_bench")
    fixtures = _generate_audio_fixtures(out_dir, include_noise=not args.no_noise)
    prompt = "Prasadam South Indian restaurant kiosk: Masala Dosa, Ghee Roast, Black Coffee, Filter Coffee, Idli, Vada."

    print(f"Prepared {len(fixtures)} synthetic WAV fixtures in {out_dir}")
    for mname in args.models:
        try:
            report = benchmark_model(
                mname,
                fixtures,
                device=args.device,
                initial_prompt=prompt,
                prompt_mode=args.prompt_mode,
            )
        except Exception as exc:
            print(f"\n=== MODEL {mname} (device={args.device}) FAILED: {exc!r} ===")
            continue

        print(f"\n=== MODEL {report['model']} (device={report['device']}) ===")
        print(
            f"load_ms={report['load_ms']} cold_first_ms={report['cold_first_ms']} "
            f"warm_p50_ms={report['warm_p50_ms']} warm_p95_ms={report['warm_p95_ms']} "
            f"rss_delta_mb={report['rss_delta_mb']}"
        )
        for cat, cs in report["categories"].items():
            print(f"  {cat}: {cs}")
        for r in report["rows"]:
            print(
                f"  [{r['id']}] lang={r['detected_lang']}(exp={r['expected_lang']}, p={r['prob']}) "
                f"{r['latency_ms']}ms | exp='{r['expected']}' | act='{r['actual']}'"
            )


if __name__ == "__main__":
    main()
