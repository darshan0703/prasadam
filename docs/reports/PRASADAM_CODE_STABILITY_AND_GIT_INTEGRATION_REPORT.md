# PRASADAM — Code Stability & Git Integration Report

**Date:** 2026-12-30  
**Repository:** `/Users/darshan/Theatom-prasadam` (`https://github.com/darshan0703/prasadam.git`)  
**Review Type:** Strictly **static code review** (no unit tests, integration tests, end-to-end tests, benchmarks, hardware tests, or runtime experiments were executed).

---

## 1. Executive Summary

A full static code review was performed across all uncommitted PRASADAM changes on branch `feat/incremental-qwen-prefill` (base commit `3c26d6c`, synchronized with `main` and `origin/main`), together with related voice, STT vocabulary, and session lifecycle modules.

- **Overall static stability assessment:** **Structurally coherent, with targeted lifecycle and default-path risks that warrant follow-up before claiming production readiness.** Core safety invariants (deterministic backend cart/pricing execution, backend `prompt` token budget <= 215 < 223, single shared playback-aware barge-in pipeline, and non-blocking Whisper inference locking) are intact in source code.
- **No Critical crash/data-loss defects** were identified in static inspection.
- **One High-risk resource-leak bug** introduced by the diff (`recorderService.js` partial audio timers not cleared in `cleanupRecorder()` or before re-arming in `notifySpeechStarted()`) was **fixed minimally and safely** during this review.
- **Three High-risk items** were intentionally left unchanged (changing them would alter runtime behavior without executing tests) and are documented below with exact file/line references.
- **Whisper vocabulary compression** was **NOT implemented**, per explicit instruction; the safe future insertion point is documented in Section 6.
- **No tests, benchmarks, or runtime experiments were executed.** Runtime stability and physical kiosk behavior are **not claimed** as verified.

---

## 2. Git State Before This Work

- **Active branch:** `feat/incremental-qwen-prefill` at `3c26d6c` (`Merge branch 'perf/two-second-cashier' into main`)
- **Local `main` vs `origin/main`:** `0` ahead / `0` behind (after `git fetch origin`; both at `3c26d6c`)
- **Local `HEAD` vs `main`:** `0` ahead / `0` behind (`3c26d6c`)
- **Remote:** `origin https://github.com/darshan0703/prasadam.git`
- **Existing other branches:** `perf/two-second-cashier` (`a691d22`), `release/qwen-pos-integration` (`17a1886`)
- **Modified tracked files (17 files, `2273 insertions, 173 deletions` before review fix):**
  - `backend/ai_prompts.py`
  - `backend/api.py`
  - `backend/cashier_tools.py`
  - `backend/conversation_memory.py`
  - `backend/conversation_service.py`
  - `backend/model_adapter.py`
  - `backend/multilingual_stt_service.py`
  - `backend/test_pos_add_confirmation_safety.py`
  - `backend/test_tool_calling_cashier.py`
  - `backend/tts_service.py`
  - `frontend/src/context/VoiceConversationGreeting.test.jsx`
  - `frontend/src/context/VoiceConversationProvider.jsx`
  - `frontend/src/services/voice/conversationService.js`
  - `frontend/src/services/voice/englishVoicePipeline.test.jsx`
  - `frontend/src/services/voice/recorderService.js`
  - `frontend/src/services/voice/voiceService.js`
  - `frontend/src/services/voice/whisperService.js`
- **Untracked PRASADAM files (included in integration):**
  - `backend/partial_transcript_gate.py`
  - `backend/test_incremental_qwen_prefill.py`
- **Unrelated untracked local file (explicitly EXCLUDED from commit):**
  - `LM_STUDIO_REMOTE_ACCESS.md` (personal MacBook LM Studio LAN setup documentation; not part of PRASADAM application code; left untouched on disk)
- **Secret scan:** Scanned full git diffs and untracked PRASADAM files for API key/token patterns (`gsk_`, `sk-lm-`, `AIza`, `AQ.`, `PRIVATE KEY`, hardcoded `PASSWORD=`/`API_KEY=`) — **zero matches**. `backend/.env` is gitignored and untouched.
- **TODO/FIXME/debug scan:** Zero added `TODO`, `FIXME`, `HACK`, `XXX`, `console.log`, `print(`, or `debugger` statements across the entire diff.

---

## 3. Files Inspected

### Direct Read / Full Diff Inspected
- `frontend/src/context/VoiceConversationProvider.jsx` (1782 lines)
- `frontend/src/services/voice/voiceService.js` (1200 lines)
- `frontend/src/services/voice/voiceCalibrationConfig.js` (214 lines)
- `frontend/src/services/voice/ttsService.js` (1040 lines)
- `frontend/src/services/voice/recorderService.js` (596 lines pre-fix)
- `frontend/src/services/voice/whisperService.js` (diff + callers)
- `frontend/src/services/voice/conversationService.js` (diff)
- `frontend/src/Pages/Home.jsx` (248 lines)
- `frontend/src/services/voice/vadService.js` (targeted grep of barge-in/playback hooks)
- `frontend/src/context/VoiceConversationGreeting.test.jsx` (diff)
- `frontend/src/services/voice/englishVoicePipeline.test.jsx` (diff)
- `backend/stt_vocabulary_builder.py` (940 lines)
- `backend/multilingual_stt_service.py` (488 lines)
- `backend/partial_transcript_gate.py` (297 lines)
- `backend/test_incremental_qwen_prefill.py` (103 lines)
- `backend/api.py` (lifespan, session start/end, `/stt`, `/stt/partial`, diff)
- `backend/conversation_service.py` (diff + prompt parity section)
- `backend/conversation_memory.py` (diff)
- `.gitignore` (anchored `reports/` to `/reports/` so tracked `docs/reports/` is not ignored while local session `./reports/` remains ignored)
- `backend/ai_prompts.py` (diff)
- `backend/cashier_tools.py` (diff)
- `backend/model_adapter.py` (diff)
- `backend/tts_service.py` (diff)
- `backend/test_pos_add_confirmation_safety.py` (diff)
- `backend/test_tool_calling_cashier.py` (diff)
- `.agents/skills/llm-semantic-option-resolution/SKILL.md` (mandatory NLU rule review)
- `README.md`, `PERFORMANCE_REPORT.md`, `docs/INTERACTION_ARCHIVE_PIPELINE.md` (staleness check)

---

## 4. Architecture & Execution-Flow Review

### Scope of Uncommitted Changes
1. **Startup greeting with playback-aware barge-in:** `VoiceConversationProvider.jsx` now awaits `voiceService.prepareVoiceInput()` before calling `primeListeningSession(...)` and `voiceService.speak(..., { isGreeting: true })`. `voiceService.js` removed the old `isGreetingSpeaking()` suppression in `registerSpeechStartListener` and `startPlaybackMonitoring`, unifying greeting interruption onto the existing playback-aware VAD pipeline (no duplicate VAD or mic pipeline introduced).
2. **Incremental partial transcription & read-only Qwen prefill (feature-flagged):** Adds `backend/partial_transcript_gate.py` (`LocalAgreement-2` stable-prefix gating supporting English & Kannada Unicode), `POST /stt/partial` (`backend/api.py`), `ModelAdapter.prefill_with_tools` (`max_tokens=0`, `cache_prompt=True`, never executes tools), `PrasadamConversationEngine.prefill_partial_turn` (gated by `PRASADAM_INCREMENTAL_PREFILL_ENABLED`, default `"false"`), and frontend partial snapshot emission in `recorderService.js`, `whisperService.js`, `conversationService.js`, and `voiceService.js`.
3. **First-request STT prefill diagnostics:** `backend/api.py` adds SHA-256-hashed session tracking (`_first_stt_diag_seen`) and `[STT_FIRST_PREFILL_DIAG]` logging; `multilingual_stt_service.py` accepts optional `diag_out` and adds `self._inference_lock` around Whisper calls to protect mutable PyTorch KV-cache hooks.
4. **Hybrid multi-item confirmation + clarification & universal category-context scoping:** `ai_prompts.py`, `conversation_service.py`, `conversation_memory.py`, and `cashier_tools.py` separate deterministic POS-committed add confirmations from Round 2 LLM clarification-only prompts, compact `product_knowledge` provenance bloat strictly for the LLM view (leaving authoritative tool outputs intact), omit unverified Round 1 plaintext on tool-less retries, expose `section_ids`/`category_ids` in `project_clarification_for_llm`, and prevent silent global fallback on auto-locked clarification/browse scopes.
5. **Local Kokoro ONNX artifact resolution:** `backend/tts_service.py` adds `_resolve_local_kokoro_artifacts()` with bounded-chunk SHA-256 verification against the offline `onnxvoice` catalog to work around `pykokoro 0.10.13` referencing a dropped `r4` distribution.

### Compliance with `llm-semantic-option-resolution`
- No new synonym, alias, phrase, or regex natural-language interpretation dictionaries were added.
- `partial_transcript_gate.py` performs only structural token-prefix stability (`LocalAgreement-2`) and script-range length heuristics (`\u0c80-\u0cff`) to decide *when* to trigger a read-only prefill — never intent classification or state mutation.
- Cart confirmation text (`_collect_committed_added_entries`, `build_deterministic_cart_confirmation_prefix`) reads strictly from backend-committed `pos_operations` / `ui_actions`, never LLM prose.

---

## 5. Startup Greeting & Barge-In Findings

1. **Uses existing playback-aware barge-in pipeline:** Confirmed. `voiceService.js:110-114` and `voiceService.js:972` route greeting playback through the same `startPlaybackMonitoring()` → `_runCaptureLoop({ allowDuringPlayback: true })` → `vadService.startVoiceDetection()` pipeline used for assistant replies. No second VAD or mic stream was created.
2. **Initialization order:** Confirmed in `VoiceConversationProvider.jsx:1501-1526`: `await voiceService.prepareVoiceInput()` completes before `primeListeningSession(...)`, which runs before `voiceService.speak(greetingText, ..., { isGreeting: true })`.
3. **Mic failure handling:** If `prepareVoiceInput()` throws, `micInitFailed` is captured, `primeListeningSession()` is skipped, greeting audio still plays, and `onComplete` (`1563-1568`) transitions cleanly to `voiceState = "error"` with `errorMessage`.
4. **Epoch & stale callback protection:** `startVoiceConversation` checks `startSessionEpoch !== activeSessionEpochRef.current || !voiceEnabledRef.current || !isMountedRef.current` after awaiting `prepareVoiceInput()` (`1508-1515`) and inside `onComplete`, `onStart`, `onAutoplayBlocked`, and `onError`.
5. **Cancellation & repeated interruptions:** `onSustainedBargeIn` (`voiceService.js:798`) is guarded by `bargeInCommitted`; `sttSubmissionInFlight` blocks duplicate submissions within an epoch; `abortActiveStt()` now also calls `abortActivePartialStt()` (`voiceService.js:184-185`).
6. **Gaps observed (documented in Section 9):**
   - `startVoiceConversation` validates greeting callbacks using `activeSessionEpochRef` rather than `welcomeGreetingTokenRef` (unlike `playStartupGreeting`), and does not set `startupGreetingInFlightRef.current = true` (`VoiceConversationProvider.jsx:1544-1556`).
   - `markGreetingPlayed(sessionId)` runs before `voiceService.speak(...)` and is only rolled back in `onAutoplayBlocked`, not in `onError` (`VoiceConversationProvider.jsx:1544, 1600-1609`).
   - `recorderService.js` leaked partial audio timers on `cleanupRecorder()` and repeated `notifySpeechStarted()` calls (**fixed** in Section 10).
   - `ttsService.js:440-441` emits `notifySpeechStart()` before awaiting an uncached `/tts` fetch; `resumePausedPlayback()` (`139-145`) lacks a `requestId` guard on `.catch()`.

---

## 6. Whisper & STT Vocabulary Findings

1. **Static & fallback initialization:** `PRASADAM_ENGLISH_ACOUSTIC_PROMPT` is built via `dynamic_stt_vocab_builder.build_fallback_prompt()` and pre-tokenized at import (`multilingual_stt_service.py:55-58`).
2. **Dynamic vocabulary construction:** Five-tier architecture (`current_page`, `previous_page`, `predicted_next`, `remaining_restaurant`, `general_speech`) with pre-deduplication (`_deduplicate_tiers`, `stt_vocabulary_builder.py:346-367`), protected quotas (`120 / 35 / 35 / 15`), and Pass 2 cascading overflow.
3. **Token budget & retention limit:** `DEFAULT_MAX_PROMPT_CHARS = 880`, `DEFAULT_MAX_PROMPT_TOKENS = 215` (<= Whisper's `n_text_ctx // 2 - 1 = 223`). Note that the sum of protected tier quotas (`120+35+35+15 = 205`) plus `_PREFIX` (~16 tokens) exceeds `215`; Pass 1 correctly clamps `allowed_total_now = max(base_tokens, self._max_tokens - later_reserved)` (`stt_vocabulary_builder.py:402-406`), so prompts remain safely under `223` when the tokenizer is loaded, though `current_page` absorbs the squeeze whenever all protected tiers are populated.
4. **Actual Whisper tokenizer usage:** `stt_vocabulary_builder.py:296-300` initializes `whisper.tokenizer.get_tokenizer(multilingual=False, language="en", task="transcribe")` and `tokenize_prompt()` prefixes `" "` (`323`), matching `DecodingTask._get_initial_tokens`. Pre-tokenized IDs are passed *only* when `not is_ml_model` (`small.en`) and `decode_lang == "en"` (`multilingual_stt_service.py:312-322`). Non-English decoding (`kn`, etc.) receives `None`.
5. **Fallback & multilingual diagnostic caveat:** If `self._tokenizer` fails to load, `count_prompt_tokens()` falls back to `len(stripped.split())` (`stt_vocabulary_builder.py:335`), which can undercount BPE tokens. On the multilingual `base` model (`is_multilingual=True`), `diag_out["passed_token_count"]` (`multilingual_stt_service.py:342, 425`) and `api.py:2330` report counts from the English-only (`small.en`) tokenizer — approximate, not exact, for multilingual decoding.
6. **Cache & invalidation:** Bounded LRU caches (`max_entries = 512`) are keyed by `page_key`, `data_scope`, `scope_rev`, `cart_sig`, `clar_sig`, `catalogue_version`, `max_chars`, `max_tokens`. `invalidate_caches()` (`stt_vocabulary_builder.py:309`) has zero callers (acceptable for static startup menus; future runtime menu edits must invoke it).
7. **Diagnostic logging & privacy:** `_first_stt_diag_seen` hashes session IDs with SHA-256 truncated to 12 hex chars (`api.py:2140-2143`) and logs menu/screen/prompt metadata only (no raw customer transcript or PII). `session_start_screen` (`api.py:2211`) is inferred (`"home" if sess_meta else None`) rather than recorded directly.
8. **Safe insertion point for future Whisper vocabulary compression (NOT IMPLEMENTED):**
   - Do **not** alter `multilingual_stt_service.py`, `api.py`, or cache key logic.
   - Insert any future token/word deduplication or compression strictly inside `backend/stt_vocabulary_builder.py` **between `_deduplicate_tiers()` (`lines 346-367`) and Pass 1 token budgeting in `_build_budgeted_prompt()` (`lines 369-496`)** (or within `_derive_acoustic_variants()` for variant emission).
   - Requirements when implemented later: preserve exact distinct menu quantities (e.g., `Idly (1)` vs `Idly (2)`), ensure `tier_tokens` and `excluded_by_tier` diagnostics measure the final compressed prompt accurately, and clear `_fallback_cache` via `invalidate_caches()`.

---

## 7. Backend Lifecycle Findings

- **Lifespan (`api.py:86-119`):** Spawns two daemon threads (`_warm` for Kokoro/Whisper/LLM prefix warmup and `menu_postgres_store.ensure_synced_best_effort`). Shutdown closes `behavior_event_store` and `interaction_archive` with `timeout=2.0`, without joining `_warm` (acceptable for daemon threads, though mid-load exit is possible on abrupt shutdown).
- **Whisper locking (`multilingual_stt_service.py:69, 213, 474`):** `self._inference_lock` prevents concurrent PyTorch forward-hook corruption on shared Whisper model instances; `transcribe_partial_audio()` uses non-blocking `acquire(blocking=False)` so partials skip cleanly when Whisper is busy.
- **Unconditional `/stt/partial` transcription (HIGH — left unchanged):** `api.py:2370-2416` runs `transcribe_partial_audio()` *before* checking `PRASADAM_INCREMENTAL_PREFILL_ENABLED` (default `"false"` in `conversation_service.py:3057`), while `voiceService.js:344` always emits partial snapshots on non-barge-in turns. Final `/stt` can therefore block behind an unneeded partial Whisper CPU decode even when incremental prefill is disabled.
- **Session cleanup gap:** `partial_transcript_gate.clear(session_id)` (`partial_transcript_gate.py:286`) has no callers in `start_session()` (`api.py:341`) or `end_session_outcome()` (`api.py:2499`). Bounded by LRU (`max_utterances=256`), so no unbounded memory leak, though stale parity metadata could theoretically linger if a session ID is reused.
- **Shared HTTP session concurrency:** `ModelAdapter.prefill_with_tools()` (`model_adapter.py:2585`) calls `self._get_http_session().post(...)`, which may run concurrently with `/message` requests; `requests.Session` is not strictly guaranteed thread-safe across concurrent threads.

---

## 8. Frontend Lifecycle Findings

- **Effect cleanup:** `VoiceConversationProvider.jsx:276-295` resets `isMountedRef.current = false`, cancels in-flight turns, and stops voice session on unmount if voice was enabled. `pendingAudio` gesture listeners (`1358-1373`) cleanly remove all four event listeners.
- **No duplicate `interruptionHandler` listeners:** Bound in `useEffect` (`1254-1260`) and unbound on cleanup with `setInterruptionHandler(null)`.
- **Navigation/startup timing (`Home.jsx:72-78` & `Categories.jsx:34`):** `Home.jsx` calls `startVoiceConversation()` without `await` immediately before `navigate("/Categories")`; `Categories.jsx` invokes `startVoiceConversation()` again, guarded by `voiceEnabledRef.current || isStartingRef.current`.
- **Fragile ref ordering (`VoiceConversationProvider.jsx:1138-1140`):** `buildListeningHandlers` binds `rearm` to `listenForCustomerRef.current?.start?.(opts)` from the prior ref snapshot; safe when `useEffect` (`1223-1229`) has run, immediately overwritten in `listenForCustomer` (`1198-1205`).
- **Pre-existing large files:** `cashier_tools.py` (4552), `conversation_service.py` (3641), `model_adapter.py` (2640), `api.py` (2587), `VoiceConversationProvider.jsx` (1782), `voiceService.js` (1200). Noted for maintainability; no speculative refactoring performed.

---

## 9. Risk-Classified Findings

### Critical
*None identified during static inspection.*

### High
| ID | File & Line | Issue | Status |
| :--- | :--- | :--- | :--- |
| H1 | `frontend/src/services/voice/recorderService.js:459-462, 576-596` | `notifySpeechStarted()` created `partialTimer`/`partialIntervalTimer` without clearing prior timers; `cleanupRecorder()` never cleared `partialTimer`, `partialIntervalTimer`, or `currentOnPartialAudio`. | **FIXED** |
| H2 | `backend/api.py:2370-2416` & `backend/conversation_service.py:3057` | `POST /stt/partial` executes CPU Whisper inference (`transcribe_partial_audio`) *before* checking `PRASADAM_INCREMENTAL_PREFILL_ENABLED` (default `"false"`), and `voiceService.js:344` sends partial WAV uploads unconditionally on non-barge-in turns — risking final `/stt` blocking on `_inference_lock`. | Open (intentional) |
| H3 | `frontend/src/context/VoiceConversationProvider.jsx:1544-1565, 1237` | `startVoiceConversation` validates greeting callbacks against `activeSessionEpochRef` rather than `welcomeGreetingTokenRef` (unlike `playStartupGreeting`) and does not set `startupGreetingInFlightRef.current = true`; `markGreetingPlayed()` is not rolled back in `onError`. | Open (intentional) |
| H4 | `backend/api.py:341, 2499` & `backend/partial_transcript_gate.py:286` | `partial_transcript_gate.clear(session_id)` is never called on session start/end, allowing stale prefill parity metadata if a session ID is ever reused (LRU-bounded to 256 utterances). | Open (intentional) |

### Medium
| ID | File & Line | Issue |
| :--- | :--- | :--- |
| M1 | `backend/stt_vocabulary_builder.py:329-335` | `count_prompt_tokens()` falls back to whitespace word count if `self._tokenizer` fails to load, which can undercount BPE tokens relative to Whisper's 223-token limit. |
| M2 | `backend/multilingual_stt_service.py:342, 425` & `backend/api.py:2330` | `passed_token_count` / `whisper_token_count` use the `small.en` (`multilingual=False`) tokenizer even when diagnosing the multilingual `base` model (approximate count). |
| M3 | `backend/stt_vocabulary_builder.py:402-406` | Protected tier quotas (`120+35+35+15=205`) plus `_PREFIX` (~16) exceed `215`; Pass 1 stays safely under `223` via `later_reserved`, squeezing `current_page` when all protected tiers are full. |
| M4 | `backend/model_adapter.py:2585` | `prefill_with_tools()` shares `self._get_http_session()` (`requests.Session`) across threads when `/stt/partial` overlaps `/message`; `cancel_check` is only checked before `post()`, not mid-request. |
| M5 | `backend/multilingual_stt_service.py:461-485` | `transcribe_partial_audio()` reuses the full decode path including `temperature=0.4` retry (`371-379`); type hint `prompt_override: Optional[str]` differs from `Union[str, List[int]]`. |
| M6 | `frontend/src/services/voice/ttsService.js:139-145, 440-441` | `notifySpeechStart()` fires before uncached `/tts` network fetch completes; `resumePausedPlayback()` lacks a `requestId` guard on `.catch()`. |
| M7 | `frontend/src/services/voice/voiceService.js:948-969` | `primeListeningSession()` clears `stopping`/`sessionActive` without checking concurrent teardown (protected at caller level by `startSessionEpoch`). |
| M8 | `backend/tts_service.py:175-232` | `self._local_artifacts` is accessed without a dedicated lock (safe under `initialize()` lock, minor risk if `_build_kokoro_config` is called unlocked). |
| M9 | `backend/api.py:111-116` | Lifespan daemon warmup thread is not joined at shutdown (safe for daemon, possible mid-load termination). |

### Low
| ID | File & Line | Issue |
| :--- | :--- | :--- |
| L1 | `backend/api.py:2211` | `diagnostic_inputs.session_start_screen` is inferred (`"home" if sess_meta else None`) rather than recorded explicitly. |
| L2 | `backend/stt_vocabulary_builder.py:309` | `invalidate_caches()` has zero callers (menu data is static at startup). |
| L3 | `backend/cashier_tools.py:1210` | Inline import `from ingredient_knowledge import resolve_active_ingredient_ids` inside hot search loop. |
| L4 | `backend/ai_prompts.py:364` | `max(1, int(qty))` assumes validated numeric payload from deterministic `ui_actions`. |
| L5 | `frontend/src/context/VoiceConversationProvider.jsx:1138-1140` | `buildListeningHandlers` reads prior `listenForCustomerRef.current?.start` before `listenForCustomer` overwrites it. |
| L6 | `frontend/src/services/voice/voiceService.js:1096-1097` | Minor indentation-only diff on `isFailureTeardown`. |
| L7 | Multiple files | Pre-existing source files exceed the 800-line soft maintainability ceiling (`cashier_tools.py`, `conversation_service.py`, `model_adapter.py`, `api.py`, `VoiceConversationProvider.jsx`, `voiceService.js`). |

---

## 10. Issues Fixed During This Review

- **H1 — `frontend/src/services/voice/recorderService.js`:** Extracted `clearPartialTimers({ clearCallback = false })` and called it:
  1. At the start of partial timer arming in `notifySpeechStarted()` (prevents duplicate `setInterval` leaks if called twice).
  2. In `stopRecording()` with `{ clearCallback: true }` (replaces inline clearing).
  3. In `cleanupRecorder()` with `{ clearCallback: true }` (eliminates timer/callback leak on direct cleanup / error paths).
  - Net diff: `+17 / -9` lines. No behavioral change to normal capture, VAD, or Whisper paths.

---

## 11. Issues Intentionally Left Unchanged

- **Whisper vocabulary compression:** Explicitly deferred per task instructions (safe insertion point documented in Section 6).
- **H2 (`/stt/partial` default-off gating), H3 (`startVoiceConversation` greeting token/rollback), H4 (`partial_transcript_gate.clear()` on session start/end):** Left unchanged to avoid altering runtime behavior without executing tests.
- **M1–M9, L1–L7:** Non-critical hardening/cleanup items deferred to a dedicated tested follow-up PR.
- **Model selection, decoding settings, vocabulary priorities, UI layout, and PRASADAM backend `.env`:** Untouched.

---

## 12. Test Status

- **Tests executed during this task:** **NONE.**  
  `No tests, benchmarks or runtime experiments were executed as requested.`
- **Historical test files updated/added in the reviewed diff (NOT executed here):**
  - `backend/test_pos_add_confirmation_safety.py` (+598 lines: hybrid add+clarify, unfulfilled items, cross-category interruption, compact tool output, tool-less retry, category-context scoping, LLM projection)
  - `backend/test_tool_calling_cashier.py` (updated expectations for strict scoped active-section search with no silent global fallback)
  - `backend/test_incremental_qwen_prefill.py` (new, 103 lines: `PartialTranscriptGate` & `prefill_with_tools` mocked unit tests)
  - `frontend/src/context/VoiceConversationGreeting.test.jsx` (+72 lines: startup mic/prime/speak order & mic-failure fallback)
  - `frontend/src/services/voice/englishVoicePipeline.test.jsx` (+156 lines: playback-aware greeting monitoring, sustained barge-in, passive backchannel resume)
- Historical benchmark figures previously documented in `PERFORMANCE_REPORT.md` pertain only to commit `8ddfae9` / `perf/two-second-cashier` and do **not** reflect the uncommitted changes integrated here.

---

## 13. Remaining Physical Hardware & Runtime Verification Requirements

Before deploying to the physical kiosk, run and verify:
1. Automated test suites (`pytest` for backend, `vitest` for frontend) — especially the updated tests in Section 12.
2. Live startup greeting barge-in on physical kiosk speakers + mic (echo rejection vs. sustained customer interruption vs. short passive backchannel `"mm-hm"`).
3. Behavior of `POST /stt/partial` CPU contention on real speech > 1.2s with `PRASADAM_INCREMENTAL_PREFILL_ENABLED=false` (default) and `=true`.
4. First-turn `[STT_FIRST_PREFILL_DIAG]` log output on both `small.en` and multilingual `base` models.
5. Local Kokoro ONNX offline initialization with `_resolve_local_kokoro_artifacts()` on a cold start without internet access.
6. Multi-turn cross-category interruption during active clarification with real Qwen 3.5 4B tool calling.
7. Mic permission denial and mic disconnect/reconnect recovery during greeting playback.

---

## 14. Final Git Commit Information

- **Working branch:** `feat/incremental-qwen-prefill`
- **Commit message:** `fix: stabilize startup voice interruption and document STT prefill`
- **Commit hash:** Recorded by Git in the commit containing this report (and reported in the final response).
- **Excluded unrelated files:** `LM_STUDIO_REMOTE_ACCESS.md` (untracked personal file; left untouched on disk).
- **Excluded secrets/artifacts:** `backend/.env` and all `.gitignore` entries remained unstaged and uncommitted.

---

## 15. Push and Merge Status

*Pending remote confirmation immediately after committing this report — final push result, merge status into `main`, and final `main` commit hash are recorded in the final task response.*

---

## 16. Final List of Files Integrated into `main`

- `.gitignore` (anchored `reports/` to `/reports/` so tracked `docs/reports/` is not ignored while local session `./reports/` remains ignored)
- `backend/ai_prompts.py`
- `backend/api.py`
- `backend/cashier_tools.py`
- `backend/conversation_memory.py`
- `backend/conversation_service.py`
- `backend/model_adapter.py`
- `backend/multilingual_stt_service.py`
- `backend/partial_transcript_gate.py`
- `backend/test_incremental_qwen_prefill.py`
- `backend/test_pos_add_confirmation_safety.py`
- `backend/test_tool_calling_cashier.py`
- `backend/tts_service.py`
- `docs/reports/PRASADAM_CODE_STABILITY_AND_GIT_INTEGRATION_REPORT.md`
- `frontend/src/context/VoiceConversationGreeting.test.jsx`
- `frontend/src/context/VoiceConversationProvider.jsx`
- `frontend/src/services/voice/conversationService.js`
- `frontend/src/services/voice/englishVoicePipeline.test.jsx`
- `frontend/src/services/voice/recorderService.js`
- `frontend/src/services/voice/voiceService.js`
- `frontend/src/services/voice/whisperService.js`
