import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import {
  VoiceConversationProvider,
  useVoiceConversation,
  CANONICAL_ENGLISH_GREETING,
} from "./VoiceConversationProvider";
import CompactHeader from "../components/CompactHeader";
import * as voiceService from "../services/voice/voiceService";

vi.mock("../services/voice/voiceService", () => ({
  startListening: vi.fn(),
  stopListening: vi.fn(),
  speak: vi.fn((text, onComplete) => {
    // Simulate async speech completion
    setTimeout(() => onComplete?.(), 50);
  }),
  stopSpeaking: vi.fn(),
  prepareVoiceInput: vi.fn().mockResolvedValue(true),
  primeListeningSession: vi.fn(),
  setInterruptionHandler: vi.fn(),
  stopVoiceSession: vi.fn(),
  updateListeningLanguage: vi.fn(),
  isSpeaking: vi.fn().mockReturnValue(false),
  preloadGreetingAudio: vi.fn(),
  isGreetingPreloaded: vi.fn().mockReturnValue(false),
}));

vi.mock("../services/voice/ttsService", () => ({
  unlockAudio: vi.fn(),
  resumeBlockedAudio: vi.fn((audio, { onStart, onComplete, onError } = {}) => {
    try {
      audio.onplay = () => onStart?.();
      audio.onended = () => onComplete?.();
      audio.onerror = (e) => onError?.(e);
      const p = audio.play();
      if (p && typeof p.then === "function") {
        p.then(() => onStart?.()).catch((e) => onError?.(e));
      }
      return true;
    } catch (e) {
      onError?.(e);
      return false;
    }
  }),
  speakText: vi.fn(),
  stopSpeaking: vi.fn(),
  isSpeaking: vi.fn().mockReturnValue(false),
}));

vi.mock("./CartContext", () => ({
  useCart: () => ({
    syncCart: vi.fn(),
    cart: [],
    itemCount: 0,
    total: 0,
  }),
}));

vi.mock("./UIActionContext", () => ({
  useUIAction: () => ({
    executeUIAction: vi.fn(),
  }),
}));

function TestKioskView() {
  const { startVoiceConversation, voiceActive, voiceState, speakingMessage } =
    useVoiceConversation();

  return (
    <div>
      <CompactHeader />
      <button
        data-testid="start-voice-btn"
        onClick={() => startVoiceConversation()}
      >
        Start Voice
      </button>
      <div data-testid="voice-state">{voiceState}</div>
      <div data-testid="voice-active">{String(voiceActive)}</div>
      <div data-testid="speaking-message">{speakingMessage}</div>
    </div>
  );
}

describe("Prasadam — English-First Initial Greeting", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    localStorage.clear();
  });

  afterEach(() => {
    sessionStorage.clear();
    localStorage.clear();
  });

  it("defines and uses the exact canonical English greeting", () => {
    expect(CANONICAL_ENGLISH_GREETING).toBe(
      "Hello! Welcome to Prasadam. What would you like today?"
    );
  });

  it("plays the exact English greeting through speak() when a new session starts", async () => {
    sessionStorage.setItem("session_id", "session-english-test-1");

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    const startBtn = screen.getByTestId("start-voice-btn");
    await act(async () => {
      startBtn.click();
    });

    expect(voiceService.speak).toHaveBeenCalledTimes(1);
    expect(voiceService.speak).toHaveBeenCalledWith(
      CANONICAL_ENGLISH_GREETING,
      expect.any(Function),
      expect.any(Object)
    );
  });

  it("displays the exact English greeting matching the spoken audio in CompactHeader", async () => {
    sessionStorage.setItem("session_id", "session-display-match-test");

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    const startBtn = screen.getByTestId("start-voice-btn");
    await act(async () => {
      startBtn.click();
    });

    const displayedPillText = document.querySelector(
      ".compact-voice-pill-bar .pill-message-text"
    );
    expect(displayedPillText).toBeTruthy();
    expect(displayedPillText.textContent.trim()).toBe(CANONICAL_ENGLISH_GREETING);
    expect(displayedPillText.getAttribute("lang")).toBeNull();
  });

  it("prevents duplicate greeting playback on component re-renders or subsequent activations", async () => {
    sessionStorage.setItem("session_id", "session-dedup-test-1");

    const { rerender } = render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    const startBtn = screen.getByTestId("start-voice-btn");
    await act(async () => {
      startBtn.click();
    });

    expect(voiceService.speak).toHaveBeenCalledTimes(1);

    // Re-render component tree
    rerender(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    // Attempt to start voice again in same session
    await act(async () => {
      startBtn.click();
    });

    // Still exactly 1 call to speak — duplicate prevented!
    expect(voiceService.speak).toHaveBeenCalledTimes(1);
  });

  it("prevents duplicate playback after UI refresh via sessionStorage persistence", async () => {
    const sessionId = "session-ui-refresh-test";
    sessionStorage.setItem("session_id", sessionId);
    // Simulate UI refresh: session was already greeted prior to reload
    sessionStorage.setItem(`kiosk_greeting_played_${sessionId}`, "true");

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    const startBtn = screen.getByTestId("start-voice-btn");
    await act(async () => {
      startBtn.click();
    });

    // Initial greeting is skipped on UI refresh for the same session!
    expect(voiceService.speak).not.toHaveBeenCalled();
    // Ambient listener is still started
    expect(voiceService.startListening).toHaveBeenCalled();
  });

  it("plays a fresh greeting when a new customer session starts with a different session_id", async () => {
    // Session 1
    sessionStorage.setItem("session_id", "session-customer-A");

    const { unmount } = render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice-btn").click();
    });

    expect(voiceService.speak).toHaveBeenCalledTimes(1);
    expect(voiceService.speak).toHaveBeenCalledWith(
      CANONICAL_ENGLISH_GREETING,
      expect.any(Function),
      expect.any(Object)
    );

    unmount();

    // Session 2: New customer session starts
    sessionStorage.setItem("session_id", "session-customer-B");

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice-btn").click();
    });

    // Called once more for the new session
    expect(voiceService.speak).toHaveBeenCalledTimes(2);
  });

  it("unlocks and automatically plays a blocked greeting on first user touch", async () => {
    sessionStorage.setItem("session_id", "session-autoplay-blocked");
    const mockPlay = vi.fn().mockResolvedValue(undefined);
    const mockAudio = {
      play: mockPlay,
      pause: vi.fn(),
      currentTime: 0,
      onplay: null,
      onended: null,
      onerror: null,
    };

    voiceService.speak.mockImplementationOnce((_text, _onComplete, opts) => {
      opts?.onAutoplayBlocked?.(mockAudio);
    });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice-btn").click();
    });

    // Blocked initially -> session is NOT wrongly marked played yet
    expect(sessionStorage.getItem("kiosk_greeting_played_session-autoplay-blocked")).toBeNull();
    expect(mockPlay).not.toHaveBeenCalled();

    // First user click/touch anywhere in the document unlocks and plays the pending greeting
    await act(async () => {
      document.body.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });

    expect(mockPlay).toHaveBeenCalledTimes(1);
    expect(sessionStorage.getItem("kiosk_greeting_played_session-autoplay-blocked")).toBe("true");
  });

  it("initializes microphone and primes listening callbacks before speaking the greeting", async () => {
    sessionStorage.setItem("session_id", "session-startup-order");
    const callOrder = [];
    let resolveMic;
    voiceService.prepareVoiceInput.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          callOrder.push("prepareVoiceInput");
          resolveMic = resolve;
        })
    );
    voiceService.primeListeningSession.mockImplementationOnce(() => {
      callOrder.push("primeListeningSession");
    });
    voiceService.speak.mockImplementationOnce(() => {
      callOrder.push("speak");
    });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice-btn").click();
    });

    // Greeting must NOT play until mic initialization finishes
    expect(callOrder).toEqual(["prepareVoiceInput"]);
    expect(voiceService.speak).not.toHaveBeenCalled();

    await act(async () => {
      resolveMic(true);
    });

    await waitFor(() => expect(callOrder).toEqual(["prepareVoiceInput", "primeListeningSession", "speak"]));
  });

  it("still plays the greeting and skips priming if microphone initialization fails", async () => {
    sessionStorage.setItem("session_id", "session-mic-fail-greeting");
    let finishGreeting;
    voiceService.prepareVoiceInput.mockRejectedValueOnce(new Error("Mic permission denied"));
    voiceService.speak.mockImplementationOnce((_text, onComplete) => {
      finishGreeting = onComplete;
    });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestKioskView />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice-btn").click();
    });

    await waitFor(() => expect(voiceService.speak).toHaveBeenCalledTimes(1));
    expect(voiceService.primeListeningSession).not.toHaveBeenCalled();

    await act(async () => {
      finishGreeting?.();
    });

    await waitFor(() => expect(screen.getByTestId("voice-state").textContent).toBe("error"));
  });
});
