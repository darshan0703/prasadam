import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { Home } from "./Home";
import {
  VoiceConversationProvider,
  useVoiceConversation,
  CANONICAL_ENGLISH_GREETING,
} from "../context/VoiceConversationProvider";
import * as api from "../services/api";
import * as voiceService from "../services/voice/voiceService";
import * as ttsService from "../services/voice/ttsService";

const mockNavigate = vi.fn();
vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual("react-router-dom");
  return {
    ...actual,
    useNavigate: () => mockNavigate,
  };
});

const mockClearCart = vi.fn();
vi.mock("../context/CartContext", () => ({
  useCart: () => ({
    clearCart: mockClearCart,
    cart: [],
    itemCount: 0,
    total: 0,
  }),
}));

vi.mock("../context/UIActionContext", () => ({
  useUIAction: () => ({
    executeUIAction: vi.fn(),
  }),
}));

vi.mock("../services/voice/voiceService", () => ({
  startListening: vi.fn(),
  stopListening: vi.fn(),
  speak: vi.fn((text, onComplete) => {
    setTimeout(() => onComplete?.(), 20);
  }),
  stopSpeaking: vi.fn(),
  prepareVoiceInput: vi.fn().mockResolvedValue(true),
  setInterruptionHandler: vi.fn(),
  stopVoiceSession: vi.fn(),
  updateListeningLanguage: vi.fn(),
  isSpeaking: vi.fn().mockReturnValue(false),
  isListening: vi.fn().mockReturnValue(false),
  preloadGreetingAudio: vi.fn(),
  unlockAudio: vi.fn(),
}));

vi.mock("../services/voice/ttsService", () => ({
  unlockAudio: vi.fn(),
  resumeBlockedAudio: vi.fn(),
  speakText: vi.fn(),
  stopSpeaking: vi.fn(),
  isSpeaking: vi.fn().mockReturnValue(false),
  preloadGreetingAudio: vi.fn(),
}));

function VoiceStateProbe() {
  const { voiceActive, voiceState, speakingMessage } = useVoiceConversation();
  return (
    <div data-testid="voice-probe">
      <span data-testid="probe-active">{String(voiceActive)}</span>
      <span data-testid="probe-state">{voiceState}</span>
      <span data-testid="probe-speaking">{speakingMessage}</span>
    </div>
  );
}

describe("Welcome Screen — Touch to Start Activation Trigger Contract", () => {
  let getUserMediaSpy;

  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    localStorage.clear();

    if (!navigator.mediaDevices) {
      navigator.mediaDevices = {};
    }
    getUserMediaSpy = vi.fn().mockResolvedValue({
      getTracks: () => [{ stop: vi.fn() }],
    });
    navigator.mediaDevices.getUserMedia = getUserMediaSpy;
  });

  afterEach(() => {
    sessionStorage.clear();
    localStorage.clear();
  });

  it("1. Rendering the Welcome screen does not play audio", () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <VoiceConversationProvider>
          <Home />
          <VoiceStateProbe />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    // Verify speak was never called
    expect(voiceService.speak).not.toHaveBeenCalled();
    expect(ttsService.speakText).not.toHaveBeenCalled();
    expect(screen.getByTestId("probe-speaking").textContent).toBe("");
    expect(screen.getByTestId("probe-state").textContent).toBe("idle");
  });

  it("2. Rendering the Welcome screen does not request microphone access", () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <VoiceConversationProvider>
          <Home />
          <VoiceStateProbe />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    expect(getUserMediaSpy).not.toHaveBeenCalled();
    expect(voiceService.prepareVoiceInput).not.toHaveBeenCalled();
    expect(voiceService.startListening).not.toHaveBeenCalled();
  });

  it("3. No greeting preload or voice listener starts before the button is pressed", () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <VoiceConversationProvider>
          <Home />
          <VoiceStateProbe />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    // Verify no greeting preload occurred
    expect(voiceService.preloadGreetingAudio).not.toHaveBeenCalled();
    expect(ttsService.preloadGreetingAudio).not.toHaveBeenCalled();

    // Verify voice listener is completely idle
    expect(voiceService.startListening).not.toHaveBeenCalled();
    expect(screen.getByTestId("probe-active").textContent).toBe("false");
    expect(screen.getByTestId("probe-state").textContent).toBe("idle");

    // Verify no customer session exists
    expect(sessionStorage.getItem("session_id")).toBeNull();
    expect(localStorage.getItem("session_id")).toBeNull();
  });

  it("4. Pressing Touch to Start activates the cashier and starts the greeting", async () => {
    const mockSessionId = "fresh-session-uuid-789";
    vi.spyOn(api, "startSession").mockResolvedValueOnce({
      success: true,
      session_id: mockSessionId,
      message: "Welcome to Prasadam",
    });

    render(
      <MemoryRouter initialEntries={["/"]}>
        <VoiceConversationProvider>
          <Home />
          <VoiceStateProbe />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    const touchBtn = screen.getByRole("button", { name: /touch to start/i });

    await act(async () => {
      fireEvent.click(touchBtn);
    });

    // Step A: Audio unlock called synchronously inside gesture
    expect(voiceService.unlockAudio).toHaveBeenCalled();

    // Step B: Cart cleared
    expect(mockClearCart).toHaveBeenCalled();

    // Step C: Fresh backend session created and stored
    expect(api.startSession).toHaveBeenCalledTimes(1);
    expect(sessionStorage.getItem("session_id")).toBe(mockSessionId);
    expect(localStorage.getItem("session_id")).toBe(mockSessionId);

    // Step D: Microphone & voice services activated
    expect(voiceService.prepareVoiceInput).toHaveBeenCalled();

    // Step E: Welcome greeting spoken exactly once with canonical English greeting
    expect(voiceService.speak).toHaveBeenCalledTimes(1);
    expect(voiceService.speak).toHaveBeenCalledWith(
      CANONICAL_ENGLISH_GREETING,
      expect.any(Function),
      expect.objectContaining({ isGreeting: true })
    );

    // Step F: Navigates to Categories
    await waitFor(() => {
      expect(mockNavigate).toHaveBeenCalledWith("/Categories");
    });
  });

  it("5. Refreshing or returning to Welcome does not automatically activate the cashier", async () => {
    // Simulate previous session existed
    sessionStorage.setItem("session_id", "stale-prior-session");
    localStorage.setItem("session_id", "stale-prior-session");

    const { rerender } = render(
      <MemoryRouter initialEntries={["/"]}>
        <VoiceConversationProvider>
          <Home />
          <VoiceStateProbe />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    // On mount/landing on Welcome screen:
    // Stale session is reset and cleared
    expect(sessionStorage.getItem("session_id")).toBeNull();
    expect(localStorage.getItem("session_id")).toBeNull();

    // Voice session is explicitly stopped
    expect(voiceService.stopVoiceSession).toHaveBeenCalled();

    // No greeting is played
    expect(voiceService.speak).not.toHaveBeenCalled();
    expect(voiceService.prepareVoiceInput).not.toHaveBeenCalled();
    expect(voiceService.startListening).not.toHaveBeenCalled();
    expect(screen.getByTestId("probe-active").textContent).toBe("false");

    // Simulate page refresh / re-render
    rerender(
      <MemoryRouter initialEntries={["/"]}>
        <VoiceConversationProvider>
          <Home />
          <VoiceStateProbe />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    // Still completely idle
    expect(voiceService.speak).not.toHaveBeenCalled();
    expect(voiceService.startListening).not.toHaveBeenCalled();
    expect(screen.getByTestId("probe-active").textContent).toBe("false");
    expect(screen.getByRole("button", { name: /touch to start/i })).toBeTruthy();
  });

  it("6. Failed session creation leaves the cashier inactive", async () => {
    vi.spyOn(api, "startSession").mockRejectedValueOnce(
      new Error("Network connection failed")
    );

    render(
      <MemoryRouter initialEntries={["/"]}>
        <VoiceConversationProvider>
          <Home />
          <VoiceStateProbe />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    const touchBtn = screen.getByRole("button", { name: /touch to start/i });

    await act(async () => {
      fireEvent.click(touchBtn);
    });

    // Error displayed on Welcome screen
    await waitFor(() => {
      expect(screen.getByText("Network connection failed")).toBeTruthy();
    });

    // Did NOT navigate
    expect(mockNavigate).not.toHaveBeenCalled();

    // Microphone was NOT activated and greeting was NOT started
    expect(voiceService.speak).not.toHaveBeenCalled();
    expect(voiceService.prepareVoiceInput).not.toHaveBeenCalled();
    expect(voiceService.startListening).not.toHaveBeenCalled();

    // Session ID is NOT stored
    expect(sessionStorage.getItem("session_id")).toBeNull();
    expect(localStorage.getItem("session_id")).toBeNull();

    // Cashier remains inactive, retry button available
    expect(screen.getByTestId("probe-active").textContent).toBe("false");
    expect(screen.getByRole("button", { name: /retry/i })).toBeTruthy();
  });
});
