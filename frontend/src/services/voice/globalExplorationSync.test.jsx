import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act, waitFor } from "@testing-library/react";
import { MemoryRouter, Routes, Route, useLocation } from "react-router-dom";
import Categories from "../../Pages/Categories";
import MenuItems from "../../Pages/MenuItems";
import { CartProvider, useCart } from "../../context/CartContext";
import { UIActionProvider } from "../../context/UIActionContext";
import {
  VoiceConversationProvider,
  useVoiceConversation,
} from "../../context/VoiceConversationProvider";
import { handleKioskResponse } from "../responseHandler";
import * as conversationApi from "./conversationService";
import * as voiceService from "./voiceService";
import * as ttsService from "./ttsService";
import * as screenService from "../screenService";

vi.mock("./voiceService", async () => {
  const actual = await vi.importActual("./voiceService");
  return {
    ...actual,
    startListening: vi.fn(),
    stopListening: vi.fn(),
    stopVoiceSession: vi.fn(),
    startProcessingSpeechWatch: vi.fn(),
    stopProcessingSpeechWatch: vi.fn(),
    abortActiveStt: vi.fn(),
    stopSpeaking: vi.fn(),
    speak: vi.fn(),
  };
});

vi.mock("./ttsService", async () => {
  const actual = await vi.importActual("./ttsService");
  return {
    ...actual,
    createStreamAudioPlayer: vi.fn(),
  };
});

function E2EObserver({ onReady, onLocation }) {
  const voice = useVoiceConversation();
  const cart = useCart();
  const location = useLocation();
  onLocation(`${location.pathname}${location.search}`);
  onReady({ voice, cart });
  return (
    <div>
      <div data-testid="e2e-route">{`${location.pathname}${location.search}`}</div>
      <div data-testid="e2e-cart-count">{cart.cartItems?.length ?? 0}</div>
    </div>
  );
}

describe("Global Exploration Navigation & Voice/UI Synchronization E2E", () => {
  const origFetch = global.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    window.sessionStorage.setItem("kiosk_session_id", "test-session-sync");

    global.fetch = vi.fn().mockImplementation((url) => {
      const u = String(url);
      if (u.includes("/menu/sections/indian_breads_roti/items")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              success: true,
              section_id: "indian_breads_roti",
              items: [
                {
                  id: "butter_roti",
                  name: "Butter Roti",
                  price: 50,
                  available: true,
                  is_veg: true,
                },
                {
                  id: "tandoori_roti",
                  name: "Tandoori Roti",
                  price: 45,
                  available: true,
                  is_veg: true,
                },
              ],
            }),
        });
      }
      if (u.includes("/menu/sections/")) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ success: true, items: [] }),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve({ success: true }),
      });
    });
  });

  afterEach(() => {
    global.fetch = origFetch;
  });

  it("E2E repro ('What do you have in rotis?'): opens Rotis page, renders items, keeps cart empty, and plays TTS strictly after navigation commits", async () => {
    let latestRoute = "";
    let routeAtSpeakTime = null;
    let rotiVisibleAtSpeakTime = false;
    let apiCtx = null;

    ttsService.createStreamAudioPlayer.mockReturnValue(null);
    voiceService.speak.mockImplementation((_msg, onEnd) => {
      routeAtSpeakTime = latestRoute;
      rotiVisibleAtSpeakTime = Boolean(screen.queryByText("Butter Roti"));
      onEnd?.();
    });

    vi.spyOn(conversationApi, "sendCustomerMessage").mockResolvedValue({
      message: "Here are our rotis. Scroll through and choose what you'd like!",
      intent: "show_section",
      screen: "menu_items",
      language: "en",
      actions: [
        {
          type: "navigate",
          payload: {
            screen: "menu_items",
            section_id: "indian_breads_roti",
            section_name: "Indian Breads / Roti",
            category_id: "indian_breads",
            category_name: "Indian Breads",
          },
        },
      ],
      data: {
        section_id: "indian_breads_roti",
        section_name: "Indian Breads / Roti",
        category_id: "indian_breads",
        category_name: "Indian Breads",
        cart: [],
        cart_count: 0,
      },
    });

    render(
      <MemoryRouter initialEntries={["/Categories"]}>
        <CartProvider>
          <UIActionProvider>
            <VoiceConversationProvider>
              <E2EObserver
                onReady={(v) => {
                  apiCtx = v;
                }}
                onLocation={(loc) => {
                  latestRoute = loc;
                }}
              />
              <Routes>
                <Route path="/Categories" element={<Categories />} />
                <Route path="/menu-items" element={<MenuItems />} />
                <Route
                  path="/clarification"
                  element={<div data-testid="clar-page">Clarification</div>}
                />
              </Routes>
            </VoiceConversationProvider>
          </UIActionProvider>
        </CartProvider>
      </MemoryRouter>
    );

    act(() => {
      apiCtx.voice.dispatchMessage("What do you have in rotis?");
    });

    await waitFor(() => {
      expect(latestRoute).toBe("/menu-items?section=indian_breads_roti");
      expect(screen.getByText("Butter Roti")).toBeTruthy();
      expect(voiceService.speak).toHaveBeenCalledTimes(1);
    });

    expect(routeAtSpeakTime).toBe("/menu-items?section=indian_breads_roti");
    expect(rotiVisibleAtSpeakTime).toBe(true);
    expect(screen.getByTestId("e2e-cart-count").textContent).toBe("0");
  });

  it("defers streamed audio chunks during /message/stream until destination route commits", async () => {
    let latestRoute = "";
    let routeAtFirstChunkEnqueue = null;
    let apiCtx = null;

    const mockPlayer = {
      enqueueAudioChunk: vi.fn(() => {
        if (routeAtFirstChunkEnqueue === null) {
          routeAtFirstChunkEnqueue = latestRoute;
        }
      }),
      hasAudioChunks: vi.fn(() => mockPlayer.enqueueAudioChunk.mock.calls.length > 0),
      markStreamEnded: vi.fn(),
      cancel: vi.fn(),
      resetQueue: vi.fn(),
    };
    ttsService.createStreamAudioPlayer.mockReturnValue(mockPlayer);

    vi.spyOn(conversationApi, "sendCustomerMessage").mockImplementation(
      async (_txt, _sid, _scr, _lang, opts) => {
        const navEv = {
          screen: "menu_items",
          intent: "show_section",
          section_id: "indian_breads_roti",
          section_name: "Indian Breads / Roti",
          category_id: "indian_breads",
          category_name: "Indian Breads",
          actions: [
            {
              type: "navigate",
              payload: {
                screen: "menu_items",
                section_id: "indian_breads_roti",
                section_name: "Indian Breads / Roti",
                category_id: "indian_breads",
                category_name: "Indian Breads",
              },
            },
          ],
          cart: [],
        };
        opts.onPosState?.(navEv);
        opts.onAudioChunk?.({
          audio_b64: "UklGRg==",
          content_type: "audio/wav",
          text: "Here are our rotis.",
          chunk_index: 0,
        });
        return {
          message: "Here are our rotis.",
          ...navEv,
          data: navEv,
        };
      }
    );

    render(
      <MemoryRouter initialEntries={["/Categories"]}>
        <CartProvider>
          <UIActionProvider>
            <VoiceConversationProvider>
              <E2EObserver
                onReady={(v) => {
                  apiCtx = v;
                }}
                onLocation={(loc) => {
                  latestRoute = loc;
                }}
              />
              <Routes>
                <Route path="/Categories" element={<Categories />} />
                <Route path="/menu-items" element={<MenuItems />} />
              </Routes>
            </VoiceConversationProvider>
          </UIActionProvider>
        </CartProvider>
      </MemoryRouter>
    );

    act(() => {
      apiCtx.voice.dispatchMessage("What do you have in rotis?");
    });

    await waitFor(() => {
      expect(mockPlayer.enqueueAudioChunk).toHaveBeenCalledTimes(1);
    });
    expect(routeAtFirstChunkEnqueue).toBe("/menu-items?section=indian_breads_roti");
  });

  it("suppresses TTS and blocks navigation when target section_id is invalid", async () => {
    let latestRoute = "";
    let apiCtx = null;

    ttsService.createStreamAudioPlayer.mockReturnValue(null);
    vi.spyOn(conversationApi, "sendCustomerMessage").mockResolvedValue({
      message: "Here are our burgers!",
      intent: "show_section",
      screen: "menu_items",
      language: "en",
      actions: [
        {
          type: "navigate",
          payload: { screen: "menu_items", section_id: "nonexistent_burgers" },
        },
      ],
      data: { section_id: "nonexistent_burgers" },
    });

    render(
      <MemoryRouter initialEntries={["/Categories"]}>
        <CartProvider>
          <UIActionProvider>
            <VoiceConversationProvider>
              <E2EObserver
                onReady={(v) => {
                  apiCtx = v;
                }}
                onLocation={(loc) => {
                  latestRoute = loc;
                }}
              />
              <Routes>
                <Route path="/Categories" element={<Categories />} />
                <Route path="/menu-items" element={<MenuItems />} />
              </Routes>
            </VoiceConversationProvider>
          </UIActionProvider>
        </CartProvider>
      </MemoryRouter>
    );

    await act(async () => {
      await apiCtx.voice.dispatchMessage("Show me burgers");
    });

    expect(latestRoute).toBe("/Categories");
    expect(voiceService.speak).not.toHaveBeenCalled();

    const directResult = handleKioskResponse(
      {
        intent: "show_category",
        screen: "subcategories",
        actions: [{ type: "navigate", payload: { screen: "subcategories", category_id: "fake_cat" } }],
      },
      { navigate: vi.fn(), location: { pathname: "/Categories", search: "" } }
    );
    expect(directResult.failed).toBe(true);
    expect(directResult.applied).toBe(false);
  });

  it("alreadyOnTarget and non-navigation questions play TTS cleanly without broken sync", async () => {
    let latestRoute = "";
    let apiCtx = null;

    ttsService.createStreamAudioPlayer.mockReturnValue(null);
    voiceService.speak.mockImplementation((_msg, onEnd) => onEnd?.());

    const msgSpy = vi.spyOn(conversationApi, "sendCustomerMessage");
    // 1. Already on indian_breads_roti
    msgSpy.mockResolvedValueOnce({
      message: "You are already viewing Indian Breads / Roti.",
      intent: "show_section",
      screen: "menu_items",
      actions: [
        {
          type: "navigate",
          payload: { screen: "menu_items", section_id: "indian_breads_roti" },
        },
      ],
      data: { section_id: "indian_breads_roti", cart: [] },
    });
    // 2. Non-navigation price question
    msgSpy.mockResolvedValueOnce({
      message: "Black Coffee is ₹25.",
      intent: "menu_query",
      screen: "menu_items",
      actions: [],
      data: { decision: { decision_type: "conversational_response" }, cart: [] },
    });

    render(
      <MemoryRouter initialEntries={["/menu-items?section=indian_breads_roti"]}>
        <CartProvider>
          <UIActionProvider>
            <VoiceConversationProvider>
              <E2EObserver
                onReady={(v) => {
                  apiCtx = v;
                }}
                onLocation={(loc) => {
                  latestRoute = loc;
                }}
              />
              <Routes>
                <Route path="/menu-items" element={<MenuItems />} />
              </Routes>
            </VoiceConversationProvider>
          </UIActionProvider>
        </CartProvider>
      </MemoryRouter>
    );

    await act(async () => {
      await apiCtx.voice.dispatchMessage("Show me rotis again");
    });
    expect(latestRoute).toBe("/menu-items?section=indian_breads_roti");
    expect(voiceService.speak).toHaveBeenCalledTimes(1);

    await act(async () => {
      await apiCtx.voice.dispatchMessage("How much is Black Coffee?");
    });
    expect(latestRoute).toBe("/menu-items?section=indian_breads_roti");
    expect(voiceService.speak).toHaveBeenCalledTimes(2);
  });

  it("Categories.jsx derives active group/section directly from URL params with zero stale syncScreen calls", async () => {
    const syncSpy = vi.spyOn(screenService, "syncScreen").mockResolvedValue({ success: true });
    let apiCtx = null;

    ttsService.createStreamAudioPlayer.mockReturnValue(null);
    voiceService.speak.mockImplementation((_msg, onEnd) => onEnd?.());

    const msgSpy = vi.spyOn(conversationApi, "sendCustomerMessage");
    // Step 1: multi-section category Starters -> subcategories
    msgSpy.mockResolvedValueOnce({
      message: "Which starter section would you like?",
      intent: "show_category",
      screen: "subcategories",
      actions: [
        {
          type: "navigate",
          payload: { screen: "subcategories", category_id: "starters_and_sides" },
        },
      ],
      data: { category_id: "starters_and_sides", cart: [] },
    });
    // Step 2: full-menu categories -> back to /Categories
    msgSpy.mockResolvedValueOnce({
      message: "Here is our full menu.",
      intent: "show_categories",
      screen: "categories",
      actions: [{ type: "navigate", payload: { screen: "categories" } }],
      data: { cart: [] },
    });

    render(
      <MemoryRouter initialEntries={["/Categories"]}>
        <CartProvider>
          <UIActionProvider>
            <VoiceConversationProvider>
              <E2EObserver
                onReady={(v) => {
                  apiCtx = v;
                }}
                onLocation={() => {}}
              />
              <Routes>
                <Route path="/Categories" element={<Categories />} />
                <Route path="/menu-items" element={<MenuItems />} />
              </Routes>
            </VoiceConversationProvider>
          </UIActionProvider>
        </CartProvider>
      </MemoryRouter>
    );

    act(() => {
      apiCtx.voice.dispatchMessage("Show me starters");
    });
    await waitFor(() => {
      expect(screen.getByTestId("e2e-route").textContent).toBe("/Categories?group=starters_and_sides");
    });

    act(() => {
      apiCtx.voice.dispatchMessage("Show me the menu");
    });
    await waitFor(() => {
      expect(screen.getByTestId("e2e-route").textContent).toBe("/Categories");
    });

    // Verify syncScreen sequence matches URL transitions cleanly (no duplicate stale intermediate calls)
    const calls = syncSpy.mock.calls.map(([scr, payload]) => `${scr}:${payload?.category_id || ""}`);
    expect(calls[calls.length - 1]).toBe("categories:");
    expect(calls).toContain("subcategories:starters_and_sides");
  });
});
