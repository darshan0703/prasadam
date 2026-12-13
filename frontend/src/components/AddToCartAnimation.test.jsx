import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import { MemoryRouter, Routes, Route, useNavigate } from "react-router-dom";
import { CartProvider, useCart } from "../context/CartContext";
import SectionItemsView from "./SectionItemsView";
import CartSummaryDock from "./CartSummaryDock";
import AddToCartAnimation from "./AddToCartAnimation";
import { applyTurnResponseState, createTurnDispatcherFactory } from "../context/voiceTurnHelpers";
import { findSectionById } from "../data/prasadamMenuStructure";

const testItems = [
  {
    id: "masala_dosa",
    name: "Masala Dosa",
    price: 90,
    image: "/menu-items/masala_dosa.jpg",
    available: true,
    is_veg: true,
  },
  {
    id: "black_coffee",
    name: "Black Coffee",
    price: 30,
    image: "/menu-items/black_coffee.jpg",
    available: true,
    is_veg: true,
  },
];

function KioskHarness({ section }) {
  const navigate = useNavigate();
  const { syncCart, schedulePostFeedbackNavigation } = useCart();

  return (
    <div>
      <AddToCartAnimation />
      <Routes>
        <Route
          path="/menu-items"
          element={
            <div>
              <SectionItemsView section={section} />
              <CartSummaryDock />
            </div>
          }
        />
        <Route
          path="/Categories"
          element={
            <div>
              <div data-testid="categories-dest">Categories Page</div>
              <CartSummaryDock />
            </div>
          }
        />
      </Routes>
      <button
        type="button"
        data-testid="go-categories"
        onClick={() => navigate("/Categories")}
      >
        Nav Categories
      </button>
      <button
        type="button"
        data-testid="simulate-voice-add"
        onClick={() => {
          const dispatchers = createTurnDispatcherFactory(navigate, () => {});
          applyTurnResponseState(
            {
              success: true,
              intent: "add_to_cart",
              screen: "categories",
              data: {
                cart: [
                  { id: "masala_dosa", name: "Masala Dosa", price: 90, quantity: 1, subtotal: 90 },
                ],
              },
              actions: [{ type: "navigate", payload: { screen: "categories" } }],
            },
            {
              syncCart,
              syncClarification: () => {},
              createTurnDispatchers: dispatchers,
              location: { pathname: "/menu-items", search: "?section=south_indian_breakfast" },
              interactionId: "vx_test_1",
              schedulePostFeedbackNavigation,
            }
          );
        }}
      >
        Voice Add
      </button>
    </div>
  );
}

describe("AddToCartAnimation & Navigation-Safe Feedback Suite", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("1 & 3. Successful touch addition triggers flying animation, dock expansion, and reflects backend qty in stepper", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const section = findSectionById("south_indian_breakfast");
    let serverCart = [];
    global.fetch = vi.fn().mockImplementation((url, opts = {}) => {
      if (String(url).includes("/cart/add")) {
        const body = JSON.parse(opts.body);
        serverCart = [{ id: body.item_id, name: body.name, price: 90, quantity: 1, subtotal: 90 }];
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ success: true, cart: serverCart }),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve({ success: true, items: testItems }),
      });
    });

    render(
      <MemoryRouter initialEntries={["/menu-items?section=south_indian_breakfast"]}>
        <CartProvider>
          <KioskHarness section={section} />
        </CartProvider>
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByText("Masala Dosa")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /Add Masala Dosa to order tray/i }));

    await waitFor(() => {
      expect(screen.getByTestId("add-to-cart-animation-layer")).toBeTruthy();
      expect(screen.getByTestId("flying-cart-item-masala_dosa")).toBeTruthy();
      expect(screen.getByRole("group", { name: /Quantity selector for Masala Dosa/i })).toBeTruthy();
    });

    // Advance ~650ms so food arrives and dock transforms into confirmation panel
    act(() => {
      vi.advanceTimersByTime(650);
    });

    expect(screen.getByTestId("cart-added-confirmation")).toBeTruthy();
    expect(screen.getByText("Added to your order")).toBeTruthy();
    expect(screen.getByText("× 1")).toBeTruthy();
  });

  it("2. Failed backend addition (HTTP 500 or network failure) never triggers animation, dock expansion, or stepper change", async () => {
    const section = findSectionById("south_indian_breakfast");
    global.fetch = vi.fn().mockImplementation((url) => {
      if (String(url).includes("/cart/add")) {
        return Promise.resolve({
          ok: false,
          status: 500,
          json: () => Promise.resolve({ detail: "Inventory service unavailable" }),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve({ success: true, items: testItems }),
      });
    });

    render(
      <MemoryRouter initialEntries={["/menu-items?section=south_indian_breakfast"]}>
        <CartProvider>
          <KioskHarness section={section} />
        </CartProvider>
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByText("Masala Dosa")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /Add Masala Dosa to order tray/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert").textContent).toContain("Inventory service unavailable");
    });

    expect(screen.queryByTestId("add-to-cart-animation-layer")).toBeNull();
    expect(screen.queryByTestId("cart-added-confirmation")).toBeNull();
    expect(screen.getByRole("button", { name: /Add Masala Dosa to order tray/i })).toBeTruthy();
    expect(screen.getByText("TRAY EMPTY")).toBeTruthy();
  });

  it("4. Rapid duplicate taps on the same item are guarded so /cart/add is sent only once while pending", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const section = findSectionById("south_indian_breakfast");
    let resolveAdd;
    let addCalls = 0;

    global.fetch = vi.fn().mockImplementation((url) => {
      if (String(url).includes("/cart/add")) {
        addCalls += 1;
        return new Promise((res) => {
          resolveAdd = res;
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve({ success: true, items: testItems }),
      });
    });

    render(
      <MemoryRouter initialEntries={["/menu-items?section=south_indian_breakfast"]}>
        <CartProvider>
          <KioskHarness section={section} />
        </CartProvider>
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByText("Masala Dosa")).toBeTruthy());

    const addBtn = screen.getByRole("button", { name: /Add Masala Dosa to order tray/i });
    fireEvent.click(addBtn);
    fireEvent.click(addBtn);
    fireEvent.click(addBtn);

    expect(addCalls).toBe(1);
    await waitFor(() => expect(screen.getByText("ADDING...")).toBeTruthy());

    await act(async () => {
      resolveAdd({
        ok: true,
        json: () =>
          Promise.resolve({
            success: true,
            cart: [{ id: "masala_dosa", name: "Masala Dosa", price: 90, quantity: 1, subtotal: 90 }],
          }),
      });
    });

    act(() => {
      vi.advanceTimersByTime(650);
    });
    await waitFor(() => expect(screen.getByTestId("cart-added-confirmation")).toBeTruthy());
  });

  it("5 & 6. Animation and CartSummaryDock confirmation survive route navigation and clean up cleanly", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const section = findSectionById("south_indian_breakfast");

    global.fetch = vi.fn().mockImplementation((url) => {
      if (String(url).includes("/cart/add")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              success: true,
              cart: [{ id: "masala_dosa", name: "Masala Dosa", price: 90, quantity: 1, subtotal: 90 }],
            }),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve({ success: true, items: testItems }),
      });
    });

    render(
      <MemoryRouter initialEntries={["/menu-items?section=south_indian_breakfast"]}>
        <CartProvider>
          <KioskHarness section={section} />
        </CartProvider>
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByText("Masala Dosa")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /Add Masala Dosa to order tray/i }));

    await waitFor(() => expect(screen.getByTestId("flying-cart-item-masala_dosa")).toBeTruthy());

    // Immediately navigate before flight or expansion finishes (unmounting product card!)
    fireEvent.click(screen.getByTestId("go-categories"));
    expect(screen.getByTestId("categories-dest")).toBeTruthy();

    // Global flight survives route change, then dock opens on destination page when flight lands
    expect(screen.getByTestId("flying-cart-item-masala_dosa")).toBeTruthy();
    act(() => {
      vi.advanceTimersByTime(760);
    });
    expect(screen.getByTestId("cart-added-confirmation")).toBeTruthy();

    // Advance past full 2s hold + 350ms collapse
    act(() => {
      vi.advanceTimersByTime(1400);
    });

    expect(screen.queryByTestId("flying-cart-item-masala_dosa")).toBeNull();
    expect(screen.queryByTestId("cart-added-confirmation")).toBeNull();
  });

  it("7, 8 & 10. Voice addition triggers feedback without double HTTP mutation and navigates once after collapse", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const section = findSectionById("south_indian_breakfast");
    let fetchUrls = [];

    global.fetch = vi.fn().mockImplementation((url) => {
      fetchUrls.push(String(url));
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve({ success: true, items: testItems }),
      });
    });

    render(
      <MemoryRouter initialEntries={["/menu-items?section=south_indian_breakfast"]}>
        <CartProvider>
          <KioskHarness section={section} />
        </CartProvider>
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByText("Masala Dosa")).toBeTruthy());
    fetchUrls = [];

    // Trigger simulated backend voice response (contains updated cart + navigation to Categories)
    fireEvent.click(screen.getByTestId("simulate-voice-add"));

    // No duplicate client POST /cart/add happened
    expect(fetchUrls.filter((u) => u.includes("/cart/add"))).toHaveLength(0);
    expect(screen.getByTestId("flying-cart-item-masala_dosa")).toBeTruthy();

    act(() => {
      vi.advanceTimersByTime(650);
    });
    expect(screen.getByTestId("cart-added-confirmation")).toBeTruthy();

    // Still on menu-items during confirmation hold before collapse completes
    expect(screen.queryByTestId("categories-dest")).toBeNull();

    // Advance past full ~2s confirmation + collapse window -> executes pending navigation once
    act(() => {
      vi.advanceTimersByTime(1500);
    });

    expect(screen.getByTestId("categories-dest")).toBeTruthy();
    expect(screen.getByTestId("cart-summary-dock").textContent).toContain("1 item added");
  });

  it("9 & 11. Multiple concurrent additions keep separate flights & missing target/card never blocks navigation", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const navFn = vi.fn();

    function MultiAddHarness() {
      const { triggerAddFeedback, schedulePostFeedbackNavigation, flightQueue, dockExpansion } = useCart();
      return (
        <div>
          <AddToCartAnimation />
          <button
            type="button"
            data-testid="multi-add"
            onClick={() => {
              triggerAddFeedback({ item: testItems[0], quantityAdded: 1, sourceRect: null });
              triggerAddFeedback({ item: testItems[1], quantityAdded: 2, sourceRect: null });
              schedulePostFeedbackNavigation(() => navFn("/Categories"), {
                delayMs: 800,
                signature: "multi_nav",
              });
            }}
          >
            Multi Add
          </button>
          <div data-testid="flight-count">{flightQueue.length}</div>
          <div data-testid="burst-qty">{dockExpansion?.totalAddedInBurst || 0}</div>
        </div>
      );
    }

    render(
      <MemoryRouter>
        <CartProvider>
          <MultiAddHarness />
        </CartProvider>
      </MemoryRouter>
    );

    fireEvent.click(screen.getByTestId("multi-add"));

    // Both concurrent flights are preserved; advance 650ms for burst dock confirmation
    expect(screen.getByTestId("flight-count").textContent).toBe("2");
    expect(screen.getByTestId("flying-cart-item-masala_dosa")).toBeTruthy();
    expect(screen.getByTestId("flying-cart-item-black_coffee")).toBeTruthy();

    act(() => {
      vi.advanceTimersByTime(650);
    });
    expect(screen.getByTestId("burst-qty").textContent).toBe("3");

    // Even with no [data-cart-target="dock-icon"] rendered, navigation completes cleanly after ~2s
    act(() => {
      vi.advanceTimersByTime(1450);
    });
    expect(navFn).toHaveBeenCalledTimes(1);
    expect(navFn).toHaveBeenCalledWith("/Categories");
  });

  it("12. Rapid touch adds (Masala Dosa + Black Coffee) preserve all cart items and navigate ONCE to /Categories after collapse", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const section = findSectionById("south_indian_breakfast");
    let serverCart = [];
    global.fetch = vi.fn().mockImplementation((url, opts = {}) => {
      if (String(url).includes("/cart/add")) {
        const body = JSON.parse(opts.body);
        const existing = serverCart.find((c) => c.id === body.item_id);
        if (existing) {
          existing.quantity += body.quantity || 1;
          existing.subtotal = existing.price * existing.quantity;
        } else {
          serverCart = [
            ...serverCart,
            {
              id: body.item_id,
              name: body.name,
              price: body.price,
              quantity: body.quantity || 1,
              subtotal: body.price * (body.quantity || 1),
            },
          ];
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ success: true, cart: serverCart.map((c) => ({ ...c })) }),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve({ success: true, items: testItems }),
      });
    });

    render(
      <MemoryRouter initialEntries={["/menu-items?section=south_indian_breakfast"]}>
        <CartProvider>
          <KioskHarness section={section} />
        </CartProvider>
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByText("Masala Dosa")).toBeTruthy());

    // Rapidly add Masala Dosa, then Black Coffee 250ms later while animation is still active
    fireEvent.click(screen.getByRole("button", { name: /Add Masala Dosa to order tray/i }));
    await waitFor(() => expect(screen.getByTestId("flying-cart-item-masala_dosa")).toBeTruthy());

    act(() => {
      vi.advanceTimersByTime(250);
    });

    fireEvent.click(screen.getByRole("button", { name: /Add Black Coffee to order tray/i }));
    await waitFor(() => expect(screen.getByTestId("flying-cart-item-black_coffee")).toBeTruthy());

    // Must NOT navigate prematurely before dock collapse finishes
    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect(screen.queryByTestId("categories-dest")).toBeNull();

    // Advance past final collapse -> navigates to /Categories once with BOTH items preserved
    act(() => {
      vi.advanceTimersByTime(1400);
    });
    expect(screen.getByTestId("categories-dest")).toBeTruthy();
    expect(screen.getByTestId("cart-summary-dock").textContent).toContain("2 items added");
    expect(screen.getByTestId("cart-summary-dock").textContent).toContain("120");
  });

  it("13. Voice addition overrides any predicted/subcategory route to /Categories after animation completion", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const navCalls = [];

    function VoiceSubcatHarness() {
      const { syncCart, schedulePostFeedbackNavigation } = useCart();
      return (
        <div>
          <AddToCartAnimation />
          <CartSummaryDock />
          <button
            type="button"
            data-testid="voice-subcat-add"
            onClick={() => {
              const dispatchers = createTurnDispatcherFactory((dest) => navCalls.push(dest), () => {});
              applyTurnResponseState(
                {
                  success: true,
                  intent: "add_to_cart",
                  screen: "menu_items",
                  data: {
                    section_id: "hot_beverages",
                    cart: [{ id: "masala_dosa", name: "Masala Dosa", price: 90, quantity: 1, subtotal: 90 }],
                  },
                  actions: [
                    { type: "navigate", payload: { screen: "menu_items", section_id: "hot_beverages" } },
                  ],
                },
                {
                  syncCart,
                  syncClarification: () => {},
                  createTurnDispatchers: dispatchers,
                  location: { pathname: "/menu-items", search: "?section=dose_special" },
                  interactionId: "vx_subcat_override",
                  schedulePostFeedbackNavigation,
                }
              );
            }}
          >
            Trigger Voice Add
          </button>
        </div>
      );
    }

    render(
      <MemoryRouter>
        <CartProvider>
          <VoiceSubcatHarness />
        </CartProvider>
      </MemoryRouter>
    );

    fireEvent.click(screen.getByTestId("voice-subcat-add"));
    expect(navCalls).toEqual([]);

    act(() => {
      vi.advanceTimersByTime(2200);
    });
    expect(navCalls).toEqual(["/Categories"]);
  });
});
