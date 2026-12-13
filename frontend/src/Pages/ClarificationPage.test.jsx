import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter, Routes, Route } from "react-router-dom";
import ClarificationPage from "./ClarificationPage";

const mockNavigate = vi.fn();
const mockSyncCart = vi.fn();
const mockSetActiveClarification = vi.fn();
const mockFetchActiveClarification = vi.fn();
const mockSubmitClarificationSelection = vi.fn();
const mockCancelActiveClarification = vi.fn();
const mockSyncScreen = vi.fn(() => Promise.resolve());

let mockActiveClarification = null;

vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual("react-router-dom");
  return {
    ...actual,
    useNavigate: () => mockNavigate,
  };
});

vi.mock("../context/CartContext", () => ({
  useCart: () => ({
    cart: [],
    cartCount: 0,
    cartTotal: 0,
    syncCart: mockSyncCart,
  }),
}));

vi.mock("../context/VoiceConversationProvider", () => ({
  useVoiceConversation: () => ({
    activeClarification: mockActiveClarification,
    setActiveClarification: mockSetActiveClarification,
  }),
}));

vi.mock("../services/screenService", () => ({
  syncScreen: (...args) => mockSyncScreen(...args),
}));

vi.mock("../services/voice/conversationService", () => ({
  fetchActiveClarification: (...args) => mockFetchActiveClarification(...args),
  submitClarificationSelection: (...args) => mockSubmitClarificationSelection(...args),
  cancelActiveClarification: (...args) => mockCancelActiveClarification(...args),
}));

function renderClarification(initialState) {
  return render(
    <MemoryRouter initialEntries={[{ pathname: "/clarification", state: initialState }]}>
      <Routes>
        <Route path="/clarification" element={<ClarificationPage />} />
      </Routes>
    </MemoryRouter>
  );
}

describe("ClarificationPage Reuse (order_clarification & browse_selection)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockActiveClarification = null;
  });

  it("renders filtered products in browse_selection mode and navigates to /product without adding to cart", async () => {
    const browsePayload = {
      active: true,
      display_mode: "browse_selection",
      mode: "browse_selection",
      question: "Showing Paneer Dosa",
      origin_screen: "menu_items",
      origin_section_id: "dose_special",
      has_pending_order: true,
      pending_order_summary: { query: "Masala Dosa", quantity: 2 },
      options: [
        {
          id: "paneer_plain_dosa",
          name: "Paneer Plain Dosa",
          price: 115,
          section_id: "dose_special",
          section_name: "Dose Special",
          available: true,
        },
        {
          id: "paneer_masala_dosa",
          name: "Paneer Masala Dosa",
          price: 130,
          section_id: "dose_special",
          section_name: "Dose Special",
          available: true,
        },
      ],
    };
    mockFetchActiveClarification.mockResolvedValue({ success: true, clarification: browsePayload });

    renderClarification({
      clarification: browsePayload,
      origin: "/menu-items?section=dose_special",
    });

    expect(screen.getByText("FILTERED MENU SELECTION")).toBeTruthy();
    expect(screen.getByText("Paneer Plain Dosa")).toBeTruthy();
    expect(screen.getByText("Paneer Masala Dosa")).toBeTruthy();
    expect(screen.getByText(/Pending order paused: 2 × Masala Dosa/)).toBeTruthy();

    fireEvent.click(screen.getByText("Paneer Masala Dosa"));
    const primaryBtn = screen.getByRole("button", { name: /View Details: Paneer Masala Dosa/i });
    fireEvent.click(primaryBtn);

    expect(mockSubmitClarificationSelection).not.toHaveBeenCalled();
    expect(mockNavigate).toHaveBeenCalledWith("/product", {
      state: {
        item: expect.objectContaining({ id: "paneer_masala_dosa", name: "Paneer Masala Dosa" }),
        sectionId: "dose_special",
        origin: "/clarification",
      },
    });
  });

  it("cancels browse_selection and returns to the origin menu route cleanly", async () => {
    const browsePayload = {
      active: true,
      display_mode: "browse_selection",
      question: "Showing only coffee",
      origin_screen: "menu_items",
      origin_section_id: "hot_beverages",
      options: [
        { id: "black_coffee", name: "Black Coffee", price: 25, section_id: "hot_beverages", available: true },
      ],
    };
    mockFetchActiveClarification.mockResolvedValue({ success: true, clarification: browsePayload });
    mockCancelActiveClarification.mockResolvedValue({
      success: true,
      clarification: null,
      screen: "menu_items",
      section_id: "hot_beverages",
    });

    renderClarification({
      clarification: browsePayload,
      origin: "/menu-items?section=hot_beverages",
    });

    fireEvent.click(screen.getAllByRole("button", { name: /Back to Menu/i })[0]);

    await waitFor(() => {
      expect(mockCancelActiveClarification).toHaveBeenCalledTimes(1);
      expect(mockNavigate).toHaveBeenCalledWith("/menu-items?section=hot_beverages", {
        replace: true,
      });
    });
  });

  it("syncs CartContext with response object { cart } when advancing queued multi-item clarification", async () => {
    const step1 = {
      active: true,
      mode: "selecting",
      purpose: "disambiguate_order",
      query: "sweet",
      requested_quantity: 1,
      resolved_selections: [{ id: "idly_1", name: "Idly (1)", quantity: 2, unit_price: 20 }],
      pending_requests: [{ query: "coffee", quantity: 2 }],
      options: [
        { id: "carrot_halwa", name: "Carrot Halwa", price: 50, section_id: "sweet_items", section_name: "Sweet Items", available: true },
      ],
    };
    const step2 = {
      active: true,
      mode: "selecting",
      purpose: "disambiguate_order",
      query: "coffee",
      requested_quantity: 2,
      resolved_selections: [
        { id: "idly_1", name: "Idly (1)", quantity: 2, unit_price: 20 },
        { id: "carrot_halwa", name: "Carrot Halwa", quantity: 1, unit_price: 50 },
      ],
      pending_requests: [],
      options: [
        { id: "black_coffee", name: "Black Coffee", price: 25, section_id: "hot_beverages", section_name: "Hot Beverages", available: true },
      ],
    };
    const nextCart = [
      { id: "idly_1", name: "Idly (1)", price: 20, quantity: 2 },
      { id: "carrot_halwa", name: "Carrot Halwa", price: 50, quantity: 1 },
    ];
    mockFetchActiveClarification.mockResolvedValue({ success: true, clarification: step1 });
    mockSubmitClarificationSelection.mockResolvedValue({
      success: true,
      cart: nextCart,
      cart_count: 3,
      cart_total: 90,
      clarification: step2,
    });

    renderClarification({ clarification: step1, origin: "/Categories" });
    fireEvent.click(screen.getByText("Carrot Halwa"));
    fireEvent.click(screen.getByRole("button", { name: /Confirm: Add 1 × Carrot Halwa/i }));

    await waitFor(() => {
      expect(mockSyncCart).toHaveBeenCalledWith(expect.objectContaining({ cart: nextCart, cart_count: 3 }));
      expect(mockSetActiveClarification).toHaveBeenCalledWith(step2);
    });
  });

  it("renders accessible backend-driven ingredient indicators for contains, optional/variable, explicitly absent, and unknown without inferring from names", async () => {
    const ingBrowsePayload = {
      active: true,
      display_mode: "browse_selection",
      mode: "browse_selection",
      question: "Showing Dishes With Paneer",
      matched_ingredients: ["paneer"],
      excluded_ingredients: ["onion"],
      definite_match_count: 1,
      optional_or_variable_count: 1,
      explicitly_absent_count: 1,
      options: [
        {
          id: "veg_malai_kofta",
          name: "Veg Malai Kofta",
          price: 220,
          section_id: "kofta",
          available: true,
          ingredient_match: {
            badge_type: "contains",
            confidence: "definite",
            matched_ingredients: ["paneer"],
            verified_absent_ingredients: ["onion"],
          },
        },
        {
          id: "stuffed_naan",
          name: "Stuffed Naan",
          price: 80,
          section_id: "indian_breads_roti",
          available: true,
          ingredient_match: {
            badge_type: "optional_or_variable",
            confidence: "optional_or_variable",
            matched_ingredients: ["paneer"],
          },
        },
        {
          id: "black_coffee",
          name: "Black Coffee",
          price: 25,
          section_id: "hot_beverages",
          available: true,
          ingredient_match: {
            badge_type: "explicitly_absent",
            confidence: "explicitly_absent",
            verified_absent_ingredients: ["milk"],
          },
        },
        {
          id: "mystery_dish",
          name: "Mystery Dish",
          price: 50,
          section_id: "meals",
          available: true,
          ingredient_match: {
            badge_type: "unknown",
            confidence: "unknown",
            matched_ingredients: ["truffle"],
          },
        },
        {
          id: "paneer_plain_dosa",
          name: "Paneer Plain Dosa",
          price: 115,
          section_id: "dose_special",
          available: true,
          // Intentionally no ingredient_match metadata: frontend MUST NOT guess from item name!
        },
      ],
    };
    mockFetchActiveClarification.mockResolvedValue({ success: true, clarification: ingBrowsePayload });

    renderClarification({ clarification: ingBrowsePayload, origin: "/Categories" });

    expect(screen.getByText(/Ingredient labels come from public culinary reference only/i)).toBeTruthy();
    expect(screen.getByText(/Contains Paneer · Explicitly absent: Onion/i)).toBeTruthy();
    expect(screen.getByText(/Optional \/ varies \(Paneer\)/i)).toBeTruthy();
    expect(screen.getByText(/^Explicitly absent: Milk$/i)).toBeTruthy();
    expect(screen.getByText(/Truffle: Not listed \/ unknown/i)).toBeTruthy();

    const statuses = screen.getAllByRole("status");
    // Only the 4 items with backend ingredient_match should render status badges (NOT Paneer Plain Dosa)
    expect(statuses).toHaveLength(4);
    expect(screen.queryByText(/Does not contain/i)).toBeNull();
  });
});
