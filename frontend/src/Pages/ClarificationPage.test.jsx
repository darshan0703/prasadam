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
});
