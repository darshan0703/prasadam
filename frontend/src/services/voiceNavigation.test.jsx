import { describe, it, expect, vi } from "vitest";
import { render, screen, waitFor, act } from "@testing-library/react";
import { MemoryRouter, Routes, Route, useNavigate, useLocation } from "react-router-dom";
import Categories from "../Pages/Categories";
import MenuItems from "../Pages/MenuItems";
import { CartProvider } from "../context/CartContext";
import { getRoute } from "../utils/navigation";
import { handleKioskResponse } from "./responseHandler";
import { resolveUiScreenAndContext } from "./voice/conversationService";
import { isValidTranscript, isNonSpeechTranscript } from "./voice/transcriptFilter";

describe("Prasadam Voice & Navigation Integration", () => {
  describe("Navigation Route Resolution (navigation.js)", () => {
    it("maps section menu items to /menu-items?section=...", () => {
      expect(getRoute("menu_items", { section_id: "dose_special" })).toBe(
        "/menu-items?section=dose_special"
      );
      expect(
        getRoute("menu_items", { section_id: "south_indian_breakfast" })
      ).toBe("/menu-items?section=south_indian_breakfast");
    });

    it("maps subcategories with category_id to /Categories?group=...", () => {
      expect(
        getRoute("subcategories", { category_id: "south_indian" })
      ).toBe("/Categories?group=south_indian");
    });

    it("maps previous screen to -1 (history back)", () => {
      expect(getRoute("previous")).toBe(-1);
    });

    it("maps standard screens correctly", () => {
      expect(getRoute("home")).toBe("/");
      expect(getRoute("categories")).toBe("/Categories");
      expect(getRoute("product")).toBe("/product");
      expect(getRoute("cart")).toBe("/cart");
      expect(getRoute("order_complete")).toBe("/order-complete");
    });

    it("returns null for unknown screens rather than falling back to /Categories", () => {
      expect(getRoute("unknown_screen")).toBeNull();
      expect(getRoute("non_existent")).toBeNull();
      expect(getRoute(null)).toBeNull();
    });
  });

  describe("Kiosk Response Handler (responseHandler.js)", () => {
    it("navigates to menu section when response contains navigate action", () => {
      const navigate = vi.fn();
      const executeUIAction = vi.fn();

      const response = {
        message: "Opening Dose Special",
        screen: "menu_items",
        intent: "show_section",
        actions: [
          {
            type: "navigate",
            payload: { screen: "menu_items", section_id: "dose_special" },
          },
        ],
      };

      handleKioskResponse(response, { navigate, executeUIAction });

      expect(navigate).toHaveBeenCalledWith("/menu-items?section=dose_special");
    });

    it("handles 'go_back' action and navigates to previous screen", () => {
      const navigate = vi.fn();
      const executeUIAction = vi.fn();

      const response = {
        message: "Returning to previous screen.",
        screen: "previous",
        intent: "go_back",
        actions: [
          { type: "go_back", payload: {} },
          { type: "navigate", payload: { screen: "previous" } },
        ],
      };

      handleKioskResponse(response, {
        navigate,
        location: { pathname: "/menu-items", state: { origin: "/Categories" } },
        executeUIAction,
      });

      expect(navigate).toHaveBeenCalledWith("/Categories");
      expect(executeUIAction).toHaveBeenCalledWith("go_back", {});
    });

    it("handles 'open_product' action with item details", () => {
      const navigate = vi.fn();
      const executeUIAction = vi.fn();

      const item = {
        id: "ghee_roast_masala_dosa",
        name: "Ghee Roast Masala Dosa",
        price: 95.0,
      };

      const response = {
        message: "Ghee Roast Masala Dosa is ₹95.",
        screen: "product",
        intent: "product_details",
        actions: [
          {
            type: "open_product",
            payload: { item },
          },
        ],
      };

      handleKioskResponse(response, {
        navigate,
        location: { pathname: "/menu-items" },
        executeUIAction,
      });

      expect(navigate).toHaveBeenCalledWith("/product", {
        state: {
          item,
          origin: "/menu-items",
        },
      });
      expect(executeUIAction).toHaveBeenCalledWith("open_product", item, { item });
    });

    it("dispatches cart mutations to executeUIAction", () => {
      const navigate = vi.fn();
      const executeUIAction = vi.fn();

      const payload = {
        id: "ghee_roast_masala_dosa",
        name: "Ghee Roast Masala Dosa",
        quantity: 2,
        price: 95.0,
      };

      const response = {
        message: "I have added 2 Ghee Roast Masala Dosa to your cart.",
        screen: "menu_items",
        intent: "add_to_cart",
        actions: [{ type: "add_to_cart", payload }],
      };

      handleKioskResponse(response, { navigate, executeUIAction });

      expect(executeUIAction).toHaveBeenCalledWith("add_to_cart", payload);
    });

    it("safely handles null, empty, or unknown responses without throwing", () => {
      const navigate = vi.fn();
      const executeUIAction = vi.fn();

      expect(() => handleKioskResponse(null, { navigate, executeUIAction })).not.toThrow();
      expect(() => handleKioskResponse({}, { navigate, executeUIAction })).not.toThrow();
      expect(() =>
        handleKioskResponse({ screen: "unknown_mystery_page" }, { navigate, executeUIAction })
      ).not.toThrow();
      expect(navigate).not.toHaveBeenCalled();
    });

    it("does not re-navigate blindly on provider outage or missing section_id", () => {
      const navigate = vi.fn();
      handleKioskResponse(
        {
          message: "Voice assistant temporarily unavailable",
          screen: "menu_items",
          actions: [],
          data: { provider_outage: true, section_id: "dose_special" },
        },
        { navigate, location: { pathname: "/menu-items", search: "?section=dose_special" } }
      );
      handleKioskResponse(
        {
          message: "Showing menu items",
          screen: "menu_items",
          actions: [],
          data: {},
        },
        { navigate, location: { pathname: "/menu-items", search: "?section=dose_special" } }
      );
      expect(navigate).not.toHaveBeenCalled();
    });

    it("navigates via fallback when actions is empty and a valid destination is provided", () => {
      const navigate = vi.fn();
      const executeUIAction = vi.fn();

      handleKioskResponse(
        {
          message: "Chinese starters include Gobi Manchurian.",
          intent: "menu_query",
          screen: "menu_items",
          actions: [],
          data: {
            section_id: "chinese_starters",
            category_id: "starters_and_sides",
          },
        },
        {
          navigate,
          location: { pathname: "/menu-items", search: "?section=chinese_rice_items" },
          executeUIAction,
        }
      );

      expect(navigate).toHaveBeenCalledTimes(1);
      expect(navigate).toHaveBeenCalledWith("/menu-items?section=chinese_starters");
      expect(executeUIAction).not.toHaveBeenCalled();
    });

    it("navigates to a different section from a Categories section URL", () => {
      const navigate = vi.fn();

      handleKioskResponse(
        {
          intent: "menu_query",
          screen: "menu_items",
          actions: [],
          data: {
            section_id: "chinese_starters",
            category_id: "starters_and_sides",
          },
        },
        {
          navigate,
          location: {
            pathname: "/Categories",
            search: "?group=meals_and_rice&section=north_indian_rice_items",
          },
        }
      );

      expect(navigate).toHaveBeenCalledTimes(1);
      expect(navigate).toHaveBeenCalledWith("/menu-items?section=chinese_starters");
    });

    it("does not duplicate navigation when an explicit navigate action was already processed", () => {
      const navigate = vi.fn();

      handleKioskResponse(
        {
          intent: "show_section",
          screen: "menu_items",
          actions: [
            {
              type: "navigate",
              payload: { screen: "menu_items", section_id: "chinese_starters" },
            },
          ],
          data: { section_id: "chinese_starters" },
        },
        {
          navigate,
          location: { pathname: "/menu-items", search: "?section=chinese_rice_items" },
        }
      );

      expect(navigate).toHaveBeenCalledTimes(1);
      expect(navigate).toHaveBeenCalledWith("/menu-items?section=chinese_starters");
    });

    it("processes cart-only actions without triggering fallback navigation", () => {
      const navigate = vi.fn();
      const executeUIAction = vi.fn();
      const payload = { id: "ghee_plain_dosa", name: "Ghee Plain Dosa", quantity: 1, price: 70 };

      handleKioskResponse(
        {
          intent: "add_to_cart",
          screen: "menu_items",
          actions: [{ type: "add_to_cart", payload }],
          data: {
            section_id: "dose_special",
            cart: [payload],
          },
        },
        {
          navigate,
          location: {
            pathname: "/Categories",
            search: "?group=south_indian_favourites&section=dose_special",
          },
          executeUIAction,
        }
      );

      expect(executeUIAction).toHaveBeenCalledWith("add_to_cart", payload, {
        backendCartSynced: true,
      });
      expect(navigate).not.toHaveBeenCalled();
    });

    it("does not navigate when response contains stale section info without requesting navigation", () => {
      const navigate = vi.fn();

      // Non-navigation intent with stale section_id while user is on /cart
      handleKioskResponse(
        {
          intent: "dietary_query",
          screen: "menu_items",
          actions: [],
          data: { section_id: "chinese_rice_items" },
        },
        { navigate, location: { pathname: "/cart", search: "" } }
      );

      // Same section already displayed on /Categories?group=...&section=...
      handleKioskResponse(
        {
          intent: "menu_query",
          screen: "menu_items",
          actions: [],
          data: { section_id: "chinese_rice_items" },
        },
        {
          navigate,
          location: {
            pathname: "/Categories",
            search: "?group=meals_and_rice&section=chinese_rice_items",
          },
        }
      );

      expect(navigate).not.toHaveBeenCalled();
    });

    it("navigates from /Categories to snacks section for Kannada snacks discovery response", () => {
      const navigate = vi.fn();

      handleKioskResponse(
        {
          message: "ಸ್ನ್ಯಾಕ್ಸ್ ವಿಭಾಗದಲ್ಲಿ ಮದ್ದೂರ್ ವಡೆ (₹35) ಮತ್ತು ಗೋಳಿ ಬಜ್ಜಿ (₹65) ಲಭ್ಯವಿದೆ.",
          screen: "menu_items",
          intent: "show_section",
          language: "kn",
          actions: [
            {
              type: "navigate",
              payload: {
                screen: "menu_items",
                section_id: "bajji_pakoda_snacks",
                category_id: "south_indian_favourites",
              },
            },
          ],
          data: {
            section_id: "bajji_pakoda_snacks",
            category_id: "south_indian_favourites",
          },
        },
        {
          navigate,
          location: { pathname: "/Categories", search: "" },
        }
      );

      expect(navigate).toHaveBeenCalledTimes(1);
      expect(navigate).toHaveBeenCalledWith("/menu-items?section=bajji_pakoda_snacks");
    });

    it("refreshes /clarification in place with replace:true and preserves prior origin when updating clarification options", () => {
      const navigate = vi.fn();
      const updatedClarification = {
        active: true,
        query: "Masala Dosa",
        original_query: "Masala Dosa",
        original_requested_quantity: 1,
        requested_quantity: 1,
        discovery_query: "Paneer Dosa",
        question: "Showing options for Paneer Dosa (pending: Masala Dosa ×1).",
        options: [
          { id: "paneer_plain_dosa", name: "Paneer Plain Dosa", price: 115 },
          { id: "paneer_masala_dosa", name: "Paneer Masala Dosa", price: 130 },
        ],
      };

      handleKioskResponse(
        {
          message: "ಪನ್ನೀರ್‌ನಲ್ಲಿ Paneer Plain Dosa (₹115) ಮತ್ತು Paneer Masala Dosa (₹130) ಇದೆ.",
          screen: "clarification",
          intent: "clarify_item",
          actions: [
            {
              type: "navigate",
              payload: { screen: "clarification", clarification: updatedClarification },
            },
          ],
          data: { clarification: updatedClarification },
        },
        {
          navigate,
          location: {
            pathname: "/clarification",
            search: "",
            state: { origin: "/menu-items?section=dose_special" },
          },
        }
      );

      expect(navigate).toHaveBeenCalledTimes(1);
      expect(navigate).toHaveBeenCalledWith("/clarification", {
        state: {
          clarification: updatedClarification,
          origin: "/menu-items?section=dose_special",
        },
        replace: true,
      });
    });

    it("routes browse_selection filtered results to /clarification while preserving origin route", () => {
      const navigate = vi.fn();
      const executeUIAction = vi.fn();
      const browseSelection = {
        active: true,
        clarification_active: true,
        display_mode: "browse_selection",
        mode: "browse_selection",
        question: "Showing Paneer Curries",
        options: [
          { id: "paneer_butter_masala", name: "Paneer Butter Masala", price: 180, section_id: "indian_curries" },
          { id: "shahi_paneer", name: "Shahi Paneer", price: 225, section_id: "indian_curries" },
        ],
      };

      handleKioskResponse(
        {
          message: "Here are the Paneer Curries available.",
          screen: "clarification",
          intent: "menu_query",
          actions: [
            {
              type: "navigate",
              payload: { screen: "clarification", clarification: browseSelection },
            },
          ],
          data: { clarification: browseSelection },
        },
        {
          navigate,
          location: { pathname: "/menu-items", search: "?section=indian_curries" },
          executeUIAction,
        }
      );

      expect(navigate).toHaveBeenCalledTimes(1);
      expect(navigate).toHaveBeenCalledWith("/clarification", {
        state: {
          clarification: browseSelection,
          origin: "/menu-items?section=indian_curries",
        },
        replace: false,
      });
    });
  });

  describe("UI Screen & Context Normalization (conversationService.js)", () => {
    it("maps React Router paths and query params to canonical screens and ui_context", () => {
      expect(
        resolveUiScreenAndContext({ pathname: "/menu-items", search: "?section=dose_special" })
      ).toEqual({
        screen: "menu_items",
        uiContext: { route: "/menu-items?section=dose_special", section_id: "dose_special" },
      });
      expect(
        resolveUiScreenAndContext({ pathname: "/Categories", search: "?group=beverages_and_sweets" })
      ).toEqual({
        screen: "subcategories",
        uiContext: { route: "/Categories?group=beverages_and_sweets", category_id: "beverages_and_sweets" },
      });
      expect(
        resolveUiScreenAndContext({ pathname: "/cart", search: "" })
      ).toEqual({
        screen: "cart",
        uiContext: { route: "/cart" },
      });
    });
  });

  describe("Transcript Filtering (transcriptFilter.js)", () => {
    it("discards non-speech noise, bracketed artifacts, and blank audio", () => {
      expect(isValidTranscript("")).toBe(false);
      expect(isValidTranscript(" ")).toBe(false);
      expect(isValidTranscript("[applause]")).toBe(false);
      expect(isValidTranscript("(music)")).toBe(false);
      expect(isValidTranscript("[BLANK_AUDIO]")).toBe(false);
      expect(isValidTranscript("thank you for watching")).toBe(false);
      expect(isValidTranscript("please subscribe")).toBe(false);
      expect(isValidTranscript("a bell")).toBe(false);
      expect(isNonSpeechTranscript("coughing")).toBe(true);
    });

    it("accepts valid conversational utterances", () => {
      expect(isValidTranscript("Show me dosa")).toBe(true);
      expect(isValidTranscript("Show South Indian breakfast")).toBe(true);
      expect(isValidTranscript("Go back")).toBe(true);
      expect(isValidTranscript("Show me masala dosa")).toBe(true);
      expect(isValidTranscript("How much is ghee plain dosa?")).toBe(true);
      expect(isValidTranscript("Add two masala dosas")).toBe(true);
      expect(isValidTranscript("Remove the last item")).toBe(true);
      expect(isValidTranscript("What is in my cart?")).toBe(true);
      expect(isValidTranscript("Proceed to checkout")).toBe(true);
      expect(isValidTranscript("Which one is cheaper?")).toBe(true);
      expect(isValidTranscript("Add two")).toBe(true);
    });
  });

  describe("Rendered Frontend Destination Verification (Real Router + Pages)", () => {
    function NavigationHarness({ responses, onLocationChange }) {
      const navigate = useNavigate();
      const location = useLocation();
      onLocationChange(`${location.pathname}${location.search}`);

      return (
        <div>
          <div data-testid="loc-display">{`${location.pathname}${location.search}`}</div>
          {responses.map((resp, idx) => (
            <button
              key={idx}
              type="button"
              data-testid={`trigger-${idx}`}
              onClick={() => handleKioskResponse(resp, { navigate, location })}
            >
              Trigger {idx}
            </button>
          ))}
        </div>
      );
    }

    function ProductStub() {
      const location = useLocation();
      return (
        <div data-testid="product-stub">
          {location.state?.item?.name || "Unknown Product"}
        </div>
      );
    }

    it("renders actual menu item pages for Meals, Sweets, Curries, and Beverages, subcategories for Starters, and ProductPage for item details", async () => {
      const sectionItemsMap = {
        meals: [{ id: "south_meals", name: "South Meals", price: 100, available: true, is_veg: true }],
        sweet_items: [{ id: "jamoon_1", name: "Jamoon (1)", price: 20, available: true, is_veg: true }],
        indian_curries: [{ id: "mixed_veg_curry", name: "Mixed Veg Curry", price: 190, available: true, is_veg: true }],
        hot_beverages: [{ id: "black_coffee", name: "Black Coffee", price: 25, available: true, is_veg: true }],
      };

      global.fetch = vi.fn().mockImplementation((url) => {
        const u = String(url);
        const match = u.match(/\/menu\/sections\/([^/]+)\/items/);
        if (match) {
          const sid = match[1];
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                success: true,
                section_id: sid,
                items: sectionItemsMap[sid] || [],
              }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ success: true }),
        });
      });

      const backendResponses = [
        // 0: Meals section
        {
          screen: "menu_items",
          intent: "show_section",
          actions: [{ type: "navigate", payload: { screen: "menu_items", section_id: "meals", category_id: "meals_and_rice" } }],
          data: { section_id: "meals", category_id: "meals_and_rice" },
        },
        // 1: Sweets section
        {
          screen: "menu_items",
          intent: "show_section",
          actions: [{ type: "navigate", payload: { screen: "menu_items", section_id: "sweet_items", category_id: "beverages_and_sweets" } }],
          data: { section_id: "sweet_items", category_id: "beverages_and_sweets" },
        },
        // 2: Curries section
        {
          screen: "menu_items",
          intent: "show_section",
          actions: [{ type: "navigate", payload: { screen: "menu_items", section_id: "indian_curries", category_id: "curries_and_main_course" } }],
          data: { section_id: "indian_curries", category_id: "curries_and_main_course" },
        },
        // 3: Beverages section
        {
          screen: "menu_items",
          intent: "show_section",
          actions: [{ type: "navigate", payload: { screen: "menu_items", section_id: "hot_beverages", category_id: "beverages_and_sweets" } }],
          data: { section_id: "hot_beverages", category_id: "beverages_and_sweets" },
        },
        // 4: Legitimate multi-section subcategories (Starters & Sides)
        {
          screen: "subcategories",
          intent: "show_category",
          actions: [{ type: "navigate", payload: { screen: "subcategories", category_id: "starters_and_sides" } }],
          data: { category_id: "starters_and_sides" },
        },
        // 5: Specific item details
        {
          screen: "product",
          intent: "product_details",
          actions: [{ type: "open_product", payload: { item: { id: "ghee_roast_masala_dosa", name: "Ghee Roast Masala Dosa", price: 95 } } }],
          data: { item: { id: "ghee_roast_masala_dosa", name: "Ghee Roast Masala Dosa", price: 95 } },
        },
      ];

      let latestRoute = "";
      render(
        <MemoryRouter initialEntries={["/Categories"]}>
          <CartProvider>
            <NavigationHarness
              responses={backendResponses}
              onLocationChange={(loc) => {
                latestRoute = loc;
              }}
            />
            <Routes>
              <Route path="/Categories" element={<Categories />} />
              <Route path="/menu-items" element={<MenuItems />} />
              <Route path="/product" element={<ProductStub />} />
            </Routes>
          </CartProvider>
        </MemoryRouter>
      );

      const expectedCases = [
        [0, "/menu-items?section=meals", "South Meals"],
        [1, "/menu-items?section=sweet_items", "Jamoon (1)"],
        [2, "/menu-items?section=indian_curries", "Mixed Veg Curry"],
        [3, "/menu-items?section=hot_beverages", "Black Coffee"],
        [4, "/Categories?group=starters_and_sides", "Chinese Starters"],
        [5, "/product", "Ghee Roast Masala Dosa"],
      ];

      for (const [idx, expectedUrl, expectedVisibleText] of expectedCases) {
        await act(async () => {
          screen.getByTestId(`trigger-${idx}`).click();
        });
        await waitFor(() => {
          expect(latestRoute).toBe(expectedUrl);
          expect(screen.getByText(expectedVisibleText)).toBeTruthy();
        });
      }
    });
  });
});
