import { getRoute } from "../utils/navigation";
import { getActiveInteractionId, markPerf } from "../utils/perfTracker";

const NAVIGATION_INTENTS = new Set([
  "menu_query",
  "show_section",
  "show_category",
  "clarify_item",
  "product_details",
  "view_cart",
  "checkout",
  "go_back",
  "navigation",
  "cancel_clarification",
]);

/**
 * Handles conversational assistant responses and executes deterministic UI actions & navigations.
 */
export function handleKioskResponse(
  data,
  { navigate, location, executeUIAction, interactionId } = {}
) {
  if (!data) return;

  const iid = interactionId || getActiveInteractionId();
  markPerf(iid, "ui_action_start", { screen: data.screen, actions_count: (data.actions || []).length });
  try {
    console.log("HANDLING KIOSK RESPONSE:", data);

    // 1. Process explicit UI action in data.data
    if (data.data?.ui_action && executeUIAction) {
      const uiAct = data.data.ui_action;

      if (uiAct === "go_back") {
        const currentPath = location?.pathname || "";
        const origin = location?.state?.origin;
        if (origin && origin !== currentPath) {
          navigate?.(origin);
        } else {
          navigate?.(-1);
        }
        executeUIAction("go_back", data.data?.value, data.data);
        return;
      }

      if (uiAct === "open_cart" || uiAct === "checkout") {
        navigate?.("/cart", { state: { origin: location?.pathname } });
        executeUIAction("open_cart", data.data?.value, data.data);
        return;
      }

      executeUIAction(uiAct, data.data?.value, data.data);
    }

    // 2. Process actions list from backend
    const hasBackendCartSnapshot =
      Array.isArray(data?.data?.cart) || Array.isArray(data?.cart);

    let handledNavigation = false;

    if (Array.isArray(data.actions) && data.actions.length > 0) {
      for (const action of data.actions) {
        const type = action.type;
        const payload = action.payload || {};

        if (type === "go_back") {
          const currentPath = location?.pathname || "";
          const origin = location?.state?.origin;
          if (origin && origin !== currentPath) {
            navigate?.(origin);
          } else {
            navigate?.(-1);
          }
          executeUIAction?.("go_back", payload);
          handledNavigation = true;
        } else if (type === "open_product" && payload.item) {
          navigate?.("/product", {
            state: {
              item: payload.item,
              origin: location?.pathname || "/Categories",
            },
          });
          executeUIAction?.("open_product", payload.item, payload);
          handledNavigation = true;
        } else if (type === "navigate" && payload.screen) {
          const dest = getRoute(payload.screen, payload);
          if (dest === -1) {
            navigate?.(-1);
            handledNavigation = true;
          } else if (dest === "/clarification") {
            const originPath =
              location?.pathname && location.pathname !== "/clarification"
                ? `${location.pathname}${location.search || ""}`
                : location?.state?.origin || "/Categories";
            navigate?.(dest, {
              state: {
                clarification: payload.clarification || data.data?.clarification || null,
                origin: originPath,
              },
              replace: location?.pathname === "/clarification",
            });
            handledNavigation = true;
          } else if (dest) {
            navigate?.(dest);
            handledNavigation = true;
          }
        } else if (executeUIAction) {
          // Dispatch in-page cart/ui mutations; skip duplicate client HTTP writes
          // when the backend /message endpoint already returned a synchronized cart snapshot.
          const isCartMutation =
            type === "add_to_cart" ||
            type === "remove_from_cart" ||
            type === "set_quantity" ||
            type === "clear_cart";
          if (hasBackendCartSnapshot && isCartMutation) {
            executeUIAction(type, payload, { backendCartSynced: true });
          } else {
            executeUIAction(type, payload);
          }
        }
      }
    }

    if (handledNavigation) {
      return;
    }

    // 3. Navigate based on data.screen if specified (never re-navigate blindly on outages, non-navigation turns, or incomplete updates)
    const allowsFallbackNavigation = !data.intent || NAVIGATION_INTENTS.has(data.intent);
    if (allowsFallbackNavigation && data.screen && !data.data?.provider_outage) {
      if (data.screen === "previous") {
        const currentPath = location?.pathname || "";
        const origin = location?.state?.origin;
        if (origin && origin !== currentPath) {
          navigate?.(origin);
        } else {
          navigate?.(-1);
        }
        return;
      }

      if (data.screen === "product") {
        if (data.data?.item) {
          navigate?.("/product", {
            state: {
              item: data.data.item,
              origin: location?.pathname || "/Categories",
            },
          });
        }
        return;
      }

      if (data.screen === "menu_items" && !data.data?.section_id) {
        return;
      }
      if (data.screen === "subcategories" && !data.data?.category_id) {
        return;
      }

      const currentParams = new URLSearchParams(location?.search || "");
      const currentSection = currentParams.get("section");
      const currentGroup = currentParams.get("group");

      if (
        data.screen === "menu_items" &&
        currentSection &&
        currentSection === data.data?.section_id
      ) {
        return;
      }
      if (
        data.screen === "subcategories" &&
        currentGroup &&
        !currentSection &&
        currentGroup === data.data?.category_id
      ) {
        return;
      }

      const route = getRoute(data.screen, data.data || {});
      const currentFull = `${location?.pathname || ""}${location?.search || ""}`;
      if (route) {
        if (route === -1) {
          navigate?.(-1);
        } else if (route === "/clarification") {
          const originPath =
            location?.pathname && location.pathname !== "/clarification"
              ? currentFull || "/Categories"
              : location?.state?.origin || "/Categories";
          navigate?.(route, {
            state: {
              clarification: data.data?.clarification || null,
              origin: originPath,
            },
            replace: location?.pathname === "/clarification",
          });
        } else if (route !== currentFull) {
          navigate?.(route);
        }
      }
    }
  } finally {
    markPerf(iid, "ui_action_complete");
  }
}
