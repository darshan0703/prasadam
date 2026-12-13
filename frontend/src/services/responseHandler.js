import { getRoute, validateNavigationTarget } from "../utils/navigation";
import {
  getActiveInteractionId,
  markPerf,
  recordCashierStage,
  recordCashierUiAction,
} from "../utils/perfTracker";
import { isVoiceDebugEnabled } from "./voice/voiceLogger";

const NAVIGATION_INTENTS = new Set([
  "menu_query",
  "show_section",
  "show_categories",
  "show_category",
  "show_subcategories",
  "show_home",
  "show_previous",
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
  recordCashierStage(iid, "ui_action_requested");

  const requestedActions = [];
  if (data.data?.ui_action) requestedActions.push(String(data.data.ui_action));
  if (Array.isArray(data.actions)) {
    for (const a of data.actions) {
      if (a && typeof a === "object" && a.type && !requestedActions.includes(String(a.type))) {
        requestedActions.push(String(a.type));
      }
    }
  }
  const targetDisplay =
    data.data?.section_id ||
    data.data?.category_id ||
    data.data?.item?.name ||
    data.screen ||
    null;
  let appliedAction = false;
  let alreadyOnTarget = false;
  let targetDestination = null;
  let targetScreen = data.screen || null;
  let navigated = false;
  const failureReasons = [];

  const currentFull = `${location?.pathname || ""}${location?.search || ""}`;
  const buildOutcome = () => ({
    applied: navigated && appliedAction,
    alreadyOnTarget: navigated && alreadyOnTarget,
    failed: failureReasons.length > 0,
    destination: targetDestination,
    screen: targetScreen,
    failureReasons: [...failureReasons],
  });

  const dispatchNavigate = (dest, opts, explicitScreen = null) => {
    if (typeof navigate === "function") {
      if (opts !== undefined) {
        navigate(dest, opts);
      } else {
        navigate(dest);
      }
      appliedAction = true;
      navigated = true;
      targetDestination = dest;
      if (explicitScreen) targetScreen = explicitScreen;
    } else {
      failureReasons.push("navigate callback unavailable");
    }
  };
  const dispatchUIAction = (act, val, extra) => {
    if (typeof executeUIAction === "function") {
      if (extra !== undefined) {
        executeUIAction(act, val, extra);
      } else {
        executeUIAction(act, val);
      }
      appliedAction = true;
    } else {
      failureReasons.push("executeUIAction callback unavailable");
    }
  };

  try {
    if (isVoiceDebugEnabled()) {
      console.log("HANDLING KIOSK RESPONSE:", data);
    }

    // 1. Process explicit UI action in data.data
    if (data.data?.ui_action && executeUIAction) {
      const uiAct = data.data.ui_action;

      if (uiAct === "go_back") {
        const currentPath = location?.pathname || "";
        const origin = location?.state?.origin;
        const backDest = origin && origin !== currentPath ? origin : -1;
        dispatchNavigate(backDest, undefined, "previous");
        dispatchUIAction("go_back", data.data?.value, data.data);
        return buildOutcome();
      }

      if (uiAct === "open_cart" || uiAct === "checkout") {
        dispatchNavigate("/cart", { state: { origin: location?.pathname } }, "cart");
        dispatchUIAction("open_cart", data.data?.value, data.data);
        return buildOutcome();
      }

      dispatchUIAction(uiAct, data.data?.value, data.data);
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
          const backDest = origin && origin !== currentPath ? origin : -1;
          dispatchNavigate(backDest, undefined, "previous");
          if (typeof executeUIAction === "function") {
            dispatchUIAction("go_back", payload);
          }
          handledNavigation = true;
        } else if (type === "open_product" && payload.item) {
          dispatchNavigate(
            "/product",
            {
              state: {
                item: payload.item,
                origin: location?.pathname || "/Categories",
              },
            },
            "product"
          );
          if (typeof executeUIAction === "function") {
            dispatchUIAction("open_product", payload.item, payload);
          }
          handledNavigation = true;
        } else if (type === "navigate" && payload.screen) {
          const check = validateNavigationTarget(payload.screen, payload);
          const dest = check.valid ? check.destination : getRoute(payload.screen, payload);
          if (!check.valid) {
            failureReasons.push(check.reason || `invalid route for screen=${payload.screen}`);
            console.warn("[KIOSK_CONTRACT_WARN] Invalid navigate action target blocked:", {
              screen: payload.screen,
              payload,
              reason: check.reason,
            });
          } else if (dest === -1) {
            dispatchNavigate(-1, undefined, payload.screen);
            handledNavigation = true;
          } else if (dest === "/clarification") {
            const originPath =
              location?.pathname && location.pathname !== "/clarification"
                ? currentFull || "/Categories"
                : location?.state?.origin || "/Categories";
            dispatchNavigate(
              dest,
              {
                state: {
                  clarification: payload.clarification || data.data?.clarification || null,
                  origin: originPath,
                },
                replace: location?.pathname === "/clarification",
              },
              "clarification"
            );
            handledNavigation = true;
          } else if (dest) {
            if (currentFull && currentFull === dest) {
              alreadyOnTarget = true;
              navigated = true;
              targetDestination = dest;
              targetScreen = payload.screen;
            } else {
              dispatchNavigate(dest, undefined, payload.screen);
            }
            handledNavigation = true;
          } else {
            failureReasons.push(`unresolved route for screen=${payload.screen}`);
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
            dispatchUIAction(type, payload, { backendCartSynced: true });
          } else {
            dispatchUIAction(type, payload);
          }
        }
      }
    }

    if (handledNavigation) {
      return buildOutcome();
    }

    // 3. Validate contract coherence & navigate based on data.screen if specified
    const decisionType = data.data?.decision?.decision_type;
    if (
      data.intent === "conversational_response" &&
      (data.data?.clarification?.active || (decisionType && decisionType !== "conversational_response"))
    ) {
      console.warn("[KIOSK_CONTRACT_WARN] Contradictory conversational_response payload:", {
        screen: data.screen,
        intent: data.intent,
        decision: data.data?.decision,
        actions_count: (data.actions || []).length,
      });
    }

    const allowsFallbackNavigation =
      decisionType === "navigate" || decisionType === "clarify"
        ? true
        : decisionType === "conversational_response"
          ? false
          : !data.intent || NAVIGATION_INTENTS.has(data.intent);
    if (!allowsFallbackNavigation && (decisionType === "navigate" || decisionType === "clarify")) {
      failureReasons.push("actionable decision dropped by non-navigation intent");
      console.warn("[KIOSK_CONTRACT_WARN] Actionable decision dropped by non-navigation intent:", {
        screen: data.screen,
        intent: data.intent,
        decision: data.data?.decision,
      });
    }
    if (allowsFallbackNavigation && data.screen && !data.data?.provider_outage) {
      if (data.screen === "previous") {
        const currentPath = location?.pathname || "";
        const origin = location?.state?.origin;
        const backDest = origin && origin !== currentPath ? origin : -1;
        dispatchNavigate(backDest, undefined, "previous");
        return buildOutcome();
      }

      if (data.screen === "product") {
        if (data.data?.item) {
          dispatchNavigate(
            "/product",
            {
              state: {
                item: data.data.item,
                origin: location?.pathname || "/Categories",
              },
            },
            "product"
          );
        } else {
          failureReasons.push("screen='product' missing data.item");
          console.warn("[KIOSK_CONTRACT_WARN] screen='product' missing data.item", data);
        }
        return buildOutcome();
      }

      const fallbackCheck = validateNavigationTarget(data.screen, data.data || {});
      if (!fallbackCheck.valid) {
        failureReasons.push(fallbackCheck.reason || `invalid screen='${data.screen}'`);
        console.warn("[KIOSK_CONTRACT_WARN] Fallback screen validation failed:", {
          screen: data.screen,
          data: data.data,
          reason: fallbackCheck.reason,
        });
        return buildOutcome();
      }

      const currentParams = new URLSearchParams(location?.search || "");
      const currentSection = currentParams.get("section");
      const currentGroup = currentParams.get("group");

      if (
        data.screen === "menu_items" &&
        currentSection &&
        currentSection === data.data?.section_id
      ) {
        alreadyOnTarget = true;
        navigated = true;
        targetDestination = fallbackCheck.destination;
        targetScreen = "menu_items";
        return buildOutcome();
      }
      if (
        data.screen === "subcategories" &&
        currentGroup &&
        !currentSection &&
        currentGroup === data.data?.category_id
      ) {
        alreadyOnTarget = true;
        navigated = true;
        targetDestination = fallbackCheck.destination;
        targetScreen = "subcategories";
        return buildOutcome();
      }

      const route = fallbackCheck.destination;
      if (route) {
        if (route === -1) {
          dispatchNavigate(-1, undefined, data.screen);
        } else if (route === "/clarification") {
          const originPath =
            location?.pathname && location.pathname !== "/clarification"
              ? currentFull || "/Categories"
              : location?.state?.origin || "/Categories";
          dispatchNavigate(
            route,
            {
              state: {
                clarification: data.data?.clarification || null,
                origin: originPath,
              },
              replace: location?.pathname === "/clarification",
            },
            "clarification"
          );
        } else if (route !== currentFull) {
          dispatchNavigate(route, undefined, data.screen);
        } else {
          alreadyOnTarget = true;
          navigated = true;
          targetDestination = route;
          targetScreen = data.screen;
        }
      }
    }
    return buildOutcome();
  } finally {
    const appliedStatus =
      failureReasons.length > 0
        ? "No"
        : appliedAction || alreadyOnTarget
          ? "Yes"
          : requestedActions.length === 0
            ? "N/A"
            : "No";
    recordCashierUiAction(iid, {
      requestedActions,
      targetDisplay,
      appliedStatus,
      reason: failureReasons.length > 0 ? failureReasons.join("; ") : null,
    });
    if (appliedAction || alreadyOnTarget) {
      recordCashierStage(iid, "ui_action_applied");
    }
    markPerf(iid, "ui_action_complete");
  }
}
