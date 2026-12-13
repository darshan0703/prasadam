import { handleKioskResponse } from "../services/responseHandler";

function buildNavSignature(dest, navOpts) {
  if (dest === -1) return "BACK";
  const clar = navOpts?.state?.clarification;
  const pendingSig = Array.isArray(clar?.pending_requests)
    ? clar.pending_requests.map((p) => `${p.query}:${p.quantity}`).join(",")
    : "";
  const clarKey = clar
    ? `${clar.display_mode || clar.mode || ""}|${clar.query || ""}|${clar.requested_quantity || 1}|${clar.discovery_query || ""}|${(clar.options || []).map((o) => o.id).join(",")}|${pendingSig}`
    : "";
  return `${String(dest)}|${clarKey}`;
}

function buildUiActionSignature(action, value) {
  try {
    return JSON.stringify([action, value ?? null]);
  } catch {
    return `${String(action)}:${String(value)}`;
  }
}

export function createTurnDispatcherFactory(navigate, executeUIAction) {
  const appliedStreamedNavTargets = new Set();
  const appliedStreamedUiActions = new Set();
  let lastSyncedCartSig = null;

  return () => ({
    navigate: (dest, navOpts) => {
      const sig = buildNavSignature(dest, navOpts);
      if (appliedStreamedNavTargets.has(sig)) return;
      appliedStreamedNavTargets.add(sig);
      navigate?.(dest, navOpts);
    },
    executeUIAction: (action, value, extra) => {
      const sig = buildUiActionSignature(action, value);
      if (appliedStreamedUiActions.has(sig)) return;
      appliedStreamedUiActions.add(sig);
      executeUIAction?.(action, value, extra);
    },
    shouldSyncCart: (cartPayload) => {
      try {
        const sig = JSON.stringify(cartPayload?.cart || []);
        if (sig === lastSyncedCartSig) return false;
        lastSyncedCartSig = sig;
        return true;
      } catch {
        return true;
      }
    },
  });
}

export function applyTurnResponseState(
  responseData,
  {
    syncCart,
    syncClarification,
    createTurnDispatchers,
    location,
    interactionId,
    schedulePostFeedbackNavigation,
  }
) {
  if (!responseData) return;

  const dispatchers = createTurnDispatchers();
  const cartPayload = Array.isArray(responseData?.data?.cart)
    ? responseData.data
    : Array.isArray(responseData?.cart)
      ? responseData
      : null;

  let detectedAdditions = [];
  if (cartPayload && (!dispatchers.shouldSyncCart || dispatchers.shouldSyncCart(cartPayload))) {
    detectedAdditions = syncCart(cartPayload, { detectAdditions: true }) || [];
  }
  syncClarification(responseData);

  const hasClarification = Boolean(
    responseData?.data?.clarification?.active || responseData?.screen === "clarification"
  );
  const isCheckoutOrCart = Boolean(
    responseData?.intent === "checkout" ||
      responseData?.data?.decision?.decision_type === "checkout" ||
      responseData?.screen === "cart"
  );
  const isAddTurn = Boolean(
    detectedAdditions.length > 0 ||
      responseData?.intent === "add_to_cart" ||
      responseData?.data?.decision?.decision_type === "add_item"
  );
  const shouldReturnToCategories = isAddTurn && !hasClarification && !isCheckoutOrCart;

  const navFn =
    isAddTurn && typeof schedulePostFeedbackNavigation === "function"
      ? (dest, navOpts) => {
          const finalDest = shouldReturnToCategories ? "/Categories" : dest;
          const finalOpts = shouldReturnToCategories ? undefined : navOpts;
          const sig = shouldReturnToCategories
            ? "post_add_categories"
            : buildNavSignature(finalDest, finalOpts);
          schedulePostFeedbackNavigation(() => dispatchers.navigate(finalDest, finalOpts), {
            signature: sig,
          });
        }
      : (dest, navOpts) => {
          if (shouldReturnToCategories) {
            dispatchers.navigate("/Categories");
          } else {
            dispatchers.navigate(dest, navOpts);
          }
        };

  const navOutcome = handleKioskResponse(responseData, {
    navigate: navFn,
    location,
    executeUIAction: dispatchers.executeUIAction,
    interactionId,
  }) || {
    applied: false,
    alreadyOnTarget: false,
    failed: false,
    destination: null,
    screen: responseData?.screen || null,
    failureReasons: [],
  };

  if (shouldReturnToCategories) {
    const goCategories = () => dispatchers.navigate("/Categories");
    if (typeof schedulePostFeedbackNavigation === "function") {
      schedulePostFeedbackNavigation(goCategories, {
        signature: "post_add_categories",
      });
    } else {
      goCategories();
    }
  }

  return {
    ...navOutcome,
    isAddTurn,
    shouldReturnToCategories,
  };
}
