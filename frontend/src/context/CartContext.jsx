import { createContext, useContext, useState, useEffect, useRef, useCallback } from "react";
import { getStoredSessionId } from "../services/sessionStorage";
import { getMenuItemImage } from "../data/menuItemImageManifest";
import defaultFallbackImg from "../assets/images/prasadam_hero.jpg";

const CartContext = createContext();

const STORAGE_CART_KEY = "prasadam_kiosk_cart";
export const FLIGHT_DURATION_MS = 700;
export const DOCK_EXPAND_MS = 250;
export const DOCK_CONFIRMATION_MS = 700;
export const DOCK_COLLAPSE_MS = 350;
export const POST_FEEDBACK_NAV_DELAY_MS =
  FLIGHT_DURATION_MS + DOCK_EXPAND_MS + DOCK_CONFIRMATION_MS + DOCK_COLLAPSE_MS;

function resolveDisplayImage(item) {
  if (!item) return defaultFallbackImg;
  const manifest = item.id ? getMenuItemImage(item.id) : null;
  return item.image || manifest || item.image_url || defaultFallbackImg;
}

function prefersReducedMotion() {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  try {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch {
    return false;
  }
}

export function computeCartAdditions(prevCart = [], nextCart = []) {
  const prevQtyById = new Map();
  for (const entry of prevCart || []) {
    if (!entry || !entry.id) continue;
    prevQtyById.set(entry.id, (prevQtyById.get(entry.id) || 0) + (Number(entry.quantity) || 1));
  }

  const additions = [];
  for (const entry of nextCart || []) {
    if (!entry || !entry.id) continue;
    const nextQty = Number(entry.quantity) || 1;
    const prevQty = prevQtyById.get(entry.id) || 0;
    if (nextQty > prevQty) {
      additions.push({
        item: entry,
        quantityAdded: nextQty - prevQty,
      });
    }
    prevQtyById.delete(entry.id);
  }
  return additions;
}

export function CartProvider({ children }) {
  const [cart, setCart] = useState(() => {
    try {
      const saved = sessionStorage.getItem(STORAGE_CART_KEY);
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  const cartRef = useRef(cart);
  cartRef.current = cart;

  const [pendingItemIds, setPendingItemIds] = useState({});
  const pendingIdsRef = useRef(new Set());

  const [flightQueue, setFlightQueue] = useState([]);
  const [dockExpansion, setDockExpansion] = useState(null);

  const eventSeqRef = useRef(0);
  const expandTimerRef = useRef(null);
  const collapseTimerRef = useRef(null);
  const hideTimerRef = useRef(null);
  const burstStatsRef = useRef({ qty: 0, items: 0, expiresAt: 0 });

  const activeFlightIdsRef = useRef(new Set());
  const flightSafetyTimersRef = useRef(new Map());
  const dockAnimatingRef = useRef(false);
  const pendingNavRef = useRef(null);
  const navTimerRef = useRef(null);
  const navLockRef = useRef({ lastSig: null, lastAt: 0 });

  const itemCount = cart.reduce((sum, item) => sum + (Number(item.quantity) || 1), 0);
  const total = cart.reduce((sum, item) => {
    const price = Number(item.price) || 0;
    const qty = Number(item.quantity) || 1;
    return sum + price * qty;
  }, 0);

  useEffect(() => {
    try {
      if (cart.length === 0) {
        sessionStorage.removeItem(STORAGE_CART_KEY);
      } else {
        sessionStorage.setItem(STORAGE_CART_KEY, JSON.stringify(cart));
      }
    } catch {
      // Ignore sessionStorage errors
    }
  }, [cart]);

  useEffect(() => {
    return () => {
      pendingNavRef.current = null;
      if (expandTimerRef.current) clearTimeout(expandTimerRef.current);
      if (collapseTimerRef.current) clearTimeout(collapseTimerRef.current);
      if (hideTimerRef.current) clearTimeout(hideTimerRef.current);
      if (navTimerRef.current) clearTimeout(navTimerRef.current);
      for (const t of flightSafetyTimersRef.current.values()) {
        clearTimeout(t);
      }
      flightSafetyTimersRef.current.clear();
    };
  }, []);

  const flushPostFeedbackNavigationIfReady = useCallback(() => {
    if (activeFlightIdsRef.current.size > 0 || dockAnimatingRef.current) {
      return false;
    }
    const pending = pendingNavRef.current;
    if (!pending) return false;
    pendingNavRef.current = null;
    if (navTimerRef.current) {
      clearTimeout(navTimerRef.current);
      navTimerRef.current = null;
    }
    const now = Date.now();
    const sig = String(pending.signature || "");
    if (sig && navLockRef.current.lastSig === sig && now - navLockRef.current.lastAt < 400) {
      return false;
    }
    navLockRef.current = { lastSig: sig, lastAt: now };
    try {
      pending.fn();
    } catch {
      // Ensure navigation errors never leave broken coordinator state
    }
    return true;
  }, []);

  const dismissDockExpansion = useCallback(() => {
    if (expandTimerRef.current) clearTimeout(expandTimerRef.current);
    if (collapseTimerRef.current) clearTimeout(collapseTimerRef.current);
    if (hideTimerRef.current) clearTimeout(hideTimerRef.current);
    dockAnimatingRef.current = false;
    setDockExpansion(null);
    flushPostFeedbackNavigationIfReady();
  }, [flushPostFeedbackNavigationIfReady]);

  const completeFlight = useCallback(
    (eventId) => {
      if (!eventId) return;
      const safetyTimer = flightSafetyTimersRef.current.get(eventId);
      if (safetyTimer) {
        clearTimeout(safetyTimer);
        flightSafetyTimersRef.current.delete(eventId);
      }
      activeFlightIdsRef.current.delete(eventId);
      setFlightQueue((prev) => prev.filter((f) => f.eventId !== eventId));
      flushPostFeedbackNavigationIfReady();
    },
    [flushPostFeedbackNavigationIfReady]
  );

  const triggerAddFeedback = useCallback(
    ({ item, quantityAdded = 1, sourceRect = null } = {}) => {
      if (!item || !item.id) return null;

      const seq = ++eventSeqRef.current;
      const eventId = `add_${Date.now()}_${seq}`;
      const reduced = prefersReducedMotion();
      const imageSrc = resolveDisplayImage(item);
      const flightMs = reduced ? 0 : FLIGHT_DURATION_MS;
      const now = Date.now();

      if (!reduced) {
        activeFlightIdsRef.current.add(eventId);
        const safetyTimer = setTimeout(() => {
          flightSafetyTimersRef.current.delete(eventId);
          completeFlight(eventId);
        }, flightMs + 160);
        flightSafetyTimersRef.current.set(eventId, safetyTimer);
        setFlightQueue((prev) => [
          ...prev.slice(-7),
          {
            eventId,
            item,
            imageSrc,
            name: item.name || "Added item",
            quantityAdded: Math.max(1, Number(quantityAdded) || 1),
            sourceRect: sourceRect
              ? {
                  left: Number(sourceRect.left) || 0,
                  top: Number(sourceRect.top) || 0,
                  width: Number(sourceRect.width) || 96,
                  height: Number(sourceRect.height) || 96,
                }
              : null,
            createdAt: now,
            durationMs: flightMs,
          },
        ]);
      }

      if (expandTimerRef.current) clearTimeout(expandTimerRef.current);
      if (collapseTimerRef.current) clearTimeout(collapseTimerRef.current);
      if (hideTimerRef.current) clearTimeout(hideTimerRef.current);

      dockAnimatingRef.current = true;

      const expandDelayMs = reduced ? 0 : Math.max(0, flightMs - 80);
      const holdEndMs = expandDelayMs + (reduced ? 350 : DOCK_EXPAND_MS + DOCK_CONFIRMATION_MS);
      const collapseMs = reduced ? 120 : DOCK_COLLAPSE_MS;
      const collapseAt = now + holdEndMs;

      const qtyAdded = Math.max(1, Number(quantityAdded) || 1);
      const sameBurst = now <= burstStatsRef.current.expiresAt;
      const nextBurstQty = (sameBurst ? burstStatsRef.current.qty : 0) + qtyAdded;
      const nextBurstItems = (sameBurst ? burstStatsRef.current.items : 0) + 1;
      burstStatsRef.current = {
        qty: nextBurstQty,
        items: nextBurstItems,
        expiresAt: now + holdEndMs + collapseMs,
      };

      const showExpanded = () => {
        setDockExpansion({
          eventId,
          item,
          imageSrc,
          name: item.name || "Added item",
          kannadaName: item.kannadaName || item.kannada_name || null,
          quantityAdded: qtyAdded,
          totalAddedInBurst: nextBurstQty,
          itemsAddedInBurst: nextBurstItems,
          phase: "expanded",
          isCollapsing: false,
          expandedAt: Date.now(),
          collapseAt,
        });
      };

      if (expandDelayMs === 0) {
        showExpanded();
      } else {
        expandTimerRef.current = setTimeout(showExpanded, expandDelayMs);
      }

      collapseTimerRef.current = setTimeout(() => {
        setDockExpansion((prev) =>
          prev ? { ...prev, phase: "collapsing", isCollapsing: true } : null
        );
        hideTimerRef.current = setTimeout(() => {
          setDockExpansion((prev) => (prev && prev.eventId === eventId ? null : prev));
          dockAnimatingRef.current = false;
          flushPostFeedbackNavigationIfReady();
        }, collapseMs);
      }, holdEndMs);

      return eventId;
    },
    [completeFlight, flushPostFeedbackNavigationIfReady]
  );

  const cancelPendingNavigation = useCallback(() => {
    pendingNavRef.current = null;
    if (navTimerRef.current) {
      clearTimeout(navTimerRef.current);
      navTimerRef.current = null;
    }
  }, []);

  const schedulePostFeedbackNavigation = useCallback(
    (navigateFn, { delayMs = POST_FEEDBACK_NAV_DELAY_MS, signature = "" } = {}) => {
      if (typeof navigateFn !== "function") return false;
      const sig = String(signature || "");
      const hasActiveAnim = activeFlightIdsRef.current.size > 0 || dockAnimatingRef.current;

      if (navTimerRef.current) {
        clearTimeout(navTimerRef.current);
        navTimerRef.current = null;
      }

      if (hasActiveAnim) {
        pendingNavRef.current = { fn: navigateFn, signature: sig };
        // Safety fallback ceiling only in case an animation callback is orphaned on unmount
        const ceilingMs = Math.max(POST_FEEDBACK_NAV_DELAY_MS + 600, Number(delayMs) || 0);
        navTimerRef.current = setTimeout(() => {
          navTimerRef.current = null;
          activeFlightIdsRef.current.clear();
          dockAnimatingRef.current = false;
          flushPostFeedbackNavigationIfReady();
        }, ceilingMs);
        return true;
      }

      const now = Date.now();
      if (sig && navLockRef.current.lastSig === sig && now - navLockRef.current.lastAt < 1200) {
        return false;
      }
      navLockRef.current = { lastSig: sig, lastAt: now };

      const waitMs = Math.max(0, prefersReducedMotion() ? 250 : Number(delayMs) || POST_FEEDBACK_NAV_DELAY_MS);
      navTimerRef.current = setTimeout(() => {
        navTimerRef.current = null;
        try {
          navigateFn();
        } catch {
          // Ensure navigation errors never leave broken timers
        }
      }, waitMs);
      return true;
    },
    [flushPostFeedbackNavigationIfReady]
  );

  const clearCart = useCallback(() => {
    cancelPendingNavigation();
    cartRef.current = [];
    setCart([]);
    dismissDockExpansion();
    try {
      sessionStorage.removeItem(STORAGE_CART_KEY);
      sessionStorage.removeItem("cart_item_order");
      sessionStorage.removeItem("cart_qty_snapshot");
    } catch {
      // Ignore sessionStorage errors
    }
    const sessionId = getStoredSessionId("default");
    fetch(`/cart/clear?session_id=${encodeURIComponent(sessionId)}`, {
      method: "POST",
    }).catch(() => {});
  }, [dismissDockExpansion]);

  const syncCart = useCallback(
    (data, { detectAdditions = false } = {}) => {
      const nextCart = Array.isArray(data) ? data : data?.cart;
      if (!Array.isArray(nextCart)) return [];

      const prevCart = cartRef.current;
      const additions = detectAdditions ? computeCartAdditions(prevCart, nextCart) : [];
      cartRef.current = nextCart;
      setCart(nextCart);

      if (detectAdditions && additions.length > 0) {
        additions.forEach(({ item, quantityAdded }) => {
          let sourceRect = null;
          if (typeof document !== "undefined" && item?.id) {
            const imgEl = document.querySelector(`[data-product-image-id="${CSS?.escape ? CSS.escape(item.id) : item.id}"]`);
            if (imgEl && typeof imgEl.getBoundingClientRect === "function") {
              const r = imgEl.getBoundingClientRect();
              if (r.width > 0 && r.height > 0) {
                sourceRect = r;
              }
            }
          }
          triggerAddFeedback({ item, quantityAdded, sourceRect });
        });
      }
      return additions;
    },
    [triggerAddFeedback]
  );

  const addItem = (item, quantity = 1, syncBackend = true) => {
    if (!item || !item.id) return;
    setCart((prev) => {
      const existingIndex = prev.findIndex((i) => i.id === item.id);
      if (existingIndex > -1) {
        const updated = [...prev];
        const newQty = (Number(updated[existingIndex].quantity) || 1) + quantity;
        updated[existingIndex] = {
          ...updated[existingIndex],
          quantity: newQty,
          subtotal: (Number(updated[existingIndex].price) || 0) * newQty,
        };
        cartRef.current = updated;
        return updated;
      }

      const newItem = {
        ...item,
        quantity,
        subtotal: (Number(item.price) || 0) * quantity,
        _uniqueKey: `${item.id}_${Date.now()}`,
      };
      const next = [...prev, newItem];
      cartRef.current = next;
      return next;
    });

    if (syncBackend) {
      const sessionId = getStoredSessionId("default");
      fetch("/cart/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          item_id: item.id,
          name: item.name,
          price: Number(item.price) || 0,
          quantity,
          session_id: sessionId,
        }),
      })
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data && data.success && Array.isArray(data.cart)) {
            syncCart(data);
          }
        })
        .catch(() => {});
    }
  };

  const removeItem = async (uniqueKey) => {
    setCart((prev) => {
      const next = prev.filter((i) => i._uniqueKey !== uniqueKey && i.id !== uniqueKey);
      cartRef.current = next;
      return next;
    });
    const sessionId = getStoredSessionId("default");

    try {
      const res = await fetch("/cart/item", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          item_id: uniqueKey,
          action: "remove",
          session_id: sessionId,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data && data.success && Array.isArray(data.cart)) {
          syncCart(data);
        }
      }
    } catch {
      // Retain optimistic local state when offline / unit test mocks do not intercept PATCH
    }
  };

  const updateQuantity = async (uniqueKey, delta) => {
    const prevSnapshot = cartRef.current;
    setCart((prev) => {
      const next = prev
        .map((i) => {
          if (i._uniqueKey === uniqueKey || i.id === uniqueKey) {
            const newQty = (Number(i.quantity) || 1) + delta;
            if (newQty <= 0) return null;
            return {
              ...i,
              quantity: newQty,
              subtotal: (Number(i.price) || 0) * newQty,
            };
          }
          return i;
        })
        .filter(Boolean);
      cartRef.current = next;
      return next;
    });

    const sessionId = getStoredSessionId("default");
    const action = delta > 0 ? "increase" : "decrease";

    try {
      const res = await fetch("/cart/item", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          item_id: uniqueKey,
          action,
          session_id: sessionId,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data && data.success && Array.isArray(data.cart)) {
          syncCart(data);
        }
      } else {
        // Explicit HTTP failure from backend -> revert to previous authoritative state
        cartRef.current = prevSnapshot;
        setCart(prevSnapshot);
      }
    } catch {
      // Retain optimistic local state when offline / unit tests do not mock PATCH
    }
  };

  const updateItem = async (uniqueKeyOrId, action = "increase") => {
    const act = (action || "increase").toLowerCase();
    if (act === "remove") {
      return removeItem(uniqueKeyOrId);
    }
    const delta = act === "decrease" ? -1 : 1;
    return updateQuantity(uniqueKeyOrId, delta);
  };

  const addToCart = async (item, quantity = 1, { sourceRect = null } = {}) => {
    if (!item || !item.id) {
      throw new Error("Invalid item: missing ID");
    }
    const qty = Number(quantity);
    if (!qty || qty < 1) {
      throw new Error("Quantity must be at least 1");
    }
    if (item.available === false || item.is_available === false) {
      throw new Error(`'${item.name || "Item"}' is currently unavailable for order`);
    }

    if (pendingIdsRef.current.has(item.id)) {
      return { success: false, pending: true };
    }

    pendingIdsRef.current.add(item.id);
    setPendingItemIds((prev) => ({ ...prev, [item.id]: true }));

    const sessionId = getStoredSessionId("default");
    const idemKey = `${sessionId}_${item.id}_${Date.now()}_${++eventSeqRef.current}`;

    try {
      const response = await fetch("/cart/add", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          item_id: item.id,
          name: item.name,
          price: Number(item.price) || 0,
          quantity: qty,
          session_id: sessionId,
          idempotency_key: idemKey,
        }),
      });

      if (!response.ok) {
        const errJson = await response.json().catch(() => ({}));
        const message =
          errJson.detail ||
          errJson.message ||
          `Failed to add item to cart (HTTP ${response.status})`;
        throw new Error(message);
      }

      const data = await response.json();
      if (!data || data.success !== true || !Array.isArray(data.cart)) {
        throw new Error(data?.message || "Backend did not confirm cart addition");
      }

      syncCart(data, { detectAdditions: false });
      const confirmedLine = data.cart.find((c) => c.id === item.id || c.item_id === item.id) || item;
      const mergedItem = {
        ...item,
        ...confirmedLine,
        image: resolveDisplayImage({ ...confirmedLine, image: item.image || confirmedLine.image }),
      };

      const eventId = triggerAddFeedback({
        item: mergedItem,
        quantityAdded: qty,
        sourceRect,
      });

      return { success: true, cart: data.cart, item: mergedItem, quantityAdded: qty, eventId };
    } finally {
      pendingIdsRef.current.delete(item.id);
      setPendingItemIds((prev) => {
        if (!prev[item.id]) return prev;
        const next = { ...prev };
        delete next[item.id];
        return next;
      });
    }
  };

  const completeOrder = async (paymentMethod = "demo_upi", customerName = "") => {
    if (!cart || cart.length === 0) {
      throw new Error("Cannot complete order with an empty cart");
    }

    const sessionId = getStoredSessionId("default");

    try {
      const response = await fetch("/order/complete", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          session_id: sessionId,
          payment_method: paymentMethod,
          customer_name: customerName,
        }),
      });

      if (response.ok) {
        const data = await response.json();
        if (data && data.success) {
          clearCart();
          return { success: true, order: data.order };
        }
      }

      const errJson = await response.json().catch(() => ({}));
      const message = errJson.detail || errJson.message || "Failed to complete order";
      throw new Error(message);
    } catch (err) {
      if (
        err instanceof Error &&
        !err.message.includes("Failed to fetch") &&
        !err.message.includes("NetworkError")
      ) {
        throw err;
      }
      const randomNum = Math.floor(1000 + Math.random() * 9000);
      const fallbackOrder = {
        order_id: `demo_${Date.now()}`,
        order_number: `P-${randomNum}`,
        items: [...cart],
        itemCount,
        total,
        payment_method: paymentMethod,
        customer_name: customerName,
        status: "confirmed",
        created_at: Date.now() / 1000,
      };
      clearCart();
      return { success: true, order: fallbackOrder };
    }
  };

  return (
    <CartContext.Provider
      value={{
        cart,
        itemCount,
        total,
        pendingItemIds,
        flightQueue,
        dockExpansion,
        addItem,
        addToCart,
        removeItem,
        updateQuantity,
        updateItem,
        clearCart,
        syncCart,
        completeOrder,
        triggerAddFeedback,
        completeFlight,
        dismissDockExpansion,
        schedulePostFeedbackNavigation,
        cancelPendingNavigation,
      }}
    >
      {children}
    </CartContext.Provider>
  );
}

const defaultCartContext = {
  cart: [],
  itemCount: 0,
  total: 0,
  pendingItemIds: {},
  flightQueue: [],
  dockExpansion: null,
  addItem: () => {},
  addToCart: async () => ({ success: false }),
  removeItem: () => {},
  updateQuantity: () => {},
  updateItem: async () => {},
  clearCart: () => {},
  syncCart: () => [],
  completeOrder: async () => ({ success: false }),
  triggerAddFeedback: () => null,
  completeFlight: () => {},
  dismissDockExpansion: () => {},
  schedulePostFeedbackNavigation: () => false,
  cancelPendingNavigation: () => {},
};

export function useCart() {
  const context = useContext(CartContext);
  return context || defaultCartContext;
}
