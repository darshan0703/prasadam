import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import CompactHeader from "../components/CompactHeader";
import CartSummaryDock from "../components/CartSummaryDock";
import IngredientMatchBadge from "../components/IngredientMatchBadge";
import { useCart } from "../context/CartContext";
import { useVoiceConversation } from "../context/VoiceConversationProvider";
import { getMenuItemImage } from "../data/menuItemImageManifest";
import { getSectionImage } from "../data/prasadamSectionImages";
import defaultFallbackImg from "../assets/images/prasadam_hero.jpg";
import { syncScreen } from "../services/screenService";
import {
  cancelActiveClarification,
  fetchActiveClarification,
  submitClarificationSelection,
} from "../services/voice/conversationService";
import { getRoute } from "../utils/navigation";
import "./Categories.css";
import "../components/SectionItemsView.css";
import "./ClarificationPage.css";

function formatPrice(value) {
  const numeric = Number(value || 0);
  return Number.isInteger(numeric) ? `${numeric}` : numeric.toFixed(2);
}

function getClarificationKey(clarification) {
  if (!clarification || !clarification.active) {
    return "";
  }
  const optionIds = Array.isArray(clarification.options)
    ? clarification.options.map((opt) => opt.id).join(",")
    : "";
  const pending = Array.isArray(clarification.pending_requests)
    ? clarification.pending_requests.map((p) => `${p.query}:${p.quantity}`).join(",")
    : "";
  const dMode = clarification.display_mode || clarification.mode || "";
  const origQuery = clarification.original_query || clarification.query || "";
  const origQty = clarification.original_requested_quantity || clarification.requested_quantity || 1;
  const discQuery = clarification.discovery_query || "";
  return `${dMode}|${origQuery}|${clarification.query || ""}|${origQty}|${clarification.requested_quantity || 1}|${discQuery}|${optionIds}|${pending}`;
}

export default function ClarificationPage() {
  const location = useLocation();
  const navigate = useNavigate();
  const { syncCart, schedulePostFeedbackNavigation } = useCart();
  const { activeClarification, setActiveClarification } = useVoiceConversation();

  const initialClarification =
    location.state?.clarification?.active
      ? location.state.clarification
      : activeClarification?.active
        ? activeClarification
        : null;

  const [clarification, setClarification] = useState(initialClarification);
  const [loading, setLoading] = useState(!initialClarification);
  const [selectedId, setSelectedId] = useState(null);
  const [selectedOrderQty, setSelectedOrderQty] = useState(1);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const idempotencyKeyRef = useRef(null);
  const clarUpdateSeqRef = useRef(0);

  const clarificationKey = useMemo(
    () => getClarificationKey(clarification),
    [clarification]
  );

  // Clear local selection whenever we transition to a different ambiguity step.
  useEffect(() => {
    setSelectedId(null);
    setSelectedOrderQty(Number(clarification?.requested_quantity || 1));
    setSubmitting(false);
    setErrorMessage("");
    idempotencyKeyRef.current = null;
  }, [clarificationKey, clarification?.requested_quantity]);

  // Keep synced with router navigation state when transitioning between queued clarifications.
  useEffect(() => {
    if (location.state?.clarification?.active) {
      clarUpdateSeqRef.current += 1;
      setClarification(location.state.clarification);
      setActiveClarification(location.state.clarification);
      setLoading(false);
    }
  }, [location.state, setActiveClarification]);

  // Keep synced if a voice turn updates activeClarification while already on /clarification.
  useEffect(() => {
    if (activeClarification?.active) {
      const nextKey = getClarificationKey(activeClarification);
      if (nextKey && nextKey !== clarificationKey) {
        clarUpdateSeqRef.current += 1;
        setClarification(activeClarification);
        setLoading(false);
      }
    }
  }, [activeClarification, clarificationKey]);

  // Hydrate authoritative clarification state from backend on mount.
  useEffect(() => {
    let cancelled = false;
    const mountSeq = clarUpdateSeqRef.current;
    syncScreen("clarification").catch(() => { });

    fetchActiveClarification()
      .then((res) => {
        if (cancelled || clarUpdateSeqRef.current !== mountSeq) return;
        const remote = res?.clarification?.active ? res.clarification : null;
        if (remote) {
          setClarification(remote);
          setActiveClarification(remote);
        } else if (!location.state?.clarification?.active) {
          setClarification(null);
          setActiveClarification(null);
        }
      })
      .catch(() => {
        if (cancelled) return;
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
    // Only run on mount / location key navigation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.key]);

  const isBrowseMode = Boolean(
    clarification?.display_mode === "browse_selection" ||
    clarification?.mode === "browse_selection"
  );

  const options = useMemo(
    () => (Array.isArray(clarification?.options) ? clarification.options : []),
    [clarification]
  );

  const selectedItem = useMemo(
    () => options.find((opt) => opt.id === selectedId) || null,
    [options, selectedId]
  );

  const isSelectedUnavailable = Boolean(
    selectedItem &&
    (selectedItem.available === false || selectedItem.requires_review === true)
  );

  const effectiveOrderQty = useMemo(() => {
    if (!selectedItem) {
      return Number(clarification?.requested_quantity || 1);
    }
    if (
      Array.isArray(selectedItem.quantity_options) &&
      selectedItem.quantity_options.length > 0
    ) {
      return Number(selectedOrderQty || selectedItem.default_order_quantity || 1);
    }
    return Number(
      selectedItem.default_order_quantity ??
      clarification?.requested_quantity ??
      1
    );
  }, [selectedItem, selectedOrderQty, clarification?.requested_quantity]);

  const handleSelectCard = useCallback(
    (item) => {
      if (!item || submitting || cancelling) return;
      if (item.available === false || item.requires_review === true) return;
      setErrorMessage("");
      setSelectedId((prevId) => (prevId === item.id ? prevId : item.id));
      const nextDefaultQty = Number(
        item.default_order_quantity ?? clarification?.requested_quantity ?? 1
      );
      setSelectedOrderQty(nextDefaultQty > 0 ? nextDefaultQty : 1);
      idempotencyKeyRef.current = null;
    },
    [submitting, cancelling, clarification?.requested_quantity]
  );

  const handleConfirmSelection = useCallback(async () => {
    if (!selectedItem || isSelectedUnavailable || submitting || cancelling) {
      return;
    }

    if (isBrowseMode) {
      navigate("/product", {
        state: {
          item: selectedItem,
          sectionId: selectedItem.section_id || clarification?.origin_section_id,
          origin: "/clarification",
        },
      });
      return;
    }

    const qtyToSubmit = Math.max(1, Number(effectiveOrderQty || 1));
    if (!idempotencyKeyRef.current) {
      idempotencyKeyRef.current = `clarify_${Date.now()}_${selectedItem.id}_${qtyToSubmit}`;
    }

    setSubmitting(true);
    setErrorMessage("");

    try {
      const res = await submitClarificationSelection(
        selectedItem.id,
        qtyToSubmit,
        undefined,
        idempotencyKeyRef.current
      );

      if (res?.clarification?.active) {
        if (Array.isArray(res?.cart)) {
          syncCart(res);
        }
        setClarification(res.clarification);
        setActiveClarification(res.clarification);
        setSelectedId(null);
        idempotencyKeyRef.current = null;
        return;
      }

      const additions = Array.isArray(res?.cart)
        ? syncCart(res, { detectAdditions: true }) || []
        : [];
      setActiveClarification(null);
      const hasAddedItems = additions.length > 0 || (Array.isArray(res?.added_items) && res.added_items.length > 0);
      if (hasAddedItems) {
        if (additions.length > 0 && typeof schedulePostFeedbackNavigation === "function") {
          schedulePostFeedbackNavigation(
            () => navigate("/Categories", { replace: true }),
            { signature: "post_add_categories" }
          );
        } else {
          navigate("/Categories", { replace: true });
        }
        return;
      }

      const targetRoute = getRoute(res?.screen || "categories", {
        category_id: res?.category_id,
        section_id: res?.section_id,
      });
      navigate(targetRoute, { replace: true });
    } catch (err) {
      setErrorMessage(
        err?.message || "Unable to add the selected item. Please try again."
      );
      idempotencyKeyRef.current = null;
    } finally {
      setSubmitting(false);
    }
  }, [
    selectedItem,
    isSelectedUnavailable,
    isBrowseMode,
    clarification?.origin_section_id,
    submitting,
    cancelling,
    effectiveOrderQty,
    syncCart,
    schedulePostFeedbackNavigation,
    setActiveClarification,
    navigate,
  ]);

  const handleCancelClarification = useCallback(async () => {
    if (submitting || cancelling) return;
    setCancelling(true);
    setErrorMessage("");
    try {
      const res = await cancelActiveClarification();
      if (Array.isArray(res?.cart)) {
        syncCart(res);
      }
      setActiveClarification(null);
      const originRaw = location.state?.origin;
      const originObj = originRaw && typeof originRaw === "object" ? originRaw : {};
      const targetRoute = res?.screen
        ? getRoute(res.screen, {
          category_id:
            res?.category_id ?? originObj.category_id ?? clarification?.origin_category_id,
          section_id:
            res?.section_id ?? originObj.section_id ?? clarification?.origin_section_id,
        })
        : typeof originRaw === "string" && originRaw !== "/clarification"
          ? originRaw
          : getRoute(originObj.screen || clarification?.origin_screen || "categories", {
            category_id: originObj.category_id ?? clarification?.origin_category_id,
            section_id: originObj.section_id ?? clarification?.origin_section_id,
          });
      navigate(targetRoute, { replace: true });
    } catch (err) {
      setErrorMessage(err?.message || "Failed to cancel selection.");
    } finally {
      setCancelling(false);
    }
  }, [
    submitting,
    cancelling,
    syncCart,
    setActiveClarification,
    location.state,
    clarification,
    navigate,
  ]);

  const pendingQueue = Array.isArray(clarification?.pending_requests)
    ? clarification.pending_requests
    : [];
  const resolvedSoFar = Array.isArray(clarification?.resolved_selections)
    ? clarification.resolved_selections
    : [];

  return (
    <div className="prasadam-categories-page clarification-page">
      <div className="heritage-border-corner top-left"></div>
      <div className="heritage-border-corner top-right"></div>

      <CompactHeader
        onBack={handleCancelClarification}
        backLabel={isBrowseMode ? "Back to Menu" : "Cancel & Back"}
        subtitle={isBrowseMode ? "FILTERED MENU SELECTION" : "CHOOSE EXACT PRODUCT"}
        onOpenCart={() => navigate("/cart")}
      />

      <main className="clarification-stage">
        {loading ? (
          <div className="clarification-empty-card">
            <div className="clarification-empty-title">
              Loading matching products...
            </div>
          </div>
        ) : !clarification || !clarification.active || options.length === 0 ? (
          <div className="clarification-empty-card">
            <h1 className="clarification-empty-title">
              No product selection pending
            </h1>
            <p className="clarification-empty-subtitle">
              Browse the Prasadam menu or ask the cashier to start an order.
            </p>
            <button
              type="button"
              className="clarification-btn-primary"
              onClick={() => navigate("/Categories", { replace: true })}
            >
              Browse Full Menu
            </button>
          </div>
        ) : (
          <>
            <section className="clarification-hero-card">
              <div className="clarification-eyebrow-row">
                <span className="clarification-eyebrow-pill">
                  {options.length} Matching {options.length === 1 ? "Option" : "Options"}
                </span>
                {isBrowseMode && Number(clarification.definite_match_count || 0) > 0 && (
                  <span className="clarification-qty-pill">
                    Contains: {clarification.definite_match_count}
                  </span>
                )}
                {isBrowseMode && Number(clarification.optional_or_variable_count || 0) > 0 && (
                  <span className="clarification-eyebrow-pill">
                    Optional / varies: {clarification.optional_or_variable_count}
                  </span>
                )}
                {isBrowseMode && Number(clarification.explicitly_absent_count || 0) > 0 && (
                  <span className="clarification-qty-pill">
                    Explicitly absent: {clarification.explicitly_absent_count}
                  </span>
                )}
                {!isBrowseMode && Number(clarification.requested_quantity || 1) > 1 && (
                  <span className="clarification-qty-pill">
                    Requested Qty: {clarification.requested_quantity}
                  </span>
                )}
              </div>

              <h1 className="clarification-question-title">
                {clarification.question || "Which option would you like?"}
              </h1>

              <p className="clarification-helper-text">
                {isBrowseMode ? (
                  <>
                    Tap a product below, then tap <strong>View Details</strong> to inspect it. Nothing is added to your cart until you choose to add it.
                  </>
                ) : (
                  <>
                    Tap an available variety below to select it, then tap{" "}
                    <strong>Confirm Selection</strong>. Nothing is added until you confirm.
                  </>
                )}
              </p>

              {isBrowseMode &&
                (clarification?.matched_ingredients?.length > 0 ||
                  clarification?.excluded_ingredients?.length > 0) && (
                  <p className="clarification-ingredient-disclaimer" role="note">
                    Ingredient labels come from public culinary reference only. Please confirm strict dietary or allergy needs with counter staff.
                  </p>
                )}

              {(resolvedSoFar.length > 0 || pendingQueue.length > 0 || (isBrowseMode && clarification?.has_pending_order && clarification?.pending_order_summary)) && (
                <div className="clarification-progress-strips">
                  {isBrowseMode && clarification?.has_pending_order && clarification?.pending_order_summary && (
                    <div className="clarification-status-strip next">
                      Pending order paused:{" "}
                      {clarification.pending_order_summary.quantity || 1} ×{" "}
                      {clarification.pending_order_summary.query}
                    </div>
                  )}
                  {resolvedSoFar.length > 0 && (
                    <div className="clarification-status-strip added">
                      Added:{" "}
                      {resolvedSoFar
                        .map((item) => `${item.quantity} × ${item.name}`)
                        .join(", ")}
                    </div>
                  )}
                  {pendingQueue.length > 0 && (
                    <div className="clarification-status-strip next">
                      Next in your order:{" "}
                      {pendingQueue
                        .map((req) => `${req.quantity || 1} × ${req.query}`)
                        .join(", ")}
                    </div>
                  )}
                </div>
              )}
            </section>

            {errorMessage && (
              <div className="clarification-error-banner" role="alert">
                {errorMessage}
              </div>
            )}

            <div className="clarification-scroll-area">
              <div className="compact-menu-grid clarification-options-grid">
                {options.map((item) => {
                  const isUnavailable =
                    item.available === false || item.requires_review === true;
                  const isSelected = selectedId === item.id;
                  const manifestImg = getMenuItemImage(item.id);
                  const sectionFallback = getSectionImage(item.section_id, defaultFallbackImg);
                  const imageSrc =
                    item.image ||
                    manifestImg ||
                    item.image_url ||
                    sectionFallback ||
                    defaultFallbackImg;
                  const statusBadgeText =
                    item.available === false
                      ? "UNAVAILABLE"
                      : item.requires_review === true
                        ? "NEEDS CONFIRMATION"
                        : "";

                  return (
                    <div
                      key={item.id}
                      role="button"
                      tabIndex={isUnavailable ? -1 : 0}
                      aria-disabled={isUnavailable}
                      aria-pressed={isSelected}
                      className={`menu-compact-card clarification-option-card ${isSelected ? "selected" : ""
                        } ${isUnavailable ? "unavailable" : ""}`}
                      onClick={() => handleSelectCard(item)}
                      onKeyDown={(e) => {
                        if (!isUnavailable && (e.key === "Enter" || e.key === " ")) {
                          e.preventDefault();
                          handleSelectCard(item);
                        }
                      }}
                    >
                      <div className="card-media-wrapper">
                        <img
                          src={imageSrc}
                          alt={item.name}
                          className="card-landscape-img"
                          loading="lazy"
                          onError={(e) => {
                            if (
                              manifestImg &&
                              !e.currentTarget.dataset.triedManifest &&
                              imageSrc !== manifestImg
                            ) {
                              e.currentTarget.dataset.triedManifest = "1";
                              e.currentTarget.src = manifestImg;
                              return;
                            }
                            e.currentTarget.onerror = null;
                            e.currentTarget.src = sectionFallback || defaultFallbackImg;
                          }}
                        />

                        {item.is_veg !== false && (
                          <div className="card-veg-badge" title="100% Pure Vegetarian">
                            <div className="card-veg-symbol-outer">
                              <div className="card-veg-symbol-dot" />
                            </div>
                            <span className="card-veg-label">PURE VEG</span>
                          </div>
                        )}

                        {isSelected && (
                          <div className="clarification-selected-badge">
                            Selected
                          </div>
                        )}

                        {isUnavailable && (
                          <div className="card-unavailable-badge">
                            {statusBadgeText || "UNAVAILABLE"}
                          </div>
                        )}
                      </div>

                      <div className="card-body-content clarification-card-body">
                        <div className="clarification-section-tag">
                          {item.section_name || "Prasadam Special"}
                        </div>

                        <h2 className="card-dish-name clarification-item-title">
                          {item.name}
                        </h2>

                        {(item.kannadaName || item.kannada_name) && (
                          <div className="card-dish-kannada" lang="kn">
                            {item.kannadaName || item.kannada_name}
                          </div>
                        )}

                        {item.ingredient_match && (
                          <IngredientMatchBadge match={item.ingredient_match} compact />
                        )}

                        {(item.pack_note ||
                          item.description ||
                          item.culinary_summary?.taste_profile) && (
                            <p className="clarification-item-note">
                              {item.pack_note ||
                                item.description ||
                                item.culinary_summary?.taste_profile}
                            </p>
                          )}

                        {!isBrowseMode &&
                          isSelected &&
                          Array.isArray(item.quantity_options) &&
                          item.quantity_options.length > 1 && (
                            <div
                              className="clarification-pack-choices"
                              onClick={(e) => e.stopPropagation()}
                            >
                              {item.quantity_options.map((opt) => (
                                <button
                                  key={opt.order_quantity}
                                  type="button"
                                  className={`clarification-pack-chip ${effectiveOrderQty === opt.order_quantity
                                    ? "active"
                                    : ""
                                    }`}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setSelectedOrderQty(opt.order_quantity);
                                    idempotencyKeyRef.current = null;
                                  }}
                                >
                                  {opt.label}
                                </button>
                              ))}
                            </div>
                          )}

                        <div className="card-footer-action clarification-card-footer">
                          <span className="card-price-display">
                            ₹{formatPrice(item.price)}
                          </span>
                          <span
                            className={`clarification-pick-indicator ${isSelected ? "active" : ""
                              }`}
                          >
                            {isUnavailable
                              ? "Unavailable"
                              : isSelected
                                ? "Chosen"
                                : "Tap to Select"}
                          </span>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="clarification-action-bar">
              <button
                type="button"
                className="clarification-btn-secondary"
                disabled={submitting || cancelling}
                onClick={handleCancelClarification}
              >
                {cancelling
                  ? isBrowseMode
                    ? "Returning..."
                    : "Cancelling..."
                  : isBrowseMode
                    ? "Back to Menu"
                    : "Cancel Order Step"}
              </button>

              <button
                type="button"
                className="clarification-btn-primary"
                disabled={!selectedItem || isSelectedUnavailable || submitting || cancelling}
                onClick={handleConfirmSelection}
              >
                {isBrowseMode
                  ? selectedItem
                    ? `View Details: ${selectedItem.name}`
                    : "Select a Product Above"
                  : submitting
                    ? "Adding to Cart..."
                    : selectedItem
                      ? `Confirm: Add ${effectiveOrderQty} × ${selectedItem.name} (₹${formatPrice(
                        Number(selectedItem.price || 0) * effectiveOrderQty
                      )})`
                      : "Select an Option Above"}
              </button>
            </div>
          </>
        )}
      </main>

      <CartSummaryDock onViewCart={() => navigate("/cart")} />
    </div>
  );
}
