import { useNavigate, useLocation } from "react-router-dom";
import { ShoppingBag, ArrowRight } from "lucide-react";
import { useCart } from "../context/CartContext";
import "./CartSummaryDock.css";

export function CartSummaryDock({ onViewCart }) {
  const navigate = useNavigate();
  const location = useLocation();
  const { itemCount, total, dockExpansion, cancelPendingNavigation, dismissDockExpansion } = useCart();
  const count = Number(itemCount) || 0;
  const cartTotal = Number(total) || 0;
  const isEmpty = count === 0;
  const isExpanded = Boolean(dockExpansion);
  const isCollapsing = Boolean(dockExpansion?.isCollapsing);

  const handleAction = () => {
    cancelPendingNavigation?.();
    dismissDockExpansion?.();
    if (onViewCart) {
      onViewCart();
    } else {
      navigate("/cart", { state: { origin: `${location.pathname}${location.search}` } });
    }
  };

  return (
    <footer
      className={`cart-summary-dock ${isExpanded ? "dock-has-expansion" : ""}`}
      data-testid="cart-summary-dock"
    >
      <div
        className={`cart-dock-card ${
          isExpanded
            ? isCollapsing
              ? "cart-dock-collapsing"
              : "cart-dock-expanded"
            : ""
        }`}
      >
        {dockExpansion && (
          <div
            className={`cart-dock-confirmation-shelf ${isCollapsing ? "collapsing" : "expanded"}`}
            role="status"
            aria-live="polite"
            data-testid="cart-added-confirmation"
          >
            <div className="cart-dock-confirmation-inner">
              <div className="expansion-product-thumb">
                <img
                  src={dockExpansion.imageSrc}
                  alt={dockExpansion.name}
                  className="expansion-product-img"
                />
              </div>

              <div className="expansion-details">
                <div className="expansion-confirm-row">
                  <span className="expansion-accent-dot" aria-hidden="true" />
                  <span className="expansion-status-text">Added to your order</span>
                  {dockExpansion.itemsAddedInBurst > 1 && (
                    <span className="expansion-burst-pill">
                      {dockExpansion.itemsAddedInBurst} items • +{dockExpansion.totalAddedInBurst}
                    </span>
                  )}
                </div>
                <span className="expansion-item-name">{dockExpansion.name}</span>
              </div>

              <div
                className="expansion-qty-badge"
                aria-label={`Quantity added ${dockExpansion.quantityAdded}`}
              >
                <span className="expansion-qty-label">QTY</span>
                <span className="expansion-qty-num">× {dockExpansion.quantityAdded}</span>
              </div>
            </div>
          </div>
        )}

        <div className="cart-dock-summary-row">
          {/* Left: Cart Info & Quantity Badge */}
          <div className="cart-dock-left">
            <div className="cart-icon-wrapper" data-cart-target="dock-icon">
              <ShoppingBag size={30} className="cart-dock-icon" />
              {count > 0 && <span className="cart-qty-badge">{count}</span>}
            </div>

            <div className="cart-text-group">
              <div className="cart-title-row">
                <span className="cart-main-label">Your Order Summary</span>
                <span className="cart-kannada-label" lang="kn">ನಿಮ್ಮ ಆದೇಶ</span>
              </div>
              <span className="cart-status-hint">
                {isEmpty
                  ? "Cart is empty • Select items from categories"
                  : `${count} ${count === 1 ? "item" : "items"} added to your tray`}
              </span>
            </div>
          </div>

          {/* Center: Live Running Total */}
          <div className="cart-dock-center">
            <span className="total-label-text">TOTAL / ಒಟ್ಟು</span>
            <span className="total-amount-display">
              ₹ {cartTotal.toLocaleString("en-IN")}/-
            </span>
          </div>

          {/* Right: Review / View Cart Action */}
          <div className="cart-dock-right">
            <button
              type="button"
              className={`cart-action-btn ${isEmpty ? "disabled" : "active"}`}
              onClick={handleAction}
              disabled={isEmpty}
              aria-label="Review and pay"
            >
              <span>{isEmpty ? "TRAY EMPTY" : "VIEW CART"}</span>
              <ArrowRight size={24} className="btn-arrow" />
            </button>
          </div>
        </div>
      </div>
    </footer>
  );
}

export default CartSummaryDock;
