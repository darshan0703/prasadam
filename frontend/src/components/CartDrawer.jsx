import { useNavigate } from "react-router-dom";
import { useCart } from "../context/CartContext";

/**
 * Shared slide-over / modal cart tray used across Categories, MenuItems, and ProductPage.
 */
export function CartDrawer({ open, onClose, cartOrigin }) {
  const navigate = useNavigate();
  const { cart, total, clearCart } = useCart();

  if (!open) return null;

  return (
    <div className="cart-drawer-overlay" onClick={onClose}>
      <div
        className="cart-drawer-content"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Your Order Tray"
      >
        <div className="drawer-header">
          <div className="drawer-title-group">
            <h3 className="drawer-title">Your Order Tray</h3>
            <span className="drawer-kannada" lang="kn">
              ನಿಮ್ಮ ಆಹಾರ ತಟ್ಟೆ
            </span>
          </div>
          <button type="button" className="drawer-close-btn" onClick={onClose}>
            ✕ Close
          </button>
        </div>

        <div className="drawer-items-list">
          {cart.length === 0 ? (
            <div className="drawer-empty-state">
              <p>Your cart is empty.</p>
              <span>Select items from any menu section to build your order.</span>
            </div>
          ) : (
            cart.map((item) => (
              <div key={item._uniqueKey || item.id} className="drawer-item-row">
                <div className="drawer-item-info">
                  <span className="drawer-item-name">{item.name}</span>
                  <span className="drawer-item-price">
                    ₹ {item.price} × {item.quantity}
                  </span>
                </div>
                <span className="drawer-item-subtotal">
                  ₹ {(Number(item.price) || 0) * (Number(item.quantity) || 1)}
                </span>
              </div>
            ))
          )}
        </div>

        <div className="drawer-footer">
          <div className="drawer-total-row">
            <span>Total Amount / ಒಟ್ಟು:</span>
            <strong>₹ {total.toLocaleString("en-IN")}/-</strong>
          </div>
          <div className="drawer-action-buttons">
            <button
              type="button"
              className="drawer-clear-btn"
              onClick={clearCart}
              disabled={cart.length === 0}
            >
              Clear Cart
            </button>
            <button
              type="button"
              className="drawer-continue-btn"
              onClick={onClose}
            >
              Continue Browsing
            </button>
            {cart.length > 0 && (
              <button
                type="button"
                className="drawer-checkout-btn"
                onClick={() => {
                  onClose();
                  navigate("/cart", { state: { origin: cartOrigin } });
                }}
              >
                <span>Review & Pay</span>
                <span>→</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default CartDrawer;
