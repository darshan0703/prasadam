import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useCart, FLIGHT_DURATION_MS } from "../context/CartContext";
import "./AddToCartAnimation.css";

function getFallbackOriginRect() {
  const vw = typeof window !== "undefined" ? window.innerWidth : 1080;
  const vh = typeof window !== "undefined" ? window.innerHeight : 1920;
  const width = Math.max(120, Math.min(200, vw * 0.22));
  const height = Math.round(width * 0.72);
  return {
    left: vw / 2 - width / 2,
    top: vh * 0.34 - height / 2,
    width,
    height,
  };
}

function getTargetRect() {
  if (typeof document !== "undefined") {
    const targetEl = document.querySelector('[data-cart-target="dock-icon"]');
    if (targetEl && typeof targetEl.getBoundingClientRect === "function") {
      const r = targetEl.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        return r;
      }
    }
  }
  const vw = typeof window !== "undefined" ? window.innerWidth : 1080;
  const vh = typeof window !== "undefined" ? window.innerHeight : 1920;
  return {
    left: vw * 0.12,
    top: vh * 0.92,
    width: 48,
    height: 48,
  };
}

/**
 * Evaluates a smooth quadratic Bezier arc point (t in [0, 1]) between start center
 * and destination cart icon center, lifting gently along a natural upward/inward curve.
 */
function buildCurvedKeyframes(start, dest) {
  const startCx = start.left + start.width / 2;
  const startCy = start.top + start.height / 2;
  const destCx = dest.left + dest.width / 2;
  const destCy = dest.top + dest.height / 2;

  const dx = destCx - startCx;
  const dy = destCy - startCy;
  const endScale = Math.max(0.18, Math.min(0.42, (dest.width * 0.65) / Math.max(1, start.width)));

  // Control point lifts upward before sweeping into the cart dock
  const liftY = -Math.min(130, Math.max(54, Math.abs(dy) * 0.22));
  const ctrlX = dx * 0.38;
  const ctrlY = Math.min(0, dy * 0.28) + liftY;

  const quadPoint = (t) => {
    const inv = 1 - t;
    return {
      x: 2 * inv * t * ctrlX + t * t * dx,
      y: 2 * inv * t * ctrlY + t * t * dy,
    };
  };

  const stops = [0, 0.18, 0.45, 0.78, 1];
  const scales = [1, 1.04, 0.84, 0.48, endScale];
  const opacities = [1, 1, 1, 0.94, 0];

  return {
    dx,
    dy,
    endScale,
    keyframes: stops.map((t, i) => {
      const pt = quadPoint(t);
      return {
        transform: `translate3d(${pt.x.toFixed(1)}px, ${pt.y.toFixed(1)}px, 0) scale(${scales[i].toFixed(3)})`,
        opacity: opacities[i],
        offset: t,
      };
    }),
  };
}

function FlyingCartItem({ flight, onComplete }) {
  const thumbRef = useRef(null);
  const [layout, setLayout] = useState(null);
  const [cssFlying, setCssFlying] = useState(false);

  useLayoutEffect(() => {
    const start = flight.sourceRect || getFallbackOriginRect();
    const dest = getTargetRect();
    const curve = buildCurvedKeyframes(start, dest);
    setLayout({
      left: start.left,
      top: start.top,
      width: start.width,
      height: start.height,
      ...curve,
    });
  }, [flight]);

  useEffect(() => {
    if (!layout) return undefined;
    const duration = Math.max(200, Number(flight.durationMs) || FLIGHT_DURATION_MS);
    const el = thumbRef.current;
    let finished = false;
    const finishOnce = () => {
      if (finished) return;
      finished = true;
      onComplete(flight.eventId);
    };

    let waapiAnim = null;
    let raf1 = 0;
    let raf2 = 0;

    if (el && typeof el.animate === "function") {
      try {
        waapiAnim = el.animate(layout.keyframes, {
          duration,
          easing: "cubic-bezier(0.32, 0.08, 0.24, 1)",
          fill: "forwards",
        });
        if (waapiAnim?.finished) {
          waapiAnim.finished.then(finishOnce).catch(finishOnce);
        }
      } catch {
        waapiAnim = null;
      }
    }

    if (!waapiAnim) {
      raf1 = window.requestAnimationFrame(() => {
        raf2 = window.requestAnimationFrame(() => {
          setCssFlying(true);
        });
      });
    }

    const fallbackTimer = window.setTimeout(finishOnce, duration + 60);

    return () => {
      if (waapiAnim && typeof waapiAnim.cancel === "function") {
        try {
          waapiAnim.cancel();
        } catch {
          // Ignore cancel error
        }
      }
      if (raf1) window.cancelAnimationFrame(raf1);
      if (raf2) window.cancelAnimationFrame(raf2);
      window.clearTimeout(fallbackTimer);
    };
  }, [layout, flight.durationMs, flight.eventId, onComplete]);

  if (!layout) return null;

  const durationMs = Math.max(200, Number(flight.durationMs) || FLIGHT_DURATION_MS);
  const fallbackStyle =
    thumbRef.current && typeof thumbRef.current.animate === "function"
      ? {}
      : {
          transition: `transform ${durationMs}ms cubic-bezier(0.22, 1, 0.36, 1), opacity ${durationMs}ms ease-out`,
          transform: cssFlying
            ? `translate3d(${layout.dx}px, ${layout.dy}px, 0) scale(${layout.endScale})`
            : "translate3d(0px, 0px, 0) scale(1)",
          opacity: cssFlying ? 0 : 1,
        };

  return (
    <div
      ref={thumbRef}
      className="flying-cart-thumbnail"
      style={{
        left: `${layout.left}px`,
        top: `${layout.top}px`,
        width: `${layout.width}px`,
        height: `${layout.height}px`,
        ...fallbackStyle,
      }}
      data-testid={`flying-cart-item-${flight.item?.id || "item"}`}
      aria-hidden="true"
    >
      <img src={flight.imageSrc} alt="" className="flying-cart-img" />
    </div>
  );
}

export function AddToCartAnimation() {
  const { flightQueue, completeFlight } = useCart();

  if (typeof document === "undefined" || !flightQueue || flightQueue.length === 0) {
    return null;
  }

  return createPortal(
    <div
      className="add-to-cart-animation-layer"
      data-testid="add-to-cart-animation-layer"
      aria-hidden="true"
    >
      {flightQueue.map((flight) => (
        <FlyingCartItem
          key={flight.eventId}
          flight={flight}
          onComplete={completeFlight}
        />
      ))}
    </div>,
    document.body
  );
}

export default AddToCartAnimation;
