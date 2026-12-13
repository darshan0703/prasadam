import { useEffect, useRef } from "react";

/**
 * Subscribes once to `kiosk-ui-action` custom events while always invoking the
 * latest render's handler, preventing stale closures inside page listeners.
 */
export function useUIActionListener(handler) {
  const handlerRef = useRef(handler);
  handlerRef.current = handler;

  useEffect(() => {
    if (typeof window === "undefined") return undefined;
    const listener = (event) => {
      handlerRef.current?.(event);
    };
    window.addEventListener("kiosk-ui-action", listener);
    return () => window.removeEventListener("kiosk-ui-action", listener);
  }, []);
}
