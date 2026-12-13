import { createContext, useContext, useCallback } from "react";
import { recordAuxPerfCall } from "../utils/perfTracker";
import { isVoiceDebugEnabled } from "../services/voice/voiceLogger";

const UIActionContext = createContext(null);

export function UIActionProvider({ children }) {
  const executeUIAction = useCallback((action, value, extra) => {
    if (typeof window === "undefined") return;

    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    if (isVoiceDebugEnabled()) {
      console.log("EXECUTING KIOSK UI ACTION:", action, value);
    }

    window.dispatchEvent(
      new CustomEvent("kiosk-ui-action", {
        detail: {
          action,
          value,
          extra,
          ...(typeof extra === "object" ? extra : {}),
        },
      })
    );
    if (typeof performance !== "undefined") {
      recordAuxPerfCall("executeUIAction", performance.now() - t0, { action });
    }
  }, []);

  return (
    <UIActionContext.Provider value={{ executeUIAction }}>
      {children}
    </UIActionContext.Provider>
  );
}

const defaultUIActionContext = {
  executeUIAction: (action, value, extra) => {
    if (typeof window === "undefined") return;
    window.dispatchEvent(
      new CustomEvent("kiosk-ui-action", {
        detail: {
          action,
          value,
          extra,
          ...(typeof extra === "object" ? extra : {}),
        },
      })
    );
  },
};

export function useUIAction() {
  const context = useContext(UIActionContext);
  return context || defaultUIActionContext;
}
