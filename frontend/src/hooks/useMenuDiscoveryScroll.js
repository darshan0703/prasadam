import { useEffect, useRef } from "react";

export const DISCOVERY_TIMING = {
  initialDelayMs: 150,
  scrollDownMs: 400,
  pauseAtPeakMs: 150,
  scrollUpMs: 500,
  totalMs: 1200,
};

const DEFAULT_SCROLL_OFFSET_PX = 220;
const MIN_TARGET_SCROLL_OFFSET_PX = 180;
const MAX_TARGET_SCROLL_OFFSET_PX = 240;
const MIN_OVERFLOW_PX = 16;
const USER_SCROLL_TOLERANCE_PX = 4;

let pendingProductReturnSectionId = null;

// Active voice-discovery synchronization gates keyed by sectionId
const pendingDiscoveryGates = new Map();
const activeSectionMountCounts = new Map();

export function isSectionDiscoveryMounted(sectionId) {
  if (!sectionId) return false;
  return (activeSectionMountCounts.get(sectionId) || 0) > 0;
}

export function completeDiscoveryGateIfUnmounted(sectionId) {
  if (!sectionId) return false;
  if (!isSectionDiscoveryMounted(sectionId)) {
    settleDiscoveryGate(sectionId, "completed");
    return true;
  }
  return false;
}

function settleDiscoveryGate(sectionId, outcome) {
  if (!sectionId) return;
  const gate = pendingDiscoveryGates.get(sectionId);
  if (!gate || gate.settled) return;
  gate.settled = true;
  pendingDiscoveryGates.delete(sectionId);
  if (gate.abortCleanup) {
    gate.abortCleanup();
  }
  gate.resolve(outcome);
}

/**
 * Arms a synchronization promise that resolves when the discovery animation for
 * `sectionId` completes/skips/is interrupted by the customer ("completed"),
 * or cancels if the user navigates away or the turn aborts ("cancelled").
 */
export function armMenuDiscoveryWait(sectionId, signal = null) {
  if (!sectionId) return Promise.resolve("completed");

  // Any older pending category gate is superseded
  for (const activeId of Array.from(pendingDiscoveryGates.keys())) {
    if (activeId !== sectionId) {
      settleDiscoveryGate(activeId, "cancelled");
    }
  }
  if (pendingDiscoveryGates.has(sectionId)) {
    settleDiscoveryGate(sectionId, "cancelled");
  }

  let resolveFn;
  const promise = new Promise((resolve) => {
    resolveFn = resolve;
  });

  const gate = {
    sectionId,
    settled: false,
    resolve: resolveFn,
    abortCleanup: null,
  };

  if (signal) {
    if (signal.aborted) {
      gate.settled = true;
      resolveFn("cancelled");
      return promise;
    }
    const onAbort = () => settleDiscoveryGate(sectionId, "cancelled");
    signal.addEventListener("abort", onAbort, { once: true });
    gate.abortCleanup = () => signal.removeEventListener("abort", onAbort);
  }

  pendingDiscoveryGates.set(sectionId, gate);
  return promise;
}

/**
 * Records that the customer opened a product detail page from `sectionId`
 * so returning back to that same category does not replay discovery scroll.
 */
export function markProductDetailNavigation(sectionId) {
  pendingProductReturnSectionId = sectionId || null;
}

/**
 * Clears any pending product-detail return marker when leaving the category flow
 * (e.g. returning to top-level Categories grid).
 */
export function clearProductReturnMarker() {
  pendingProductReturnSectionId = null;
}

function smootherStep(t) {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function resolveScrollDistancePx(container) {
  const firstCard = container.querySelector?.(".menu-compact-card");
  const cardHeight = firstCard?.offsetHeight || 0;
  if (cardHeight <= 0) {
    return DEFAULT_SCROLL_OFFSET_PX;
  }
  const scaled = Math.round(cardHeight * 0.55);
  return Math.max(
    MIN_TARGET_SCROLL_OFFSET_PX,
    Math.min(MAX_TARGET_SCROLL_OFFSET_PX, scaled)
  );
}

/**
 * Subtle one-shot scroll discovery cue (~1.2s total) for overflowing category product lists.
 * Signals any armed voice synchronization gate upon natural completion, skip, or user override,
 * and cancels stale voice if unmounted or navigated away before finishing.
 */
export function useMenuDiscoveryScroll({ containerRef, sectionId, ready, isEmpty = false }) {
  const animatedMountSectionRef = useRef(null);
  const completedThisVisitRef = useRef(false);

  // If section finishes loading with 0 items, unblock pending voice immediately
  useEffect(() => {
    if (sectionId && isEmpty) {
      completedThisVisitRef.current = true;
      settleDiscoveryGate(sectionId, "completed");
    }
  }, [sectionId, isEmpty]);

  // Cancel any unfinished gate if the user genuinely navigates away before discovery completes
  // (using mount ref-count + microtask so React StrictMode dev double-mount never false-cancels)
  useEffect(() => {
    completedThisVisitRef.current = false;
    if (sectionId) {
      activeSectionMountCounts.set(
        sectionId,
        (activeSectionMountCounts.get(sectionId) || 0) + 1
      );
    }
    return () => {
      if (!sectionId) return;
      const nextCount = Math.max(0, (activeSectionMountCounts.get(sectionId) || 1) - 1);
      if (nextCount === 0) {
        activeSectionMountCounts.delete(sectionId);
      } else {
        activeSectionMountCounts.set(sectionId, nextCount);
      }
      queueMicrotask(() => {
        if (!activeSectionMountCounts.has(sectionId) && !completedThisVisitRef.current) {
          settleDiscoveryGate(sectionId, "cancelled");
        }
      });
    };
  }, [sectionId]);

  useEffect(() => {
    const el = containerRef?.current;
    if (!ready || !el || !sectionId) return undefined;

    if (pendingProductReturnSectionId) {
      const returningSameSection = pendingProductReturnSectionId === sectionId;
      pendingProductReturnSectionId = null;
      if (returningSameSection) {
        animatedMountSectionRef.current = sectionId;
        completedThisVisitRef.current = true;
        settleDiscoveryGate(sectionId, "completed");
        return undefined;
      }
    }

    if (animatedMountSectionRef.current === sectionId) {
      completedThisVisitRef.current = true;
      settleDiscoveryGate(sectionId, "completed");
      return undefined;
    }

    if (
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      animatedMountSectionRef.current = sectionId;
      completedThisVisitRef.current = true;
      settleDiscoveryGate(sectionId, "completed");
      return undefined;
    }

    let cancelled = false;
    let delayTimer = null;
    let pauseTimer = null;
    let rafId = null;
    let activeProgrammaticPhase = false;
    let lastProgrammaticTop = el.scrollTop || 0;

    const finishDiscovery = (outcome = "completed") => {
      completedThisVisitRef.current = outcome === "completed";
      settleDiscoveryGate(sectionId, outcome);
    };

    const cancelAnimation = (unblockVoice = true) => {
      if (cancelled) return;
      cancelled = true;
      activeProgrammaticPhase = false;
      if (delayTimer !== null) {
        clearTimeout(delayTimer);
        delayTimer = null;
      }
      if (pauseTimer !== null) {
        clearTimeout(pauseTimer);
        pauseTimer = null;
      }
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (unblockVoice) {
        finishDiscovery("completed");
      }
    };

    const handleUserGesture = () => {
      cancelAnimation(true);
    };

    const handleScroll = () => {
      if (cancelled) return;
      if (!activeProgrammaticPhase) {
        if (el.scrollTop > USER_SCROLL_TOLERANCE_PX) {
          cancelAnimation(true);
        }
        return;
      }
      if (Math.abs(el.scrollTop - lastProgrammaticTop) > USER_SCROLL_TOLERANCE_PX) {
        cancelAnimation(true);
      }
    };

    el.addEventListener("touchstart", handleUserGesture, { passive: true });
    el.addEventListener("pointerdown", handleUserGesture, { passive: true });
    el.addEventListener("wheel", handleUserGesture, { passive: true });
    el.addEventListener("scroll", handleScroll, { passive: true });

    const animateScroll = (fromTop, toTop, durationMs, onDone) => {
      if (cancelled) return;
      const startTime = performance.now();

      const step = (now) => {
        if (cancelled) return;
        const elapsed = now - startTime;
        const progress = Math.min(1, elapsed / durationMs);
        const nextTop = fromTop + (toTop - fromTop) * smootherStep(progress);
        lastProgrammaticTop = nextTop;
        el.scrollTop = nextTop;

        if (progress < 1) {
          rafId = requestAnimationFrame(step);
        } else {
          rafId = null;
          onDone?.();
        }
      };

      rafId = requestAnimationFrame(step);
    };

    delayTimer = setTimeout(() => {
      delayTimer = null;
      if (cancelled) return;

      const maxScroll = el.scrollHeight - el.clientHeight;
      if (maxScroll <= MIN_OVERFLOW_PX || el.scrollTop > USER_SCROLL_TOLERANCE_PX) {
        animatedMountSectionRef.current = sectionId;
        finishDiscovery("completed");
        return;
      }

      animatedMountSectionRef.current = sectionId;
      const startTop = el.scrollTop;
      const desiredOffset = resolveScrollDistancePx(el);
      const peakTop = Math.min(startTop + desiredOffset, startTop + maxScroll);
      if (peakTop - startTop <= MIN_OVERFLOW_PX) {
        finishDiscovery("completed");
        return;
      }

      activeProgrammaticPhase = true;
      lastProgrammaticTop = startTop;

      animateScroll(startTop, peakTop, DISCOVERY_TIMING.scrollDownMs, () => {
        if (cancelled) return;
        pauseTimer = setTimeout(() => {
          pauseTimer = null;
          if (cancelled) return;
          animateScroll(peakTop, startTop, DISCOVERY_TIMING.scrollUpMs, () => {
            activeProgrammaticPhase = false;
            finishDiscovery("completed");
          });
        }, DISCOVERY_TIMING.pauseAtPeakMs);
      });
    }, DISCOVERY_TIMING.initialDelayMs);

    return () => {
      // Unmount / section switch: stop timers cleanly without emitting "completed";
      // the section cleanup effect above settles any unfinished gate as "cancelled".
      cancelAnimation(false);
      el.removeEventListener("touchstart", handleUserGesture);
      el.removeEventListener("pointerdown", handleUserGesture);
      el.removeEventListener("wheel", handleUserGesture);
      el.removeEventListener("scroll", handleScroll);
    };
  }, [containerRef, sectionId, ready]);
}
