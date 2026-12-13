import { useState, useEffect } from "react";
import { useNavigate, useSearchParams, useLocation } from "react-router-dom";
import CompactHeader from "../components/CompactHeader";
import SectionItemsView from "../components/SectionItemsView";
import CartSummaryDock from "../components/CartSummaryDock";
import CartDrawer from "../components/CartDrawer";
import { findSectionById } from "../data/prasadamMenuStructure";
import { useUIActionListener } from "../hooks/useUIActionListener";
import { syncScreen } from "../services/screenService";
import "./Categories.css";

/**
 * Dedicated Menu Items Page
 * Supports direct routing to /menu-items?section=...
 * Reuses the approved Compact Grid design and shared Prasadam components.
 */
export function MenuItems() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const location = useLocation();
  const [showCartDrawer, setShowCartDrawer] = useState(false);

  const querySection = searchParams.get("section");
  const stateSection = location.state?.section_id || location.state?.section;
  const sectionId = querySection || stateSection;

  useEffect(() => {
    if (!sectionId) {
      console.warn("MenuItems loaded without section identifier, redirecting to /Categories");
      navigate("/Categories", { replace: true });
    }
  }, [sectionId, navigate]);

  const activeSection = sectionId ? findSectionById(sectionId) : null;
  const activeGroup = activeSection?.group;
  const isSingleSectionGroup = (activeGroup?.sections?.length || 0) === 1;

  useEffect(() => {
    if (sectionId) {
      syncScreen("menu_items", { section_id: sectionId });
    }
    setShowCartDrawer(false);
  }, [sectionId]);

  const handleBackNavigation = () => {
    if (activeGroup?.id && !isSingleSectionGroup) {
      navigate(`/Categories?group=${activeGroup.id}`);
    } else {
      navigate("/Categories");
    }
  };

  useUIActionListener((event) => {
    const { action } = event.detail || {};
    if (action === "go_back") {
      handleBackNavigation();
    }
  });

  if (!activeSection) {
    return (
      <div className="prasadam-categories-page">
        <CompactHeader
          onBack={handleBackNavigation}
          backLabel="Back to Categories"
          subtitle="MENU ITEMS"
          onOpenCart={() => setShowCartDrawer(true)}
        />
        <main className="categories-stage-area" style={{ display: "flex", justifyContent: "center", alignItems: "center", minHeight: "300px" }}>
          <p style={{ color: "var(--heritage-cream)", fontSize: "1.2rem" }}>
            Navigating to category menu...
          </p>
        </main>
      </div>
    );
  }

  return (
    <div className="prasadam-categories-page">
      {/* Heritage Frame Corner Brackets */}
      <div className="heritage-border-corner top-left" />
      <div className="heritage-border-corner top-right" />
      <div className="heritage-border-corner bottom-left" />
      <div className="heritage-border-corner bottom-right" />

      {/* Compact Branded Header */}
      <CompactHeader
        onBack={handleBackNavigation}
        backLabel={
          activeGroup && !isSingleSectionGroup
            ? `Back to ${activeGroup.titleEnglish}`
            : "Back to Categories"
        }
        subtitle={activeSection?.canonicalName || "MENU ITEMS"}
        onOpenCart={() => setShowCartDrawer(true)}
      />

      {/* Main Browsing Stage: 2-Column Compact Grid */}
      <main className="categories-stage-area">
        <SectionItemsView section={activeSection} />
      </main>

      {/* Persistent Bottom Cart Dock */}
      <CartSummaryDock onViewCart={() => setShowCartDrawer(true)} />

      {/* Cart Review Drawer / Modal */}
      <CartDrawer
        open={showCartDrawer}
        onClose={() => setShowCartDrawer(false)}
        cartOrigin={`/menu-items?section=${sectionId}`}
      />
    </div>
  );
}

export default MenuItems;
