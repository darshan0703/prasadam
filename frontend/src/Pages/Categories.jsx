import { useState, useEffect } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import CompactHeader from "../components/CompactHeader";
import GroupedCategoryGrid from "../components/GroupedCategoryGrid";
import OriginalSectionsView from "../components/OriginalSectionsView";
import SectionItemsView from "../components/SectionItemsView";
import CartSummaryDock from "../components/CartSummaryDock";
import CartDrawer from "../components/CartDrawer";
import {
  findGroupById,
  findSectionById,
} from "../data/prasadamMenuStructure";
import { useUIActionListener } from "../hooks/useUIActionListener";
import { clearProductReturnMarker } from "../hooks/useMenuDiscoveryScroll";
import { useVoiceConversation } from "../context/VoiceConversationProvider";
import { syncScreen } from "../services/screenService";
import { getStoredSessionId } from "../services/sessionStorage";
import "./Categories.css";

export function Categories() {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const { startVoiceConversation, voiceActive } = useVoiceConversation();

  const activeGroupId = searchParams.get("group") || null;
  const activeSectionId = searchParams.get("section") || null;

  const [showCartDrawer, setShowCartDrawer] = useState(false);

  // Automatically start voice session & initial greeting when entering menu if not already active and valid session exists
  useEffect(() => {
    if (!voiceActive) {
      if (getStoredSessionId("")) {
        startVoiceConversation();
      }
    }
  }, [voiceActive, startVoiceConversation]);

  // Close drawer when URL navigation changes
  useEffect(() => {
    setShowCartDrawer(false);
  }, [activeGroupId, activeSectionId]);

  // Resolve active objects from canonical data structure
  const activeGroup = activeGroupId ? findGroupById(activeGroupId) : null;
  const activeSection = activeSectionId ? findSectionById(activeSectionId) : null;
  const singleChildSection =
    !activeSection && activeGroup?.sections?.length === 1
      ? activeGroup.sections[0]
      : null;

  // Collapse single-section macro-groups directly to their item-list page
  useEffect(() => {
    if (singleChildSection?.id) {
      navigate(`/menu-items?section=${encodeURIComponent(singleChildSection.id)}`, {
        replace: true,
      });
    }
  }, [singleChildSection, navigate]);

  // Synchronize active screen with backend conversational engine
  useEffect(() => {
    if (singleChildSection) {
      return;
    }
    if (activeSectionId) {
      syncScreen("menu_items", { section_id: activeSectionId });
    } else if (activeGroupId) {
      syncScreen("subcategories", { category_id: activeGroupId });
    } else {
      syncScreen("categories");
    }
  }, [activeGroupId, activeSectionId, singleChildSection]);

  // Level determination: 1 = Groups Grid, 2 = Original Sections, 3 = Section Items
  const currentLevel = activeSection ? 3 : activeGroup ? 2 : 1;

  useEffect(() => {
    if (currentLevel === 1) {
      clearProductReturnMarker();
    }
  }, [currentLevel]);

  // Handlers for forward touch navigation
  const handleSelectGroup = (group) => {
    if (Array.isArray(group?.sections) && group.sections.length === 1) {
      navigate(`/menu-items?section=${encodeURIComponent(group.sections[0].id)}`);
      return;
    }
    setSearchParams({ group: group.id });
  };

  const handleSelectSection = (section) => {
    const targetGroupId = activeGroupId || section.group?.id;
    setSearchParams(
      targetGroupId
        ? { group: targetGroupId, section: section.id }
        : { section: section.id }
    );
  };

  // Handler for hierarchical back navigation without resetting session or cart
  const handleBackNavigation = () => {
    if (currentLevel === 3) {
      // Step back from Section Items to Original Sections
      if (activeGroupId) {
        setSearchParams({ group: activeGroupId });
      } else {
        setSearchParams({});
      }
    } else if (currentLevel === 2) {
      // Step back from Original Sections to Grouped Categories
      setSearchParams({});
    } else {
      // Step back to Welcome Screen (preserve session and cart in storage)
      navigate("/");
    }
  };

  // Listen for global voice UI actions
  useUIActionListener((event) => {
    const { action } = event.detail || {};
    if (action === "go_back") {
      handleBackNavigation();
    }
  });

  const getBackLabel = () => {
    if (currentLevel === 3) {
      return activeGroup ? `Back to ${activeGroup.titleEnglish}` : "Back to Sections";
    }
    if (currentLevel === 2) {
      return "Back to Categories";
    }
    return "Home / Welcome";
  };

  const getSubtitle = () => {
    if (currentLevel === 3) {
      return activeSection?.canonicalName || "SECTION ITEMS";
    }
    if (currentLevel === 2) {
      return activeGroup?.titleEnglish || "ORIGINAL SECTIONS";
    }
    return "GROUPED CATEGORIES";
  };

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
        backLabel={getBackLabel()}
        subtitle={getSubtitle()}
        onOpenCart={() => setShowCartDrawer(true)}
      />

      {/* Main Browsing Stage */}
      <main className="categories-stage-area">
        {currentLevel === 1 && (
          <GroupedCategoryGrid onSelectGroup={handleSelectGroup} />
        )}

        {currentLevel === 2 && activeGroup && (
          <OriginalSectionsView
            group={activeGroup}
            onSelectSection={handleSelectSection}
          />
        )}

        {currentLevel === 3 && activeSection && (
          <SectionItemsView section={activeSection} />
        )}
      </main>

      {/* Persistent Bottom Cart Dock */}
      <CartSummaryDock
        onViewCart={() => setShowCartDrawer(true)}
      />

      {/* Cart Review Drawer / Modal */}
      <CartDrawer
        open={showCartDrawer}
        onClose={() => setShowCartDrawer(false)}
        cartOrigin={
          activeSectionId
            ? `/Categories?group=${activeGroupId}&section=${activeSectionId}`
            : activeGroupId
              ? `/Categories?group=${activeGroupId}`
              : "/Categories"
        }
      />
    </div>
  );
}

export default Categories;
