import { findGroupById, findSectionById } from "../data/prasadamMenuStructure";

/**
 * Navigation mappings for Prasadam Kiosk
 * Maps canonical backend screen names and section identifiers to React Router URLs.
 */

export const screenRoutes = {
  home: "/",
  welcome: "/",
  categories: "/Categories",
  category_selection: "/Categories",
  subcategories: "/Categories",
  menu_items: "/menu-items",
  product: "/product",
  product_details: "/product",
  clarification: "/clarification",
  cart: "/cart",
  checkout: "/cart",
  payment: "/cart",
  order_complete: "/order-complete",
};

/**
 * Resolves a backend screen name and optional payload into a concrete route string.
 */
export function getRoute(screen, payload = {}) {
  if (!screen) return null;

  if (screen === "previous") {
    return -1;
  }

  if (screen === "subcategories" && payload.category_id) {
    return `/Categories?group=${encodeURIComponent(payload.category_id)}`;
  }

  if (screen === "menu_items") {
    return payload.section_id
      ? `/menu-items?section=${encodeURIComponent(payload.section_id)}`
      : null;
  }

  return screenRoutes[screen] || null;
}

/**
 * Validates that a navigation screen + payload resolves to an authoritative route
 * and, where applicable, an existing MENU_GROUPS category or leaf section ID.
 */
export function validateNavigationTarget(screen, payload = {}) {
  if (!screen) {
    return { valid: false, reason: "missing_screen", destination: null };
  }
  if (screen === "previous") {
    return { valid: true, reason: null, destination: -1 };
  }
  if (screen === "subcategories") {
    const categoryId = payload?.category_id;
    if (!categoryId) {
      return { valid: false, reason: "missing_category_id", destination: null };
    }
    if (!findGroupById(categoryId)) {
      return { valid: false, reason: `unknown_category_id:${categoryId}`, destination: null };
    }
  }
  if (screen === "menu_items") {
    const sectionId = payload?.section_id;
    if (!sectionId) {
      return { valid: false, reason: "missing_section_id", destination: null };
    }
    if (!findSectionById(sectionId)) {
      return { valid: false, reason: `unknown_section_id:${sectionId}`, destination: null };
    }
  }
  if (screen === "product" || screen === "product_details") {
    if (!payload?.item && !payload?.item_id) {
      return { valid: false, reason: "missing_product_item", destination: null };
    }
  }
  const dest = getRoute(screen, payload);
  if (!dest) {
    return { valid: false, reason: `unresolved_route:${screen}`, destination: null };
  }
  return { valid: true, reason: null, destination: dest };
}
