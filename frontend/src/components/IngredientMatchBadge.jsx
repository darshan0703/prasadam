import React from "react";
import { Check, Info, ShieldCheck, HelpCircle } from "lucide-react";
import "./IngredientMatchBadge.css";

function formatIngredientNames(list) {
  if (!Array.isArray(list) || list.length === 0) return "";
  return list
    .map((id) =>
      String(id || "")
        .replace(/_/g, " ")
        .replace(/\b\w/g, (ch) => ch.toUpperCase())
    )
    .filter(Boolean)
    .join(", ");
}

function resolveBadgeType(match) {
  if (!match || typeof match !== "object") return null;
  if (match.badge_type) return String(match.badge_type);
  if (match.confidence === "definite" || match.status === "core" || match.status === "description_mention") {
    return "contains";
  }
  if (match.confidence === "optional_or_variable" || match.status === "optional_or_variable") {
    return "optional_or_variable";
  }
  if (match.confidence === "explicitly_absent" || match.status === "explicitly_absent") {
    return "explicitly_absent";
  }
  if (match.confidence === "unknown" || match.status === "unknown") {
    return "unknown";
  }
  return null;
}

/**
 * Renders an accessible, backend-driven ingredient match indicator badge.
 * Never infers ingredients from product names, descriptions, or raw strings.
 */
export function IngredientMatchBadge({ match, compact = false, showExplanation = false }) {
  const badgeType = resolveBadgeType(match);
  if (!badgeType) return null;

  const matchedText = formatIngredientNames(match.matched_ingredients);
  const absentText = formatIngredientNames(match.verified_absent_ingredients);

  let IconComp = HelpCircle;
  let primaryLabel = "Not listed / unknown";
  let variantClass = "unknown";

  if (badgeType === "contains") {
    IconComp = Check;
    primaryLabel = matchedText ? `Contains ${matchedText}` : "Contains";
    variantClass = "contains";
  } else if (badgeType === "optional_or_variable") {
    IconComp = Info;
    primaryLabel = matchedText
      ? `Optional / varies (${matchedText})`
      : "Optional / varies";
    variantClass = "optional";
  } else if (badgeType === "explicitly_absent") {
    IconComp = ShieldCheck;
    primaryLabel = absentText
      ? `Explicitly absent: ${absentText}`
      : "Explicitly absent";
    variantClass = "absent";
  } else if (badgeType === "unknown") {
    IconComp = HelpCircle;
    primaryLabel = matchedText
      ? `${matchedText}: Not listed / unknown`
      : "Not listed / unknown";
    variantClass = "unknown";
  }

  const combinedAbsentNote =
    badgeType !== "explicitly_absent" && absentText
      ? ` · Explicitly absent: ${absentText}`
      : "";

  return (
    <div
      className={`ingredient-match-badge-wrap ${compact ? "compact" : ""}`}
      data-ingredient-status={badgeType}
    >
      <span
        className={`ingredient-match-pill ${variantClass}`}
        role="status"
        aria-label={`Ingredient status: ${primaryLabel}${combinedAbsentNote}`}
      >
        <IconComp size={compact ? 14 : 16} className="ingredient-match-icon" aria-hidden="true" />
        <span className="ingredient-match-label">
          {primaryLabel}
          {combinedAbsentNote}
        </span>
      </span>
      {showExplanation && match.explanation && (
        <p className="ingredient-match-explanation">{match.explanation}</p>
      )}
    </div>
  );
}

export default IngredientMatchBadge;
