import { useTheme, type ThemePreference } from "../theme/ThemeContext";
import { IconMonitor, IconMoon, IconSun } from "./Icons";

const OPTIONS: { id: ThemePreference; label: string; description: string }[] = [
  { id: "dark", label: "Dark", description: "Midnight Operations graphite palette" },
  { id: "light", label: "Light", description: "Arctic Workspace calm off-white palette" },
  { id: "system", label: "System", description: "Match operating system appearance" },
];

export function ThemeSwitcher({ variant = "compact" }: { variant?: "compact" | "cards" }) {
  const { preference, resolved, setPreference } = useTheme();

  if (variant === "cards") {
    return (
      <div className="theme-card-grid" role="radiogroup" aria-label="Application theme">
        {OPTIONS.map((option) => {
          const active = preference === option.id;
          return (
            <button
              key={option.id}
              type="button"
              role="radio"
              aria-checked={active}
              className={`theme-option-card ${active ? "active" : ""}`}
              onClick={() => setPreference(option.id)}
            >
              <div className={`theme-preview theme-preview-${option.id}`}>
                <span className="tp-rail" />
                <span className="tp-body">
                  <span className="tp-bar" />
                  <span className="tp-line" />
                  <span className="tp-line short" />
                </span>
              </div>
              <div className="theme-option-meta">
                <div className="theme-option-title">
                  {option.id === "dark" && <IconMoon size={14} />}
                  {option.id === "light" && <IconSun size={14} />}
                  {option.id === "system" && <IconMonitor size={14} />}
                  <strong>{option.label}</strong>
                  {option.id === "system" && active && (
                    <span className="theme-resolved-tag">({resolved})</span>
                  )}
                </div>
                <p>{option.description}</p>
              </div>
            </button>
          );
        })}
      </div>
    );
  }

  return (
    <div className="theme-segmented" role="group" aria-label="Theme mode">
      {OPTIONS.map((option) => {
        const active = preference === option.id;
        return (
          <button
            key={option.id}
            type="button"
            className={`theme-seg-btn ${active ? "active" : ""}`}
            aria-pressed={active}
            title={
              option.id === "system"
                ? `System theme (currently ${resolved})`
                : `${option.label} theme`
            }
            onClick={() => setPreference(option.id)}
          >
            {option.id === "dark" && <IconMoon size={13} />}
            {option.id === "light" && <IconSun size={13} />}
            {option.id === "system" && <IconMonitor size={13} />}
            <span className="theme-seg-label">{option.label}</span>
          </button>
        );
      })}
    </div>
  );
}
