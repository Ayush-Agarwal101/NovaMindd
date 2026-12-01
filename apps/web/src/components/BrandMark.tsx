export function BrandMark({ compact = false }: { compact?: boolean }) {
  return (
    <span className="brand-lockup">
      <span className="brand-emblem" aria-hidden="true">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
          <path
            d="M12 2.2 20.5 7v10L12 21.8 3.5 17V7L12 2.2Z"
            stroke="currentColor"
            strokeWidth="1.6"
            opacity="0.4"
          />
          <path
            d="M7.8 8.2h8.4l-8.4 7.6h8.4"
            stroke="currentColor"
            strokeWidth="2.1"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="16.2" cy="8.2" r="1.4" fill="currentColor" />
          <circle cx="7.8" cy="15.8" r="1.4" fill="currentColor" />
        </svg>
      </span>
      {!compact && (
        <span className="brand-text">
          <span className="brand-wordmark">
            Sovereign<span>AI</span>
          </span>
          <span className="brand-tagline">AI WORKSPACE</span>
        </span>
      )}
    </span>
  );
}
