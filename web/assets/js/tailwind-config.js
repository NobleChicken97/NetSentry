/* Global Tailwind tokens for the static NetSentry console. */
window.tailwind = window.tailwind || {};
window.tailwind.config = {
  theme: {
    extend: {
      colors: {
        primary: "#10261f",
        "on-primary": "#f7f5ed",
        background: "#f7f5ed",
        surface: "#ffffff",
        "surface-bright": "#ffffff",
        "surface-variant": "#e8e5d9",
        "surface-container": "#ece9df",
        "surface-container-low": "#f2f0e8",
        "surface-container-lowest": "#ffffff",
        "surface-container-high": "#dfddd2",
        "surface-container-highest": "#d3d0c4",
        "on-surface": "#10261f",
        "on-surface-variant": "#58645d",
        "primary-fixed-variant": "#315043",
        secondary: "#d9893b",
        "secondary-container": "#d9893b",
        "on-secondary-container": "#10261f",
        "bg-sage": "#b9c9aa",
        "bg-stone": "#e4dfd1",
        error: "#b63c32",
        "on-error": "#ffffff",
        outline: "#737d76",
        "outline-variant": "#9da59f"
      },
      fontFamily: {
        "nav-link": ["Oswald", "sans-serif"],
        "headline-lg": ["Oswald", "sans-serif"],
        "headline-lg-mobile": ["Oswald", "sans-serif"],
        "display-xl": ["Oswald", "sans-serif"],
        "display-xl-mobile": ["Oswald", "sans-serif"],
        "label-mono": ["Space Mono", "monospace"],
        "body-md": ["Inter", "sans-serif"],
        "stat-number": ["Oswald", "sans-serif"]
      },
      fontSize: {
        "nav-link": ["0.82rem", { letterSpacing: "0.06em", lineHeight: "1" }],
        "label-mono": ["0.68rem", { letterSpacing: "0.04em", lineHeight: "1.3" }],
        "body-md": ["0.95rem", { lineHeight: "1.6" }],
        "stat-number": ["3.75rem", { letterSpacing: "-0.05em", lineHeight: "0.9" }],
        "headline-lg": ["5.5rem", { letterSpacing: "-0.06em", lineHeight: "0.8" }],
        "headline-lg-mobile": ["3.1rem", { letterSpacing: "-0.05em", lineHeight: "0.85" }],
        "display-xl": ["7.5rem", { letterSpacing: "-0.07em", lineHeight: "0.78" }],
        "display-xl-mobile": ["4rem", { letterSpacing: "-0.06em", lineHeight: "0.8" }]
      },
      spacing: {
        "padding-section": "clamp(1.25rem, 4vw, 4.5rem)",
        "margin-page": "clamp(1rem, 5vw, 8rem)"
      }
    }
  }
};
