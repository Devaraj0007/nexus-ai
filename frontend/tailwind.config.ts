import type { Config } from "tailwindcss";

/**
 * "Cortex Void" — deep dark ground, cool glass panels, one restrained accent.
 * The palette is intentionally narrow: a real operating environment should
 * read as calm, not as a gaming skin.
 */
const config: Config = {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./hooks/**/*.{ts,tsx}",
    "./stores/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        void: {
          950: "#05070d",
          900: "#0a0e18",
          850: "#0f1421",
          800: "#141a2b",
          750: "#1a2236",
          700: "#232c43",
          600: "#334059",
        },
        cortex: {
          DEFAULT: "#4da6ff",
          dim: "#2c7fd6",
          glow: "#7cc4ff",
        },
        signal: {
          ok: "#3ddc97",
          warn: "#f5a524",
          risk: "#ff6b6b",
          idle: "#5b6784",
        },
      },
      fontFamily: {
        sans: ["ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"],
        mono: ["ui-monospace", "Cascadia Code", "Consolas", "monospace"],
      },
      boxShadow: {
        glass: "inset 0 1px 0 0 rgba(255,255,255,0.05), 0 8px 32px rgba(0,0,0,0.4)",
        glow: "0 0 24px -6px rgba(77,166,255,0.5)",
      },
      backgroundImage: {
        "void-grid":
          "linear-gradient(rgba(77,166,255,0.045) 1px, transparent 1px), linear-gradient(90deg, rgba(77,166,255,0.045) 1px, transparent 1px)",
      },
      backgroundSize: {
        grid: "44px 44px",
      },
      keyframes: {
        pulseRing: {
          "0%": { transform: "scale(0.95)", opacity: "0.7" },
          "70%": { transform: "scale(1.5)", opacity: "0" },
          "100%": { transform: "scale(1.5)", opacity: "0" },
        },
        shimmer: {
          "0%": { backgroundPosition: "-200% 0" },
          "100%": { backgroundPosition: "200% 0" },
        },
      },
      animation: {
        "pulse-ring": "pulseRing 2s cubic-bezier(0.4,0,0.6,1) infinite",
        shimmer: "shimmer 2.5s linear infinite",
      },
    },
  },
  plugins: [],
};

export default config;
