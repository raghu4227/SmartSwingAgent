/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        surface: "#0f1117",
        panel:   "#1a1d27",
        border:  "#2a2d3e",
        accent:  "#6366f1",
        bull:    "#22c55e",
        bear:    "#ef4444",
        warn:    "#f59e0b",
      },
    },
  },
  plugins: [],
};
