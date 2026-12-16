/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        persian: ['"Vazirmatn"', '"Tahoma"', '"Segoe UI"', "sans-serif"],
        serif: ['"Literata"', '"Georgia"', '"Cambria"', '"Times New Roman"', "serif"],
        mono: ['"Cascadia Code"', '"JetBrains Mono"', '"Consolas"', "monospace"],
      },
    },
  },
  plugins: [],
};
