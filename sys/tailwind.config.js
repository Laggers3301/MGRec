/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{vue,js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        sidebarBg: '#0f172a', /* dark navy */
        primaryBlue: '#0284c7', /* professional blue */
        accentTeal: '#14b8a6',
        cardBackground: '#ffffff',
        subtleBorder: '#e2e8f0'
      }
    },
  },
  plugins: [],
}
