/** @type {import('tailwindcss').Config} */
export default {
  content: [
    './index.html',
    './src/**/*.{ts,tsx}',
  ],
  theme: {
    extend: {
      colors: {
        medical: {
          50: '#f1f8ff',
          100: '#e0f0ff',
          200: '#bfe0ff',
          300: '#99cdff',
          400: '#6bb1f6',
          500: '#4a94de',
          600: '#3776b4',
          700: '#2e618f',
          800: '#294f72',
          900: '#223f5a',
        },
      },
      borderRadius: {
        xl: '1rem',
      },
    },
  },
  plugins: [],
}


