import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The API runs separately (`weightforge serve`, or both together via `weightforge dev`).
const API_TARGET = process.env.WEIGHTFORGE_API_URL ?? "http://127.0.0.1:8000";
// Deliberately not Vite's default 5173, which other local projects commonly occupy.
const UI_PORT = Number(process.env.WEIGHTFORGE_UI_PORT ?? 5280);

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    port: UI_PORT,
    // Fail loudly instead of silently moving to another port (the proxy and CORS expect this one).
    strictPort: true,
    proxy: {
      "/api": { target: API_TARGET, changeOrigin: false },
      "/health": { target: API_TARGET, changeOrigin: false },
    },
  },
});
