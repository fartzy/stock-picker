import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// kept in sync with python/stock_picker/api/main.py's DEFAULT_HOST/DEFAULT_PORT
const API_PROXY_TARGET = process.env.STOCK_PICKER_API_PROXY ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: Number(process.env.STOCK_PICKER_UI_PORT ?? 5173),
    strictPort: true,
    proxy: {
      "/api": API_PROXY_TARGET,
    },
  },
});
