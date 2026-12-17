import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Served from https://<user>.github.io/NeuralPeriod/ on GitHub Pages.
export default defineConfig({
  base: "/NeuralPeriod/",
  plugins: [react(), tailwindcss()],
});
