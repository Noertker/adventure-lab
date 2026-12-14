import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "./",
  plugins: [react()],
  resolve: {
    extensions: [
      ".web.tsx",
      ".web.ts",
      ".web.js",
      ".tsx",
      ".ts",
      ".mjs",
      ".js",
      ".jsx",
      ".json",
    ],
    alias: {
      "react-native": "react-native-web",
    },
  },
  optimizeDeps: {
    exclude: ["@threegpu/fiber"],
    include: ["base64-js", "fast-text-encoding", "react-native-web", "its-fine"],
    esbuildOptions: {
      target: "esnext",
    },
  },
  build: {
    target: "esnext",
  },
});
