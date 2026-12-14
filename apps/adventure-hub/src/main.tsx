import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles.css";

// Intentionally omit <StrictMode> so @threegpu/fiber's async WebGPURenderer initializes cleanly on mount.
createRoot(document.getElementById("root")!).render(<App />);
