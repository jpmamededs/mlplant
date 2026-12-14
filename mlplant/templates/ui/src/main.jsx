import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

// Sprout design system: fonts, Radix Colors scales, tokens, base styles, components.
import "@fontsource-variable/bricolage-grotesque";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "@fontsource-variable/instrument-sans";
import "@radix-ui/colors/sage.css";
import "@radix-ui/colors/sage-alpha.css";
import "@radix-ui/colors/sage-dark.css";
import "@radix-ui/colors/sage-dark-alpha.css";
import "@radix-ui/colors/jade.css";
import "@radix-ui/colors/jade-alpha.css";
import "@radix-ui/colors/jade-dark.css";
import "@radix-ui/colors/jade-dark-alpha.css";
import "@radix-ui/colors/red.css";
import "@radix-ui/colors/red-alpha.css";
import "@radix-ui/colors/red-dark.css";
import "@radix-ui/colors/red-dark-alpha.css";
import "@radix-ui/colors/amber.css";
import "@radix-ui/colors/amber-dark.css";
import "./styles/tokens.css";
import "./styles/base.css";
import "./ds/ds.css";
import "./app/app.css";

import App from "./app/App.jsx";

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
