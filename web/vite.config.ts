import solid from "@solidjs/vite-plugin";
import tailwindcss from "@tailwindcss/vite";
import solidV2 from "eslint-plugin-solid/configs/v2";
import { defineConfig } from "vite-plus";

// The daemon serves the build, and the Python package holds the build.
const OUTPUT = "../src/voice_agent/webpage";

export default defineConfig({
  plugins: [solid(), tailwindcss()],
  build: {
    outDir: OUTPUT,
    emptyOutDir: true,
    // The content security policy of the daemon refuses a script in a `data:`
    // address, which the build makes of a small file.
    assetsInlineLimit: 0,
  },
  test: { environment: "node" },
  lint: {
    options: { typeAware: false, typeCheck: false },
    plugins: ["eslint", "typescript", "unicorn", "oxc", "jsx-a11y"],
    jsPlugins: ["eslint-plugin-solid"],
    settings: solidV2.settings,
    categories: { correctness: "error" },
    rules: {
      eqeqeq: ["error", "always", { null: "ignore" }],
      "no-var": "error",
      "prefer-const": "error",
      "typescript/no-explicit-any": "error",
      // Solid names the attribute `for`, which the rule does not know.
      "jsx-a11y/label-has-associated-control": "off",
      ...solidV2.rules,
    },
  },
  fmt: {
    ignorePatterns: ["pnpm-lock.yaml"],
    printWidth: 80,
    sortPackageJson: false,
  },
});
