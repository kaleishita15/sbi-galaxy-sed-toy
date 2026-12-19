import { defineConfig } from "astro/config";

export default defineConfig({
  output: "static",
  base: "/sbi-galaxy-sed-toy",
  site: "https://kaleishita15.github.io",
  build: { inlineStylesheets: "auto" },
});
