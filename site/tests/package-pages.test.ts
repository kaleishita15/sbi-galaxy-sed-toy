import { describe, expect, it } from "vitest";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import data from "../src/data/generated/site-data.json";

const siteDir = fileURLToPath(new URL("../", import.meta.url));
const repoDir = resolve(siteDir, "..");
const read = (relative: string) => readFileSync(resolve(siteDir, relative), "utf8");
const readRepo = (relative: string) => readFileSync(resolve(repoDir, relative), "utf8");

const pageNames = [
  "index", "phase1", "phase2", "phase3", "phase4", "audit", "unresolved",
  "widget", "reproduce", "limitations", "install", "quickstart", "api", "cite", "references",
];
if (data.meta.writeup_exists) pageNames.push("writeup");

describe("generated package pages", () => {
  for (const name of pageNames) {
    it(`${name} page exists and uses the shared Layout`, () => {
      expect(existsSync(resolve(siteDir, `src/pages/${name}.astro`))).toBe(true);
      expect(read(`src/pages/${name}.astro`)).toContain("components/Layout.astro");
    });
  }

  it("keeps the toy-model / not-peer-reviewed banner in the shared Layout", () => {
    expect(read("src/components/Layout.astro")).toContain("Not peer reviewed");
  });

  it("adds the writeup route only when the markdown source exists", () => {
    expect(data.meta.writeup_exists).toBe(existsSync(resolve(siteDir, "content/writeup.md")));
    expect(existsSync(resolve(siteDir, "src/pages/writeup.astro"))).toBe(data.meta.writeup_exists);
  });

  it("matches the DOI on /cite/ to CITATION.cff", () => {
    const cff = readRepo("CITATION.cff")
      .split("\n")
      .filter((line) => !line.trim().startsWith("#"))
      .join("\n");
    const doi = cff.match(/^doi:\s*(.+)$/m)?.[1]?.trim() ?? null;
    expect(data.citation.doi).toBe(doi);
    const page = read("src/pages/cite.astro");
    expect(page).toContain("c.doi");
    expect(page).toContain("c.bibtex");
    if (!doi) expect(page).not.toContain("10.5281");
  });

  it("lists all eight CITATION.cff references and the sbi reloaded DOI on /references/", () => {
    const refs = data.citation.references;
    const source = readRepo("CITATION.cff");
    const page = read("src/pages/references.astro");
    expect(refs).toHaveLength(8);
    expect(page).toContain("data.citation.references");
    expect(page).toContain("ref.doi");
    expect(source).toContain("10.21105/joss.07754");
    for (const ref of refs) {
      expect(ref.title).toBeTruthy();
      expect(source).toContain(ref.title);
    }
    const built = resolve(siteDir, "dist/references/index.html");
    if (existsSync(built)) {
      const html = readFileSync(built, "utf8");
      for (const ref of refs) expect(html).toContain(ref.title);
      expect(html).toContain("10.21105/joss.07754");
    }
  });

  it("matches the version on /install/ to _version.py", () => {
    const version = readRepo("posteriorcheck/src/posteriorcheck/_version.py")
      .match(/__version__\s*=\s*["']([^"']+)["']/)?.[1];
    expect(version).toBeTruthy();
    expect(data.package.version).toBe(version);
    expect(read("src/pages/install.astro")).toContain("pkg.version");
    expect(read("src/pages/index.astro")).toContain("pkg.version");
  });

  it("matches the quickstart blocks to the package README", () => {
    const readme = readRepo("posteriorcheck/README.md");
    const strip = (text: string | undefined) => text?.replace(/^\n+|\n+$/g, "");
    const core = strip(readme.match(/## Quickstart[^\n]*\n[\s\S]*?```python\n([\s\S]*?)```/)?.[1]);
    const npe = strip(readme.match(/## NPE example[^\n]*\n[\s\S]*?```python\n([\s\S]*?)```/)?.[1]);
    expect(core).toBeTruthy();
    expect(npe).toBeTruthy();
    expect(data.quickstart.core).toBe(core);
    expect(data.quickstart.npe).toBe(npe);
    const page = read("src/pages/quickstart.astro");
    expect(page).toContain("data.quickstart.core");
    expect(page).toContain("data.quickstart.npe");
  });

  it("generates the API reference from source without heavy imports", () => {
    expect(data.api.modules.length).toBeGreaterThan(0);
    const prepare = read("scripts/prepare_data.py");
    expect(prepare).not.toMatch(/^\s*(?:import|from)\s+(?:torch|sbi|sklearn)\b/m);
    for (const mod of data.api.modules) {
      expect(Array.isArray(mod.functions)).toBe(true);
      expect(Array.isArray(mod.classes)).toBe(true);
      expect(mod.file.startsWith("posteriorcheck/src/")).toBe(true);
    }
    expect(data.api.modules.find((m) => m.module === "posteriorcheck.inference")?.needs_npe).toBe(true);
    expect(data.api.modules.find((m) => m.file.endsWith("diagnostics/c2st.py"))?.needs_npe).toBe(true);
  });

  it("never references the excluded phase4 noise-degradation figure", () => {
    for (const file of readdirSync(resolve(siteDir, "src/pages")).filter((f) => f.endsWith(".astro"))) {
      expect(read(`src/pages/${file}`)).not.toContain("phase4_noise_degradation.png");
    }
    expect(JSON.stringify(data)).not.toContain("phase4_noise_degradation.png");
  });

  it("has every built page in dist when a build output is present", () => {
    if (!existsSync(resolve(siteDir, "dist"))) return;
    for (const name of pageNames) {
      const output = name === "index" ? "dist/index.html" : `dist/${name}/index.html`;
      expect(existsSync(resolve(siteDir, output))).toBe(true);
    }
  });
});
