# Static results site

Astro static site for the toy-model study. No backend and no runtime network requests for assets.

```bash
cd site
npm ci
npm test          # Vitest: TypeScript exact posterior vs Python library vectors (1e-9)
npm run build     # regenerates data from results/*.json + library, then builds dist/
```

`npm run build` first runs `scripts/prepare_data.py` and `scripts/export_library.py`. The former reads every displayed number from `results/*.json` and fails if an expected key or figure is missing; the latter exports model constants and test vectors from `posteriorcheck` so nothing is retyped in TypeScript.

`prepare_data.py` also generates the data behind `/install/`, `/quickstart/`, `/api/`, `/cite/` and `/references/` from `CITATION.cff`, `posteriorcheck/README.md`, `posteriorcheck/pyproject.toml`, `_version.py` and the library source (parsed with `ast`; no torch/sbi/sklearn imports). `/writeup/` is generated only when `site/content/writeup.md` exists. `npm test` checks that every page uses the shared Layout, that the cited DOI, package version and quickstart blocks still match their source files, and that `/references/` lists the six entries and the sbi reloaded DOI from `CITATION.cff`.

The site is deployed by `.github/workflows/deploy-site.yml` to GitHub Pages.
