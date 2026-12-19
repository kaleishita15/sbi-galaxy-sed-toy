# Static results site

Astro static site for the toy-model study. No backend and no runtime network requests for assets.

```bash
cd site
npm ci
npm test          # Vitest: TypeScript exact posterior vs Python library vectors (1e-9)
npm run build     # regenerates data from results/*.json + library, then builds dist/
```

`npm run build` first runs `scripts/prepare_data.py` and `scripts/export_library.py`. The former reads every displayed number from `results/*.json` and fails if an expected key or figure is missing; the latter exports model constants and test vectors from `posteriorcheck` so nothing is retyped in TypeScript.

The site is deployed by `.github/workflows/deploy-site.yml` to GitHub Pages.
