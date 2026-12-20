"""Strict build step: read repo JSON/README/figures and emit site data.

Fails loudly if any expected key, file, or figure is missing. Every number in
the emitted site data originates in results/*.json (or is computed from them).
Run from the repo root: python3 site/scripts/prepare_data.py
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import struct
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
OUT = SITE / "src" / "data" / "generated"
PUBLIC = SITE / "public"
PKG_README = ROOT / "posteriorcheck" / "README.md"
PYPROJECT = ROOT / "posteriorcheck" / "pyproject.toml"
VERSION_FILE = ROOT / "posteriorcheck" / "src" / "posteriorcheck" / "_version.py"
CITATION = ROOT / "CITATION.cff"
PKG_SRC = ROOT / "posteriorcheck" / "src" / "posteriorcheck"
PAGES = SITE / "src" / "pages"
WRITEUP_SOURCE = SITE / "content" / "writeup.md"
WRITEUP_PAGE = PAGES / "writeup.astro"
WRITEUP_MARKER = "<!-- generated from site/content/writeup.md -->\n"
HEAVY_MODULES = {"torch", "sbi", "sklearn"}


def req(obj, key, path=""):
    if not isinstance(obj, dict) or key not in obj:
        raise KeyError(f"missing required key: {path}{key}")
    return obj[key]


def load(name):
    path = RESULTS / name
    if not path.exists():
        raise FileNotFoundError(f"missing results file: {path}")
    return json.loads(path.read_text())


def png_size(path):
    with path.open("rb") as f:
        head = f.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"not a valid PNG: {path}")
    return struct.unpack(">II", head[16:24])


def git_config_text():
    """Read git config from a normal checkout or a linked worktree."""
    dotgit = ROOT / ".git"
    if dotgit.is_dir():
        return (dotgit / "config").read_text()
    marker = dotgit.read_text().strip()
    prefix = "gitdir: "
    if not marker.startswith(prefix):
        raise ValueError(f"unrecognised .git marker: {marker}")
    gitdir = Path(marker[len(prefix):])
    if not gitdir.is_absolute():
        gitdir = (ROOT / gitdir).resolve()
    common_file = gitdir / "commondir"
    if common_file.exists():
        common = Path(common_file.read_text().strip())
        if not common.is_absolute():
            common = (gitdir / common).resolve()
        return (common / "config").read_text()
    return (gitdir / "config").read_text()


def read_readme():
    text = (ROOT / "README.md").read_text()
    question = next(
        line.strip() for line in text.splitlines() if line.startswith("How close is")
    )
    banner = next(
        line.strip()
        for line in text.splitlines()
        if line.startswith("This is an exploratory toy-model study")
    ).split(".", 1)[0].removeprefix("This is ").strip()
    causes_sentence = text.split("Possible causes include ", 1)[1].split(". A long ", 1)[0]
    causes = [c.strip().rstrip(".").removeprefix("and ") for c in causes_sentence.split(", ")]
    next_check = "A long " + text.split("Possible causes include ", 1)[1].split(". A long ", 1)[1].split("\n## ", 1)[0].strip().rstrip(".")
    repro = text.split("## Reproduce", 1)[1].split("```bash", 1)[1].split("```", 1)[0].strip().splitlines()
    limitations = [
        line[2:].strip()
        for line in text.split("## Limitations", 1)[1].split("## Reproduce", 1)[0].splitlines()
        if line.startswith("- ")
    ]
    cfg = git_config_text()
    origin_block = cfg.split('[remote "origin"]', 1)[1].split("[", 1)[0]
    repo_url = re.search(r"url\s*=\s*(\S+)", origin_block).group(1)
    return question, banner, causes, next_check, repro, limitations, repo_url


def parse_citation():
    """Parse the small CITATION.cff subset we use, with stdlib only.

    Commented-out keys (e.g. a placeholder DOI) are ignored, so an absent DOI
    really is absent rather than a literal '10.5281/zenodo.TBD'.
    """
    lines = CITATION.read_text().splitlines()
    top: dict[str, str] = {}
    authors: list[dict[str, str]] = []
    keywords: list[str] = []
    abstract: list[str] = []
    section = None
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 0:
            section = None
            if ":" not in stripped:
                continue
            key, _, value = stripped.partition(":")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            top[key] = value
            if key == "authors":
                section = "authors"
            elif key == "keywords":
                section = "keywords"
            elif key == "abstract" and value in {">-", ">", "|-", "|"}:
                section = "abstract"
            continue
        if section == "authors":
            item = stripped[2:].strip() if stripped.startswith("- ") else stripped
            if ":" not in item:
                continue
            key, _, value = item.partition(":")
            pair = {key.strip(): value.strip().strip('"').strip("'")}
            if stripped.startswith("- ") or not authors:
                authors.append(pair)
            else:
                authors[-1].update(pair)
        elif section == "keywords" and stripped.startswith("- "):
            keywords.append(stripped[2:].strip().strip('"').strip("'"))
        elif section == "abstract":
            abstract.append(stripped)

    def required(key):
        if not top.get(key):
            raise KeyError(f"CITATION.cff: missing {key}")
        return top[key]

    doi = top.get("doi")
    if not doi or doi.lower() in {"tbd", "none", "null"}:
        doi = None
    names = []
    for author in authors:
        name = f"{author.get('given-names', '')} {author.get('family-names', '')}".strip()
        if name:
            names.append(name)
    if not names:
        raise KeyError("CITATION.cff: no authors")
    title = required("title")
    version = required("version")
    url = top.get("url")
    date = top.get("date-released")
    year = date[:4] if date else ""
    text = f"{', '.join(names)} ({year}). {title} (Version {version})."
    if url:
        text += f" {url}"
    if doi:
        text += f" https://doi.org/{doi}"
    bib = [
        "@software{posteriorcheck,",
        f"  title = {{{title}}},",
        f"  author = {{{' and '.join(names)}}},",
        f"  version = {{{version}}},",
    ]
    if url:
        bib.append(f"  url = {{{url}}},")
    if doi:
        bib.append(f"  doi = {{{doi}}},")
    if date:
        bib.append(f"  date = {{{date}}},")
    if top.get("license"):
        bib.append(f"  license = {{{top['license']}}},")
    bib.append("}")
    return {
        "message": required("message"),
        "title": title,
        "type": top.get("type", "software"),
        "authors": names,
        "version": version,
        "date_released": date,
        "doi": doi,
        "url": url,
        "repository_code": top.get("repository-code"),
        "license": top.get("license"),
        "abstract": " ".join(abstract).strip() or None,
        "keywords": keywords,
        "text": text,
        "bibtex": "\n".join(bib),
        "source": "CITATION.cff",
    }


def _cff_scalar(value):
    """Strip the simple quotes used in our CITATION.cff subset."""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def parse_citation_references():
    """Parse the CFF 1.2.0 `references:` list with stdlib only.

    Only the small, explicit subset written in CITATION.cff is supported;
    nothing is fetched and no reference metadata is retyped in the site.
    """
    lines = CITATION.read_text().splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "references:")
    except StopIteration as exc:
        raise KeyError("CITATION.cff: missing references") from exc

    numeric = {"year", "volume", "issue", "number"}
    refs: list[dict] = []
    current: dict | None = None
    author: dict | None = None
    for raw in lines[start + 1:]:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()
        if indent == 0:
            break
        if indent == 2 and stripped.startswith("- "):
            current = {
                "type": None,
                "authors": [],
                "title": None,
                "journal": None,
                "year": None,
                "volume": None,
                "issue": None,
                "number": None,
                "doi": None,
                "url": None,
                "notes": None,
            }
            refs.append(current)
            author = None
            item = stripped[2:]
            if ":" in item:
                key, _, value = item.partition(":")
                current[key.strip()] = _cff_scalar(value) or None
            continue
        if current is None:
            continue
        if indent == 4 and ":" in stripped:
            author = None
            key, _, value = stripped.partition(":")
            key = key.strip()
            value = _cff_scalar(value)
            if key == "authors":
                if value:
                    raise ValueError("CITATION.cff: authors must be a list")
                continue
            if key in numeric and value.isdigit():
                current[key] = int(value)
            elif value:
                current[key] = value
            continue
        if indent == 6 and stripped.startswith("- "):
            author = {}
            current["authors"].append(author)
            item = stripped[2:]
            if ":" in item:
                key, _, value = item.partition(":")
                author[key.strip()] = _cff_scalar(value)
            continue
        if indent >= 8 and author is not None and ":" in stripped:
            key, _, value = stripped.partition(":")
            author[key.strip()] = _cff_scalar(value)

    if len(refs) != 6:
        raise ValueError(f"CITATION.cff: expected 6 references, found {len(refs)}")
    for ref in refs:
        if not ref.get("type") or not ref.get("title") or not ref["authors"]:
            raise ValueError("CITATION.cff: incomplete reference entry")
        names = []
        for item in ref["authors"]:
            given = item.get("given-names", "")
            family = item.get("family-names", "")
            names.append(f"{given} {family}".strip() or item.get("name", ""))
        if not all(names):
            raise ValueError("CITATION.cff: reference author without a name")
        ref["authors"] = names
    return refs


def read_package_version():
    tree = ast.parse(VERSION_FILE.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    raise KeyError("_version.py: __version__ not found")


def read_pyproject_meta():
    with PYPROJECT.open("rb") as handle:
        project = tomllib.load(handle).get("project", {})
    name = project.get("name")
    requires = project.get("requires-python")
    if not name or not requires:
        raise KeyError("posteriorcheck/pyproject.toml: missing name or requires-python")
    return {
        "name": name,
        "version": read_package_version(),
        "python_requires": requires,
        "python_classifiers": [
            c for c in project.get("classifiers", [])
            if c.startswith("Programming Language :: Python ::")
        ],
        "core_dependencies": list(project.get("dependencies", [])),
        "extras": {key: list(value) for key, value in project.get("optional-dependencies", {}).items()},
        "pypi_url": f"https://pypi.org/project/{name}/",
        "source": "posteriorcheck/pyproject.toml + _version.py",
    }


def read_quickstart_blocks():
    """Take the two python examples verbatim from the package README."""
    blocks: dict[str, str] = {}
    heading = None
    fence = None
    buffer: list[str] = []
    for line in PKG_README.read_text().splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            continue
        stripped = line.strip()
        if stripped.startswith("```") and fence is None:
            language = stripped[3:].strip()
            if language == "python" and heading and heading.startswith("Quickstart"):
                fence = "core"
            elif language == "python" and heading and heading.startswith("NPE example"):
                fence = "npe"
            else:
                fence = "other"
            buffer = []
            continue
        if fence is not None and stripped == "```":
            if fence in {"core", "npe"}:
                code = "\n".join(buffer).strip("\n")
                if not code:
                    raise ValueError(f"empty {fence} quickstart block in README")
                blocks[fence] = code
            fence = None
            continue
        if fence is not None:
            buffer.append(line)
    for key in ("core", "npe"):
        if key not in blocks:
            raise ValueError(f"missing {key} quickstart block in {PKG_README}")
    return {"core": blocks["core"], "npe": blocks["npe"], "source": "posteriorcheck/README.md"}


def _signature(node):
    args = node.args
    posonly = list(args.posonlyargs)
    normal = list(args.args)
    defaults = list(args.defaults)
    all_pos = posonly + normal
    offset = len(all_pos) - len(defaults)
    parts = []
    for index, arg in enumerate(all_pos):
        part = arg.arg
        if arg.annotation is not None:
            part += ": " + ast.unparse(arg.annotation)
        if index >= offset:
            part += " = " + ast.unparse(defaults[index - offset])
        parts.append(part)
    if posonly:
        parts.insert(len(posonly), "/")
    if args.vararg is not None:
        part = "*" + args.vararg.arg
        if args.vararg.annotation is not None:
            part += ": " + ast.unparse(args.vararg.annotation)
        parts.append(part)
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        part = arg.arg
        if arg.annotation is not None:
            part += ": " + ast.unparse(arg.annotation)
        if default is not None:
            part += " = " + ast.unparse(default)
        parts.append(part)
    if args.kwarg is not None:
        part = "**" + args.kwarg.arg
        if args.kwarg.annotation is not None:
            part += ": " + ast.unparse(args.kwarg.annotation)
        parts.append(part)
    signature = f"{node.name}({', '.join(parts)})"
    if node.returns is not None:
        signature += " -> " + ast.unparse(node.returns)
    return signature


def _needs_npe(node):
    for child in ast.walk(node):
        if isinstance(child, ast.Import):
            if any(alias.name.split(".")[0] in HEAVY_MODULES for alias in child.names):
                return True
        elif isinstance(child, ast.ImportFrom) and child.module:
            if child.module.split(".")[0] in HEAVY_MODULES:
                return True
    return False


def _api_entry(node):
    return {
        "name": node.name,
        "signature": _signature(node),
        "docstring": ast.get_docstring(node) or "",
        "needs_npe": _needs_npe(node),
    }


def build_api_reference():
    """Read public signatures/docstrings from source with ast; never import."""
    modules = []
    packages = ("simulators", "reference", "diagnostics", "inference", "experiments")
    paths = [PKG_SRC / "config.py"]
    for package in packages:
        paths.extend(sorted((PKG_SRC / package).glob("*.py")))
    for path in paths:
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text())
        functions = [
            _api_entry(node)
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not node.name.startswith("_")
        ]
        classes = []
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
                continue
            init = next(
                (
                    child for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and child.name == "__init__"
                ),
                None,
            )
            signature = f"{node.name}{_signature(init) if init else '()'}"
            classes.append({
                "name": node.name,
                "signature": signature,
                "docstring": ast.get_docstring(node) or "",
                "needs_npe": _needs_npe(node),
                "methods": [
                    _api_entry(child)
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and not child.name.startswith("_")
                ],
            })
        if not functions and not classes:
            continue
        relative = path.relative_to(ROOT).as_posix()
        module = "posteriorcheck.config" if path.name == "config.py" else \
            "posteriorcheck." + path.parent.name
        modules.append({
            "module": module,
            "file": relative,
            "needs_npe": _needs_npe(tree),
            "functions": functions,
            "classes": classes,
        })
    if not modules:
        raise ValueError("API reference generated no public modules")
    if any(name in sys.modules for name in HEAVY_MODULES):
        raise ValueError("API generation imported a heavy dependency")
    return {"source": "posteriorcheck/src (parsed with ast)", "modules": modules}


def sync_writeup_route():
    """Emit the writeup route only when site/content/writeup.md exists."""
    if WRITEUP_SOURCE.exists():
        page = (
            "---\n"
            'import Layout from "../components/Layout.astro";\n'
            'import data from "../data/generated/site-data.json";\n'
            'import Content from "../../content/writeup.md";\n'
            "---\n\n"
            + WRITEUP_MARKER
            + "<Layout title=\"Writeup\">\n"
            + "  <h1>Writeup</h1>\n"
            + "  <p class=\"banner\">{data.home.banner}. Not peer reviewed.</p>\n"
            + "  <Content />\n"
            + "</Layout>\n"
        )
        if not WRITEUP_PAGE.exists() or WRITEUP_PAGE.read_text() != page:
            WRITEUP_PAGE.write_text(page)
        return True
    if WRITEUP_PAGE.exists() and WRITEUP_MARKER in WRITEUP_PAGE.read_text():
        WRITEUP_PAGE.unlink()
    return False


def validate_pages(writeup_exists):
    required = [
        "index", "phase1", "phase2", "phase3", "phase4", "audit", "unresolved",
        "widget", "reproduce", "limitations", "install", "quickstart", "api", "cite", "references",
    ]
    if writeup_exists:
        required.append("writeup")
    for name in required:
        path = PAGES / f"{name}.astro"
        if not path.exists():
            raise FileNotFoundError(f"missing site page: {path}")
        source = path.read_text()
        if "components/Layout.astro" not in source:
            raise ValueError(f"page does not use the shared Layout: {path}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (PUBLIC / "figures").mkdir(parents=True, exist_ok=True)

    p1 = load("phase1_validation.json")
    p2 = load("phase2_summary.json")
    p3 = load("phase3_summary.json")
    p4a = load("phase4_reference_audit.json")
    p4r = load("phase4_refined_summary.json")
    kl = load("kl_vs_nsim.json")
    full = load("full_regression.json")
    seedvar = load("seed_variance_kl.json")

    question, banner, causes, next_check, repro, limitations, repo_url = read_readme()
    # The one numeric literal in the README limitations list is the nonlinear
    # density KL; replace it with the value from results JSON so no number is
    # typed into site data by hand.
    kl_31 = req(p4r, "nonlinear_density_kl")[0]
    limitations = [
        re.sub(r"\*\*[0-9.]+\s*nats\*\*", f"{kl_31['kl_mean']:.3f} nats", line).replace("**", "")
        for line in limitations
    ]

    # Strictly validate the keys the site renders, before writing anything.
    req(p1, "noise_whitening")
    nw = req(p1, "noise_whitening")
    req(nw, "overall_mean")
    req(nw, "overall_var")
    req(nw, "per_band_mean")
    req(nw, "per_band_var")
    pc = req(p1, "posterior_consistency_subset")
    req(pc, "posterior_z_mean")
    req(pc, "posterior_z_var")
    req(pc, "marginal_coverage68_per_dim")
    req(pc, "marginal_coverage95_per_dim")
    sens = req(p1, "sensitivity_perturbed_posterior")
    req(sens, "marginal_coverage68_mean")
    req(sens, "marginal_coverage95_mean")

    req(p2, "summary")
    for row in req(p2, "summary"):
        for key in (
            "n_sim", "c2st_mean", "c2st_median", "c2st_frac_lt_0.55",
            "mean_err_l2_mean", "kl_gauss_approx_mean",
        ):
            req(row, key, "phase2.summary.")

    e3 = req(p3, "exact_coverage")
    n3 = req(p3, "npe_coverage")
    mi3 = req(p3, "mutual_information")
    for obj, keys in (
        (e3, ("coverage68_mean", "coverage95_mean")),
        (n3, ("coverage68_mean", "coverage95_mean")),
        (mi3, ("closed_form_by_bands", "npe_info_gauss_mean", "npe_info_gauss_rel_err", "npe_info_knn_mean")),
    ):
        for key in keys:
            req(obj, key, "phase3.")

    audit = req(p4a, "linear_grid_validation")
    for key in ("lattice_c2st_mean", "jitter_c2st_mean", "lattice_frac_lt_0.55", "jitter_frac_lt_0.55"):
        req(audit, key, "phase4_reference_audit.")
    sbc = req(p4a, "nonlinear_npe_only_sbc")
    req(sbc, "coverage68_mean")
    req(sbc, "coverage95_mean")
    req(p4r, "phase1_quadrature_validation")
    req(p4r, "nonlinear_density_kl")
    mis = req(req(p4r, "misspecification_npe_only"), "results")
    for name in ("matched_gaussian", "student_t_nu3", "underestimated_2x"):
        for key in ("coverage68_mean", "coverage95_mean"):
            req(req(mis, name), key, f"misspecification.{name}.")

    req(kl, "by_nsim")
    req(kl, "config")
    kl_cfg = req(kl, "config")
    for key in ("grid_n", "n_kl", "n_post_kl", "data_seed"):
        req(kl_cfg, key, "kl_vs_nsim.config.")
    sbc_cfg = req(req(kl_cfg, "sbc"), "reference_expected")
    req(sbc_cfg, "coverage_0_68")
    req(sbc_cfg, "coverage_0_95")
    nominal = sorted(
        {
            float(f"{k.split('_')[1]}.{k.split('_')[2]}")
            for k in next(iter(req(kl, "by_nsim").values()))["per_seed"][0]["metrics"]
            if k.startswith("coverage_0_")
        }
    )

    kl_points = []
    for key, block in sorted(req(kl, "by_nsim").items(), key=lambda kv: int(kv[0])):
        req(block, "n_sim")
        req(block, "seeds")
        req(block, "per_seed")
        req(block, "summary")
        summ = req(block, "summary")
        for k in ("kl_mean_nats", "kl_std_nats", "kl_per_seed_nats", "coverage_0_68_mean", "coverage_0_95_mean"):
            req(summ, k, f"kl_vs_nsim.by_nsim.{key}.")
        rows = []
        for r in req(block, "per_seed"):
            m = req(r, "metrics", f"kl_vs_nsim.by_nsim.{key}.")
            rows.append(
                {
                    "seed": req(r, "seed"),
                    "kl_mean_nats": req(m, "kl_mean_nats"),
                    "coverage68": req(m, "coverage_0_68_mean"),
                    "coverage95": req(m, "coverage_0_95_mean"),
                }
            )
        kl_points.append(
            {
                "n_sim": req(block, "n_sim"),
                "seeds": req(block, "seeds"),
                "per_seed": rows,
                "mean_kl": summ["kl_mean_nats"],
                "std_kl": summ["kl_std_nats"],
                "coverage68": summ["coverage_0_68_mean"],
                "coverage95": summ["coverage_0_95_mean"],
                "wall_sec": req(block, "wall_sec"),
            }
        )

    req(full, "checks")
    checks = []
    for row in req(full, "checks"):
        for key in ("name", "tier", "expected", "reproduced", "tolerance", "wall_sec"):
            req(row, key, "full_regression.checks.")
        checks.append({k: row[k] for k in ("name", "tier", "expected", "reproduced", "tolerance", "wall_sec")})

    req(seedvar, "summary")
    req(seedvar, "seeds")

    # Phase pages use all non-quick figures. README explicitly excludes the
    # early reference-artifact figure phase4_noise_degradation.png.
    figure_names = sorted(
        p.name
        for p in FIGURES.glob("*.png")
        if "_quick" not in p.name
        and p.name not in {"phase4_noise_degradation.png", "phase4_nonlinear_c2st.png"}
    )
    readme_figures = set(re.findall(r"figures/([A-Za-z0-9_]+\.png)", (ROOT / "README.md").read_text()))
    for name in readme_figures:
        if name not in figure_names:
            raise FileNotFoundError(f"README figure missing or excluded: {name}")
    for stale in (PUBLIC / "figures").glob("*.png"):
        if stale.name not in figure_names:
            stale.unlink()
    figures = {}
    for name in figure_names:
        src = FIGURES / name
        if not src.exists():
            raise FileNotFoundError(f"missing figure referenced by README: {src}")
        shutil.copy2(src, PUBLIC / "figures" / name)
        w, h = png_size(src)
        alt_text = {
            "phase1_posterior_example.png": "Exact Gaussian posterior ellipses and marginals for the linear toy model",
            "phase2_metrics_vs_sims.png": "C2ST, posterior error and KL against number of NPE training simulations",
            "phase2_c2st_distribution.png": "Distribution of C2ST values at each training budget",
            "phase3_coverage.png": "Marginal coverage bands for exact and NPE posteriors",
            "phase3_info_vs_bands.png": "Closed-form information in nats versus number of bands",
            "phase3_sbc_ranks.png": "Simulation-based calibration rank histograms",
            "phase4_density_kl.png": "Discrete density KL against grid resolution",
            "phase4_grid_jitter_check.png": "C2ST values for lattice samples and jittered grid samples",
            "phase4_misspec_npe_coverage.png": "Coverage curves for matched, heavy-tailed and underestimated noise",
            "phase4_npe_only_sbc.png": "Nonlinear NPE-only simulation-based calibration coverage and ranks",
        }
        figures[name] = {
            "src": f"/figures/{name}",
            "width": w,
            "height": h,
            "alt": alt_text.get(name, name.replace("_", " ").removesuffix(".png")),
        }

    for doc in ("README.md", "LICENSE"):
        src = ROOT / doc
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, PUBLIC / doc)

    data = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "sources": ["results/phase1_validation.json", "results/phase2_summary.json", "results/phase3_summary.json", "results/phase4_reference_audit.json", "results/phase4_refined_summary.json", "results/kl_vs_nsim.json", "results/seed_variance_kl.json", "results/full_regression.json", "README.md", "CITATION.cff", "posteriorcheck/README.md", "posteriorcheck/pyproject.toml", "posteriorcheck/src/posteriorcheck/_version.py", "posteriorcheck/src"],
            "repo_url": repo_url,
            "versions": req(full, "versions"),
            "timestamp_utc": req(full, "timestamp_utc"),
        },
        "home": {
            "question": question,
            "banner": banner,
            "c2st": {
                "rows": [
                    {"n_sim": req(r, "n_sim"), "c2st_mean": req(r, "c2st_mean")}
                    for r in req(p2, "summary")
                ]
            },
            "coverage": {
                "coverage68": req(n3, "coverage68_mean"),
                "coverage95": req(n3, "coverage95_mean"),
            },
            "mi": {
                "gauss_rel_err": req(mi3, "npe_info_gauss_rel_err"),
                "closed_form_5bands": req(mi3, "closed_form_5bands"),
                "gauss_mean": req(mi3, "npe_info_gauss_mean"),
            },
            "misspec": {
                "matched68": req(req(mis, "matched_gaussian"), "coverage68_mean"),
                "under68": req(req(mis, "underestimated_2x"), "coverage68_mean"),
            },
        },
        "phase1": {
            "whitened_mean": nw["overall_mean"],
            "whitened_var": nw["overall_var"],
            "per_band_mean": nw["per_band_mean"],
            "per_band_var": nw["per_band_var"],
            "z_mean": pc["posterior_z_mean"],
            "z_var": pc["posterior_z_var"],
            "coverage68": sum(pc["marginal_coverage68_per_dim"]) / len(pc["marginal_coverage68_per_dim"]),
            "coverage95": sum(pc["marginal_coverage95_per_dim"]) / len(pc["marginal_coverage95_per_dim"]),
            "perturbed68": sens["marginal_coverage68_mean"],
            "perturbed95": sens["marginal_coverage95_mean"],
            "figures": [figures["phase1_posterior_example.png"]],
        },
        "phase2": {
            "rows": [
                {
                    "n_sim": r["n_sim"],
                    "c2st_mean": r["c2st_mean"],
                    "c2st_median": r["c2st_median"],
                    "frac_lt_055": r["c2st_frac_lt_0.55"],
                    "mean_err_l2": r["mean_err_l2_mean"],
                    "kl_gauss": r["kl_gauss_approx_mean"],
                }
                for r in req(p2, "summary")
            ],
            "figures": [figures["phase2_metrics_vs_sims.png"], figures["phase2_c2st_distribution.png"]],
        },
        "phase3": {
            "exact68": e3["coverage68_mean"],
            "exact95": e3["coverage95_mean"],
            "npe68": n3["coverage68_mean"],
            "npe95": n3["coverage95_mean"],
            "mi_by_bands": [{"k": i + 1, "nats": v} for i, v in enumerate(mi3["closed_form_by_bands"])],
            "gauss_mean": mi3["npe_info_gauss_mean"],
            "gauss_rel_err": mi3["npe_info_gauss_rel_err"],
            "knn_mean": mi3["npe_info_knn_mean"],
            "figures": [figures["phase3_info_vs_bands.png"], figures["phase3_coverage.png"], figures["phase3_sbc_ranks.png"]],
        },
        "phase4": {
            "sbc": {"coverage68": sbc["coverage68_mean"], "coverage95": sbc["coverage95_mean"], "n_train": sbc["n_train"]},
            "misspec": {
                "matched_gaussian": {"coverage68": mis["matched_gaussian"]["coverage68_mean"], "coverage95": mis["matched_gaussian"]["coverage95_mean"]},
                "student_t_nu3": {"coverage68": mis["student_t_nu3"]["coverage68_mean"], "coverage95": mis["student_t_nu3"]["coverage95_mean"]},
                "underestimated_2x": {"coverage68": mis["underestimated_2x"]["coverage68_mean"], "coverage95": mis["underestimated_2x"]["coverage95_mean"]},
            },
            "density_kl": [{"grid_n": r["grid_n"], "kl_mean": r["kl_mean"]} for r in p4r["nonlinear_density_kl"]],
            "figures": [figures["phase4_npe_only_sbc.png"], figures["phase4_misspec_npe_coverage.png"], figures["phase4_density_kl.png"]],
        },
        "audit": {
            "lattice_c2st_mean": audit["lattice_c2st_mean"],
            "jitter_c2st_mean": audit["jitter_c2st_mean"],
            "lattice_frac_lt": audit["lattice_frac_lt_0.55"],
            "jitter_frac_lt": audit["jitter_frac_lt_0.55"],
            "linear_kl": [{"grid_n": r["grid_n"], "kl_mean": r["kl_mean"]} for r in p4r["phase1_quadrature_validation"]],
            "figures": [figures["phase4_grid_jitter_check.png"], figures["phase4_density_kl.png"]],
        },
        "unresolved": {
            "source": "results/kl_vs_nsim.json",
            "config": {
                "grid_n": kl_cfg["grid_n"],
                "n_kl": kl_cfg["n_kl"],
                "n_post_kl": kl_cfg["n_post_kl"],
                "data_seed": kl_cfg["data_seed"],
                "reference68": sbc_cfg["coverage_0_68"],
                "reference95": sbc_cfg["coverage_0_95"],
                "nominal_levels": nominal,
            },
            "points": kl_points,
            "candidate_causes": causes,
            "next_check": next_check,
            "seed_study_file": "results/seed_variance_kl.json",
            "seed_study_seeds": req(seedvar, "seeds"),
        },
        "limitations": limitations,
        "reproduce": {
            "checks": checks,
            "wall_notes": req(full, "wall_notes"),
            "source": "results/full_regression.json",
            "instructions": repro,
            "links": [
                {"label": "Repository README", "href": "/README.md"},
                {"label": "MIT license", "href": "/LICENSE"},
            ],
        },
    }

    citation = parse_citation()
    citation["references"] = parse_citation_references()
    package = read_pyproject_meta()
    package["repo_url"] = data["meta"]["repo_url"]
    data["package"] = package
    data["citation"] = citation
    data["quickstart"] = read_quickstart_blocks()
    data["api"] = build_api_reference()
    data["meta"]["writeup_exists"] = sync_writeup_route()
    validate_pages(data["meta"]["writeup_exists"])

    target = OUT / "site-data.json"
    target.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {target} with {len(figure_names)} figures")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, FileNotFoundError, ValueError) as exc:
        print(f"BUILD DATA ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
