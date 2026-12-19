"""Strict build step: read repo JSON/README/figures and emit site data.

Fails loudly if any expected key, file, or figure is missing. Every number in
the emitted site data originates in results/*.json (or is computed from them).
Run from the repo root: python3 site/scripts/prepare_data.py
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
OUT = SITE / "src" / "data" / "generated"
PUBLIC = SITE / "public"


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
    next_check = "A long " + text.split("Possible causes include ", 1)[1].split(". A long ", 1)[1].strip().rstrip(".")
    repro = text.split("## Reproduce", 1)[1].split("```bash", 1)[1].split("```", 1)[0].strip().splitlines()
    limitations = [
        line[2:].strip()
        for line in text.split("## Limitations", 1)[1].split("## Reproduce", 1)[0].splitlines()
        if line.startswith("- ")
    ]
    cfg = (ROOT / ".git" / "config").read_text()
    origin_block = cfg.split('[remote "origin"]', 1)[1].split("[", 1)[0]
    repo_url = re.search(r"url\s*=\s*(\S+)", origin_block).group(1)
    return question, banner, causes, next_check, repro, limitations, repo_url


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
            "sources": ["results/phase1_validation.json", "results/phase2_summary.json", "results/phase3_summary.json", "results/phase4_reference_audit.json", "results/phase4_refined_summary.json", "results/kl_vs_nsim.json", "results/seed_variance_kl.json", "results/full_regression.json", "README.md"],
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

    target = OUT / "site-data.json"
    target.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {target} with {len(figure_names)} figures")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, FileNotFoundError, ValueError) as exc:
        print(f"BUILD DATA ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
