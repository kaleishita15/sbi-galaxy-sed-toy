from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_package_version_is_single_sourced():
    root = Path(__file__).resolve().parents[1] / "src"
    code = r"""
from pathlib import Path
import posteriorcheck
from posteriorcheck._version import __version__ as source_version
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
pyproject = Path(%r)
data = tomllib.loads(pyproject.read_text())
assert 'version' not in data['project']
assert data['project']['dynamic'] == ['version']
assert data['tool']['setuptools']['dynamic']['version']['attr'] == 'posteriorcheck._version.__version__'
assert posteriorcheck.__version__ == source_version == '0.1.0'
try:
    from importlib.metadata import version
    assert version('posteriorcheck') == posteriorcheck.__version__
except Exception:
    # Source-tree only execution without installed metadata is acceptable.
    pass
print('ok')
""" % str(Path(__file__).resolve().parents[1] / "pyproject.toml")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert proc.stdout.strip().splitlines()[-1] == "ok"


def test_core_modules_import_and_run_without_npe_extra():
    """Core exact/reference/diagnostic path must work without torch/sbi/sklearn."""
    root = Path(__file__).resolve().parents[1] / "src"
    code = r"""
import builtins, json, numpy as np
real_import = builtins.__import__
blocked = {'torch', 'sbi', 'sklearn'}

def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    top = name.split('.')[0]
    if top in blocked:
        raise ModuleNotFoundError(f"blocked import: {top}")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded

from posteriorcheck.simulators.linear_gaussian import LinearGaussianSED
from posteriorcheck.reference.exact_gaussian import exact_posterior, sample_exact_posterior
from posteriorcheck.diagnostics.coverage import marginal_coverage
from posteriorcheck.diagnostics.whitened import whitened_residuals, posterior_consistency
from posteriorcheck.diagnostics.information import closed_form_mi_linear_gaussian

sim = LinearGaussianSED()
rng = np.random.default_rng(0)
theta = sim.sample_prior(16, rng=rng)
x = sim.simulate(theta, rng=np.random.default_rng(1))
mu, cov = exact_posterior(sim, x[0])
samples = sample_exact_posterior(sim, x[0], 200, np.random.default_rng(2))
cov_out = marginal_coverage(theta[:4], np.stack([sample_exact_posterior(sim, x[i], 100, np.random.default_rng(10+i)) for i in range(4)]))
wr = whitened_residuals(sim, theta, x)
pc = posterior_consistency(sim, theta, x, np.random.default_rng(3), n_subset=8)
mi = closed_form_mi_linear_gaussian(sim)

print(json.dumps({
    'mu_shape': list(np.asarray(mu).shape),
    'cov_shape': list(np.asarray(cov).shape),
    'sample_shape': list(samples.shape),
    'coverage_keys': sorted(cov_out.keys()),
    'wr_mean': wr['overall_mean'],
    'pc_n': pc['n_subset'],
    'mi': mi,
}))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    out = proc.stdout.strip().splitlines()[-1]
    import json

    data = json.loads(out)
    assert data["mu_shape"] == [3]
    assert data["cov_shape"] == [3, 3]
    assert data["sample_shape"] == [200, 3]
    assert "coverage_0_68_mean" in data["coverage_keys"]
    assert data["pc_n"] == 8
    assert data["mi"] > 0


def test_npe_extra_missing_gives_install_hint():
    root = Path(__file__).resolve().parents[1] / "src"
    code = r"""
import builtins
import numpy as np
real_import = builtins.__import__
blocked = {'torch', 'sbi', 'sklearn'}

def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    top = name.split('.')[0]
    if top in blocked:
        raise ModuleNotFoundError(top)
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded

errors = []
try:
    from posteriorcheck.inference import train_npe  # noqa: F401
except Exception as e:
    errors.append(str(e))

try:
    from posteriorcheck.diagnostics.c2st import c2st
    c2st(np.zeros((10, 2)), np.ones((10, 2)), seed=0)
except Exception as e:
    errors.append(str(e))

print('||'.join(errors))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    msg = proc.stdout.strip()
    assert "posteriorcheck[npe]" in msg
    assert msg.count("posteriorcheck[npe]") >= 2
