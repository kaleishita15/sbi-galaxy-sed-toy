"""Classifier two-sample test (C2ST).

Use C2ST only for comparisons where both sample sets are continuous draws from
comparable distributions (e.g. exact posterior samples vs NPE samples).

Do NOT use C2ST against samples drawn from a grid/lattice reference: lattice
samples are trivially separable from continuous samples even when the density is
correct (audit: C2ST 0.981 lattice, 0.891 jittered on a known linear-Gaussian
posterior). For grid references use density/cell-probability KL instead.
"""

from __future__ import annotations

import numpy as np

try:
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError as e:
    _SKLEARN_IMPORT_ERROR = e
else:
    _SKLEARN_IMPORT_ERROR = None


def c2st(samples_p: np.ndarray, samples_q: np.ndarray, seed: int = 0) -> float:
    """Return classifier accuracy; 0.5 means indistinguishable."""
    if _SKLEARN_IMPORT_ERROR is not None:
        missing = _SKLEARN_IMPORT_ERROR.name or "scikit-learn"
        raise ImportError(
            f"posteriorcheck.diagnostics.c2st requires optional dependency {missing!r}. "
            "Install with: pip install 'posteriorcheck[npe]'"
        ) from _SKLEARN_IMPORT_ERROR

    rng = np.random.default_rng(seed)
    p = np.asarray(samples_p)
    q = np.asarray(samples_q)
    n = min(len(p), len(q))
    p = p[rng.choice(len(p), n, replace=False)]
    q = q[rng.choice(len(q), n, replace=False)]
    X = np.vstack([p, q])
    y = np.concatenate([np.zeros(n), np.ones(n)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    clf = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=500, random_state=seed)
    clf.fit(Xtr, ytr)
    return float(clf.score(Xte, yte))
