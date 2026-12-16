"""Evidence accumulation over rounds on the logit scale (never on sigmoid outputs)."""
import numpy as np

from attnn.metrics import threshold_at_fpr


def logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, np.float64), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def accumulate(z, pi_train=None) -> np.ndarray:
    """z [T, ...] per-round logits -> l [T, ...], l_t = l_{t-1} + z_t - logit(clip(pi_train)).
    pi_train=None accumulates without a prevalence term (BAE, raw scores)."""
    prior = 0.0 if pi_train is None else float(logit(pi_train))
    return np.cumsum(np.asarray(z, np.float64) - prior, axis=0)


def rounds_to_detect(l, tau: float) -> np.ndarray:
    """First round (1-based) with l_t > tau, per column; inf if never within the given rounds."""
    hit = np.asarray(l) > tau
    return np.where(hit.any(0), hit.argmax(0) + 1, np.inf)


def calibrate_tau(final_honest, fpr: float = 0.05) -> float:
    """tau such that at most `fpr` of honest clients end above it."""
    return threshold_at_fpr(final_honest, fpr)
