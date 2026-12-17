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


def tau_at(tau, T: int) -> np.ndarray:
    """tau as a [T, 1] column: a per-round array (padded with its last value) or a scalar."""
    tau = np.atleast_1d(np.asarray(tau, np.float64))
    if len(tau) < T:
        tau = np.concatenate([tau, np.full(T - len(tau), tau[-1])])
    return tau[:T, None]


def rounds_to_detect(l, tau) -> np.ndarray:
    """First round (1-based) with l_t > tau_t, per column; inf if never within the given rounds.
    The cumulative belief drifts with t, so tau must be per round (see calibrate_tau)."""
    l = np.asarray(l)
    hit = l > tau_at(tau, l.shape[0])
    return np.where(hit.any(0), hit.argmax(0) + 1, np.inf)


def calibrate_tau(honest_l, fpr: float = 0.05) -> np.ndarray:
    """Per-round tau_t such that at most `fpr` of honest clients have l_t > tau_t.
    honest_l: list of [T_e, n_honest] belief arrays (episodes may have different T_e)."""
    T = max(a.shape[0] for a in honest_l)
    return np.array([threshold_at_fpr(np.concatenate([a[t] for a in honest_l if a.shape[0] > t]), fpr)
                     for t in range(T)])
