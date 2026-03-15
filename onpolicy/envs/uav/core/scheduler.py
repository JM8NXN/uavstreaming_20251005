import math
import warnings
from typing import Callable, Optional, Tuple, Union

import numpy as np

"""
Scheduler for the UAV environment's OFDMA-based share-relaxed resource model.

The model assumes:
- orthogonal multi-user access over a total bandwidth-time resource
- a frequency-flat effective link per UAV flow within each environment step
- continuous resource shares instead of explicit RB/subcarrier assignment

Internally, each candidate link is represented by spectral efficiency
eta = log2(1 + SNR), and the achieved rate is computed as
resource_share * total_bandwidth * eta.
This keeps the implementation aligned with an OFDMA-based system
interpretation without claiming RB-level scheduling or frequency-selective
channel optimization.
"""


def validate_alpha_fairness_alpha(alpha: float) -> float:
    a = float(alpha)
    if abs(a + 1.0) < 1e-8:
        return -1.0
    if a <= 0.0:
        raise ValueError(f"alpha must be > 0 or exactly -1, got {alpha}.")
    return a


def compute_share_equal(n_uavs: int) -> np.ndarray:
    if n_uavs <= 0:
        return np.zeros(0, dtype=np.float64)
    return np.full(int(n_uavs), 1.0 / float(n_uavs), dtype=np.float64)


def compute_share_maxmin(c_dec: np.ndarray, eps: float) -> np.ndarray:
    c_dec = np.asarray(c_dec, dtype=np.float64)
    n_uavs = int(c_dec.shape[0])
    share = np.zeros(n_uavs, dtype=np.float64)
    mask = c_dec > float(eps)
    if not np.any(mask):
        return compute_share_equal(n_uavs)

    invc = np.zeros(n_uavs, dtype=np.float64)
    invc[mask] = 1.0 / c_dec[mask]
    denom = float(np.sum(invc[mask]))
    if denom <= float(eps):
        share[mask] = 1.0 / float(np.sum(mask))
        return share

    share[mask] = invc[mask] / denom
    return share


def compute_share_alpha_fair(c_dec: np.ndarray, eps: float, alpha: float) -> np.ndarray:
    c_dec = np.asarray(c_dec, dtype=np.float64)
    n_uavs = int(c_dec.shape[0])
    if n_uavs <= 0:
        return np.zeros(0, dtype=np.float64)

    a = validate_alpha_fairness_alpha(alpha)
    if a == -1.0:
        return compute_share_maxmin(c_dec, eps)
    if abs(a - 1.0) < 1e-8:
        return compute_share_equal(n_uavs)

    c = np.maximum(c_dec, float(eps))
    exponent = (1.0 - a) / a
    w = np.power(c, exponent)
    s = float(np.sum(w))
    if np.any(~np.isfinite(w)) or (not np.isfinite(s)) or s <= float(eps):
        return compute_share_equal(n_uavs)
    return (w / s).astype(np.float64)


def _spectral_efficiency_from_snr(snr: float) -> float:
    return math.log2(1.0 + float(snr))


def _rate_from_spectral_efficiency(
    spectral_efficiency: Union[np.ndarray, float],
    total_bandwidth: float,
) -> np.ndarray:
    return float(total_bandwidth) * np.asarray(spectral_efficiency, dtype=np.float64)


def _compute_direct_spectral_efficiency_vector(
    *,
    n_uavs: int,
    snr_p2u: Callable[[int, int, bool], float],
    use_prev: bool,
) -> np.ndarray:
    u = int(n_uavs)
    direct_eta = np.zeros(u, dtype=np.float64)
    for j in range(u):
        snr_dir = snr_p2u(i_uav=j, j_pilot=j, use_prev=use_prev)
        direct_eta[j] = _spectral_efficiency_from_snr(snr_dir)
    return direct_eta


def _compute_relay_spectral_efficiency_matrix(
    *,
    n_uavs: int,
    eps: float,
    snr_p2u: Callable[[int, int, bool], float],
    snr_u2u: Callable[[int, int, bool], float],
    relay_enabled: bool,
    use_prev: bool,
) -> np.ndarray:
    u = int(n_uavs)
    relay_eta = np.full((u, u), -np.inf, dtype=np.float64)

    if not relay_enabled:
        return relay_eta

    for j in range(u):
        for i in range(u):
            if i == j:
                continue
            snr_u2u_val = snr_u2u(i_tx=j, j_rx=i, use_prev=use_prev)
            snr_p2u_val = snr_p2u(i_uav=i, j_pilot=j, use_prev=use_prev)

            eta_u2u = _spectral_efficiency_from_snr(snr_u2u_val)
            eta_p2u = _spectral_efficiency_from_snr(snr_p2u_val)
            relay_eta[j, i] = (eta_u2u * eta_p2u) / max(eta_u2u + eta_p2u, float(eps))

    return relay_eta


def compute_link_option_summary(
    *,
    n_uavs: int,
    total_bandwidth: float,
    eps: float,
    snr_p2u: Callable[[int, int, bool], float],
    snr_u2u: Callable[[int, int, bool], float],
    relay_enabled: bool,
    topk: int = 2,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    u = int(n_uavs)
    k = max(1, int(topk))

    direct_pred_eta = _compute_direct_spectral_efficiency_vector(
        n_uavs=u,
        snr_p2u=snr_p2u,
        use_prev=True,
    )
    direct_real_eta = _compute_direct_spectral_efficiency_vector(
        n_uavs=u,
        snr_p2u=snr_p2u,
        use_prev=False,
    )
    relay_pred_eta = _compute_relay_spectral_efficiency_matrix(
        n_uavs=u,
        eps=eps,
        snr_p2u=snr_p2u,
        snr_u2u=snr_u2u,
        relay_enabled=relay_enabled,
        use_prev=True,
    )
    relay_real_eta = _compute_relay_spectral_efficiency_matrix(
        n_uavs=u,
        eps=eps,
        snr_p2u=snr_p2u,
        snr_u2u=snr_u2u,
        relay_enabled=relay_enabled,
        use_prev=False,
    )
    direct_pred_rate = _rate_from_spectral_efficiency(direct_pred_eta, total_bandwidth)
    direct_real_rate = _rate_from_spectral_efficiency(direct_real_eta, total_bandwidth)
    relay_pred_rate = _rate_from_spectral_efficiency(relay_pred_eta, total_bandwidth)
    relay_real_rate = _rate_from_spectral_efficiency(relay_real_eta, total_bandwidth)

    relay_candidates = np.zeros((u, k), dtype=int)
    link_option_pred = np.zeros((u, k + 1), dtype=np.float64)
    link_option_real = np.zeros((u, k + 1), dtype=np.float64)
    best_relay = np.arange(u, dtype=int)
    relay_mode = np.zeros(u, dtype=int)
    best_pred = direct_pred_rate.copy()
    best_real = direct_real_rate.copy()
    greedy_link_idx = np.zeros(u, dtype=int)
    scheduling_metric = direct_pred_eta.copy()

    for j in range(u):
        row = relay_pred_eta[j].copy()
        row[j] = -np.inf
        ranked = [
            int(idx)
            for idx in np.argsort(row)[::-1]
            if idx != j and np.isfinite(row[idx])
        ]

        top_relays = ranked[:k]
        if len(top_relays) < k:
            top_relays.extend([j] * (k - len(top_relays)))

        relay_candidates[j] = np.asarray(top_relays, dtype=int)
        link_option_pred[j, 0] = direct_pred_rate[j]
        link_option_real[j, 0] = direct_real_rate[j]

        for cand_slot, relay_idx in enumerate(top_relays, start=1):
            if relay_idx == j:
                link_option_pred[j, cand_slot] = direct_pred_rate[j]
                link_option_real[j, cand_slot] = direct_real_rate[j]
            else:
                link_option_pred[j, cand_slot] = relay_pred_rate[j, relay_idx]
                link_option_real[j, cand_slot] = relay_real_rate[j, relay_idx]

        if ranked:
            relay_best = int(ranked[0])
            relay_best_pred_eta = float(relay_pred_eta[j, relay_best])
            if relay_best_pred_eta > float(direct_pred_eta[j]):
                best_relay[j] = relay_best
                relay_mode[j] = 1
                scheduling_metric[j] = relay_best_pred_eta
                best_pred[j] = float(relay_pred_rate[j, relay_best])
                best_real[j] = float(relay_real_rate[j, relay_best])
                greedy_link_idx[j] = 1

    if not relay_enabled:
        relay_candidates[:] = np.arange(u, dtype=int)[:, None]
        if k > 1:
            relay_candidates[:, 1:] = np.arange(u, dtype=int)[:, None]
        link_option_pred[:, 1:] = direct_pred_rate[:, None]
        link_option_real[:, 1:] = direct_real_rate[:, None]
        relay_mode[:] = 0
        best_relay[:] = np.arange(u, dtype=int)
        best_pred[:] = direct_pred_rate
        best_real[:] = direct_real_rate
        greedy_link_idx[:] = 0

    return (
        relay_candidates,
        link_option_pred,
        link_option_real,
        best_relay,
        relay_mode,
        best_pred,
        best_real,
        greedy_link_idx,
    )


def compute_relay_decision(
    n_uavs: int,
    total_bandwidth: float,
    eps: float,
    snr_p2u: Callable[[int, int, bool], float],
    snr_u2u: Callable[[int, int, bool], float],
    relay_enabled: bool,
    use_prev: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not use_prev:
        raise ValueError("compute_relay_decision() supports only use_prev=True.")

    _, _, _, best_relay, relay_mode, best_pred, _, _ = compute_link_option_summary(
        n_uavs=int(n_uavs),
        total_bandwidth=float(total_bandwidth),
        eps=float(eps),
        snr_p2u=snr_p2u,
        snr_u2u=snr_u2u,
        relay_enabled=relay_enabled,
        topk=2,
    )
    return best_relay, relay_mode, best_pred


def _resolve_total_bandwidth(
    total_bandwidth: Optional[float],
    n_rb: Optional[int],
    rb_bandwidth: Optional[float],
) -> float:
    if total_bandwidth is not None:
        bw = float(total_bandwidth)
        if bw <= 0.0:
            raise ValueError(f"total_bandwidth must be positive, got {total_bandwidth}.")
        return bw

    if n_rb is not None or rb_bandwidth is not None:
        if n_rb is None or rb_bandwidth is None:
            raise TypeError("Both n_rb and rb_bandwidth are required for legacy RB-mode calls.")
        warnings.warn(
            "apply_schedule(n_rb=..., rb_bandwidth=...) is deprecated; "
            "pass total_bandwidth=... instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        bw = float(n_rb) * float(rb_bandwidth)
        if bw <= 0.0:
            raise ValueError(
                f"Legacy RB bandwidth must be positive, got n_rb={n_rb}, rb_bandwidth={rb_bandwidth}."
            )
        return bw

    raise TypeError("apply_schedule() missing required keyword argument: 'total_bandwidth'.")


def _resolve_snr_functions(
    snr_p2u: Optional[Callable[[int, int, bool], float]],
    snr_u2u: Optional[Callable[[int, int, bool], float]],
    snr_p2u_1rb: Optional[Callable[[int, int, bool], float]],
    snr_u2u_1rb: Optional[Callable[[int, int, bool], float]],
) -> Tuple[Callable[[int, int, bool], float], Callable[[int, int, bool], float]]:
    if snr_p2u is None and snr_p2u_1rb is not None:
        warnings.warn(
            "snr_p2u_1rb is deprecated; pass snr_p2u instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        snr_p2u = snr_p2u_1rb

    if snr_u2u is None and snr_u2u_1rb is not None:
        warnings.warn(
            "snr_u2u_1rb is deprecated; pass snr_u2u instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        snr_u2u = snr_u2u_1rb

    if snr_p2u is None or snr_u2u is None:
        raise TypeError("apply_schedule() requires snr_p2u and snr_u2u callables.")

    return snr_p2u, snr_u2u


def apply_schedule(
    *,
    n_uavs: int,
    eps: float,
    share_mode: str,
    fixed_alpha: Optional[float] = None,
    relay_enabled: bool,
    topk: int = 2,
    total_bandwidth: Optional[float] = None,
    snr_p2u: Optional[Callable[[int, int, bool], float]] = None,
    snr_u2u: Optional[Callable[[int, int, bool], float]] = None,
    n_rb: Optional[int] = None,
    rb_bandwidth: Optional[float] = None,
    snr_p2u_1rb: Optional[Callable[[int, int, bool], float]] = None,
    snr_u2u_1rb: Optional[Callable[[int, int, bool], float]] = None,
    return_link_options: bool = False,
):
    """Apply orthogonal resource shares under the OFDMA-based relaxed model.

    The scheduler first computes a frequency-flat spectral efficiency per
    candidate link, then allocates a continuous orthogonal resource share over
    the total bandwidth-time resource. The achieved rate is computed as
    resource_share * total_bandwidth * spectral_efficiency. This intentionally
    abstracts away RB-level assignment and frequency selectivity.
    """
    u = int(n_uavs)
    bw = _resolve_total_bandwidth(
        total_bandwidth=total_bandwidth,
        n_rb=n_rb,
        rb_bandwidth=rb_bandwidth,
    )
    snr_p2u_fn, snr_u2u_fn = _resolve_snr_functions(
        snr_p2u=snr_p2u,
        snr_u2u=snr_u2u,
        snr_p2u_1rb=snr_p2u_1rb,
        snr_u2u_1rb=snr_u2u_1rb,
    )

    (
        relay_candidates,
        link_option_pred,
        link_option_real,
        best_relay,
        relay_mode,
        sched_reference_rate,
        achieved_rate_best,
        greedy_link_idx,
    ) = compute_link_option_summary(
        n_uavs=u,
        total_bandwidth=bw,
        eps=eps,
        snr_p2u=snr_p2u_fn,
        snr_u2u=snr_u2u_fn,
        relay_enabled=relay_enabled,
        topk=topk,
    )

    if share_mode == "equal":
        share = compute_share_equal(u)
    elif share_mode == "maxmin":
        share = compute_share_maxmin(sched_reference_rate, eps)
    elif share_mode == "alpha_fixed":
        if fixed_alpha is None:
            raise TypeError("apply_schedule(share_mode='alpha_fixed') requires fixed_alpha.")
        share = compute_share_alpha_fair(sched_reference_rate, eps, fixed_alpha)
    else:
        raise ValueError(f"Unsupported share_mode: {share_mode}")

    pred = (share * sched_reference_rate).astype(np.float64)
    achieved_r = (share * achieved_rate_best).astype(np.float64)
    feasible = True

    if return_link_options:
        return (
            share,
            achieved_r,
            feasible,
            best_relay,
            relay_mode,
            pred,
            relay_candidates,
            link_option_pred,
            link_option_real,
            greedy_link_idx,
        )

    return share, achieved_r, feasible, best_relay, relay_mode, pred
