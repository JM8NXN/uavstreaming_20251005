import math
from typing import Callable, Tuple

import numpy as np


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


def compute_relay_decision(
    n_uavs: int,
    rb_bandwidth: float,
    eps: float,
    snr_p2u_1rb: Callable[[int, int, bool], float],
    snr_u2u_1rb: Callable[[int, int, bool], float],
    relay_enabled: bool,
    use_prev: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = int(n_uavs)
    best_relay = np.arange(u, dtype=int)
    relay_mode = np.zeros(u, dtype=int)
    c_dec = np.zeros(u, dtype=np.float64)

    for j in range(u):
        snr_dir = snr_p2u_1rb(i_uav=j, j_pilot=j, use_prev=use_prev)
        c_best = float(rb_bandwidth) * math.log2(1.0 + snr_dir)
        i_best = j

        if relay_enabled:
            for i in range(u):
                if i == j:
                    continue
                snr_u2u = snr_u2u_1rb(i_tx=j, j_rx=i, use_prev=use_prev)
                snr_p2u = snr_p2u_1rb(i_uav=i, j_pilot=j, use_prev=use_prev)

                r1 = float(rb_bandwidth) * math.log2(1.0 + snr_u2u)
                r2 = float(rb_bandwidth) * math.log2(1.0 + snr_p2u)
                c_relay = (r1 * r2) / max(r1 + r2, float(eps))

                if c_relay > c_best:
                    c_best = c_relay
                    i_best = i

        best_relay[j] = i_best
        relay_mode[j] = 0 if (i_best == j) else 1
        c_dec[j] = c_best

    if not relay_enabled:
        relay_mode[:] = 0
        best_relay[:] = np.arange(u, dtype=int)

    return best_relay, relay_mode, c_dec


def apply_schedule(
    *,
    n_uavs: int,
    n_rb: int,
    rb_bandwidth: float,
    eps: float,
    share_mode: str,
    relay_enabled: bool,
    snr_p2u_1rb: Callable[[int, int, bool], float],
    snr_u2u_1rb: Callable[[int, int, bool], float],
) -> Tuple[np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray, np.ndarray]:
    u = int(n_uavs)
    k = float(n_rb)

    best_relay, relay_mode, c_dec = compute_relay_decision(
        n_uavs=u,
        rb_bandwidth=rb_bandwidth,
        eps=eps,
        snr_p2u_1rb=snr_p2u_1rb,
        snr_u2u_1rb=snr_u2u_1rb,
        relay_enabled=relay_enabled,
        use_prev=True,
    )

    if share_mode == "equal":
        share = compute_share_equal(u)
    elif share_mode == "maxmin":
        share = compute_share_maxmin(c_dec, eps)
    else:
        raise ValueError(f"Unsupported share_mode: {share_mode}")

    pred = (share * k * c_dec).astype(np.float64)

    c_real = np.zeros(u, dtype=np.float64)
    for j in range(u):
        i_best = int(best_relay[j])
        if i_best == j:
            snr_dir = snr_p2u_1rb(i_uav=j, j_pilot=j, use_prev=False)
            c_real[j] = rb_bandwidth * math.log2(1.0 + snr_dir)
        else:
            snr_u2u = snr_u2u_1rb(i_tx=j, j_rx=i_best, use_prev=False)
            snr_p2u = snr_p2u_1rb(i_uav=i_best, j_pilot=j, use_prev=False)
            r1 = rb_bandwidth * math.log2(1.0 + snr_u2u)
            r2 = rb_bandwidth * math.log2(1.0 + snr_p2u)
            c_real[j] = (r1 * r2) / max(r1 + r2, eps)

    achieved_r = (share * k * c_real).astype(np.float64)
    feasible = True
    return share, achieved_r, feasible, best_relay, relay_mode, pred
