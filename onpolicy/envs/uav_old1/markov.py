import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from types import SimpleNamespace
from caas_jupyter_tools import display_dataframe_to_user

# Ensure UAVStreamEnv exists
try:
    UAVStreamEnv
except NameError as e:
    raise RuntimeError("UAVStreamEnv is not defined in this session. Please run the previous cell first.") from e

# Default args (same as the user's defaults)
args = SimpleNamespace(
    carrier_frequency=2.4e9,
    bitrate_profile="chicago",
    weight_temp_jitter=0.8,
    weight_space_jitter=4.0,
    stall_penalty=10.0,
    area_side=1000.0,
    num_agents=4,
    episode_length=100,
    movement_mode="sweep",
    scenario_name="chicago",
    seed=1,
    eval_episodes=20,
)

uav_index = 0
S = 10  # env.n_agent_subcarriers by default
base_seed = 13579
n_episodes = 3

all_eps = []
for ep in range(1, n_episodes + 1):
    env = UAVStreamEnv(args)
    env.seed(base_seed + ep)
    env.reset()

    rows = []

    for t in range(1, env.episode_limit + 1):
        # Snapshot allocation to capture what will be USED in this step's rate computation
        is_relay_used = bool(env.agent_relay_flag[uav_index])
        relay_partner_used = int(env.relay_uav[uav_index]) if is_relay_used else -1
        n_dir_used = int(env.n_dir[uav_index])
        n_a2a_used = int(env.n_a2a_sbcr_relay[uav_index, relay_partner_used]) if is_relay_used else 0
        n_a2g_used = int(env.n_a2g_sbcr_relay[relay_partner_used, uav_index]) if is_relay_used else 0

        # Counterfactual "always direct" capacity with current channel
        r_dir_1sc = env.sub_bandwidth * np.log2(1.0 + env._snr_p2u_1sc(uav_index, uav_index))
        direct_only_cap_current = S * float(r_dir_1sc)

        # Best relay capacity under current channel
        best_cap = 0.0
        best_partner = -1
        best_k = 0
        for i in range(env.n_uavs):
            if i == uav_index:
                continue
            r1 = env.sub_bandwidth * np.log2(1.0 + env._snr_u2u_1sc(uav_index, i))
            r2 = env.sub_bandwidth * np.log2(1.0 + env._snr_p2u_1sc(i, uav_index))
            k, _ = env.split_twohop_integer(S, float(r1), float(r2))
            cap_int = min(k * float(r1), (S - k) * float(r2))
            if cap_int > best_cap:
                best_cap = cap_int
                best_partner = i
                best_k = k

        # Advance one step (this computes total_transmission_rate for *this* step)
        done, info = env.step()
        effective_rate = float(env.total_transmission_rate[uav_index])

        rows.append({
            "episode": ep,
            "step": t,
            "effective_rate": effective_rate,
            "mode_used": "relay" if is_relay_used else "direct",
            "relay_partner_used": relay_partner_used if is_relay_used else np.nan,
            "n_dir_used": n_dir_used,
            "n_a2a_used": n_a2a_used,
            "n_a2g_used": n_a2g_used,
            "direct_only_cap_current": direct_only_cap_current,
            "best_relay_cap_current": best_cap,
            "best_relay_partner_current": best_partner if best_partner >= 0 else np.nan,
            "best_relay_k_a2a_current": best_k if best_partner >= 0 else np.nan,
        })

    df_ep = pd.DataFrame(rows)
    all_eps.append(df_ep)

    # Show per-episode table
    display_dataframe_to_user(f"Transmission rate timeseries for UAV {uav_index} (Episode {ep})", df_ep)

    # Plot per-episode chart (single figure, multiple lines; no explicit colors)
    plt.figure()
    plt.plot(df_ep["step"], df_ep["effective_rate"], label="effective_rate")
    plt.plot(df_ep["step"], df_ep["direct_only_cap_current"], label="direct_only_cap_current")
    plt.plot(df_ep["step"], df_ep["best_relay_cap_current"], label="best_relay_cap_current")
    plt.title(f"UAV {uav_index} transmission rate over time (Episode {ep})")
    plt.xlabel("Step")
    plt.ylabel("Rate [bit/s]")
    plt.legend()
    plt.tight_layout()
    plt.show()

df_all = pd.concat(all_eps, ignore_index=True)

# Save combined CSV
csv_path = "/mnt/data/uav_transmission_rate_timeseries_uav0_3episodes.csv"
df_all.to_csv(csv_path, index=False)
csv_path