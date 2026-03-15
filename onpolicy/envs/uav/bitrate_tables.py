# Auto-generated from seq*_qp*.mp4 using ffprobe
# bitrate unit: bits per second (bps)

import numpy as np

QP_MIN = 30
QP_MAX = 50

BITRATE_PROFILE_TO_SCENE = {
    "scene3": 3,
    "scene4": 4,
    "scene5": 5,
}

BITRATE_TABLES = {
    3: {
        30: 10978280,
        31: 9350296,
        32: 7992567,
        33: 6826205,
        34: 5851385,
        35: 5003365,
        36: 4261523,
        37: 3627803,
        38: 3084215,
        39: 2611900,
        40: 2198060,
        41: 1839475,
        42: 1531888,
        43: 1268157,
        44: 1049558,
        45: 870802,
        46: 724422,
        47: 601518,
        48: 502687,
        49: 420814,
        50: 368552,
    },
    4: {
        30: 9491939,
        31: 8027556,
        32: 6819927,
        33: 5802178,
        34: 4952277,
        35: 4226866,
        36: 3593017,
        37: 3058115,
        38: 2602776,
        39: 2212575,
        40: 1870670,
        41: 1577357,
        42: 1326902,
        43: 1114686,
        44: 936214,
        45: 790625,
        46: 669462,
        47: 565614,
        48: 481902,
        49: 408976,
        50: 362884,
    },
    5: {
        30: 7560004,
        31: 6381747,
        32: 5417333,
        33: 4605782,
        34: 3934758,
        35: 3358599,
        36: 2860516,
        37: 2436919,
        38: 2076422,
        39: 1771116,
        40: 1500462,
        41: 1269983,
        42: 1073378,
        43: 906299,
        44: 764986,
        45: 649101,
        46: 551350,
        47: 467076,
        48: 399687,
        49: 341992,
        50: 305856,
    },
}


def normalize_bitrate_profile(profile):
    if not isinstance(profile, str):
        raise ValueError(
            f"bitrate_profile must be a string in {tuple(BITRATE_PROFILE_TO_SCENE)}, got {profile!r}."
        )
    normalized = profile.strip().lower()
    if normalized not in BITRATE_PROFILE_TO_SCENE:
        raise ValueError(
            f"Unsupported bitrate_profile: {profile!r}. "
            f"Expected one of {tuple(BITRATE_PROFILE_TO_SCENE)}."
        )
    return normalized


def get_full_frame_bitrate_table(profile, qp_min=QP_MIN, qp_max=QP_MAX):
    normalized = normalize_bitrate_profile(profile)
    scene_id = BITRATE_PROFILE_TO_SCENE[normalized]
    scene_table = BITRATE_TABLES[scene_id]
    qps = range(int(qp_min), int(qp_max) + 1)
    missing_qps = [qp for qp in qps if qp not in scene_table]
    if missing_qps:
        raise ValueError(
            f"Bitrate table for {normalized} is missing QPs: {missing_qps}."
        )
    return np.array([scene_table[qp] for qp in qps], dtype=np.float64)


def get_tile_bitrate_table(profile, n_tiles, qp_min=QP_MIN, qp_max=QP_MAX):
    n_tiles = int(n_tiles)
    if n_tiles <= 0:
        raise ValueError(f"n_tiles must be positive, got {n_tiles}.")
    full_frame_table = get_full_frame_bitrate_table(profile, qp_min=qp_min, qp_max=qp_max)
    return full_frame_table / float(n_tiles)
