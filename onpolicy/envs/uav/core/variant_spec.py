from dataclasses import dataclass
from typing import Literal
import warnings

ShareMode = Literal["equal", "maxmin", "alpha_fixed"]
EncodingMode = Literal["tile_split", "single_qp"]
ObsMode = Literal["full", "compact"]
ShareAttr = Literal["allocation_share_last", "tdma_share_last", "rb_share_last"]

ALLOCATION_SHARE_ATTR = "allocation_share_last"
_LEGACY_SHARE_ATTR_MAP = {
    "tdma_share_last": ALLOCATION_SHARE_ATTR,
    "rb_share_last": ALLOCATION_SHARE_ATTR,
}


def normalize_share_attr(share_attr: str, *, warn: bool = False) -> str:
    if share_attr == ALLOCATION_SHARE_ATTR:
        return ALLOCATION_SHARE_ATTR

    mapped = _LEGACY_SHARE_ATTR_MAP.get(share_attr)
    if mapped is not None:
        if warn:
            warnings.warn(
                f"share_attr='{share_attr}' is deprecated; use '{ALLOCATION_SHARE_ATTR}' instead.",
                DeprecationWarning,
                stacklevel=3,
            )
        return mapped

    valid = [ALLOCATION_SHARE_ATTR, *_LEGACY_SHARE_ATTR_MAP.keys()]
    raise ValueError(f"Unsupported share_attr: {share_attr}. Expected one of {valid}.")


@dataclass(frozen=True)
class VariantSpec:
    share_mode: ShareMode
    relay_enabled: bool
    encoding_mode: EncodingMode
    obs_mode: ObsMode
    share_attr: ShareAttr
