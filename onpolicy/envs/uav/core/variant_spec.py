from dataclasses import dataclass
from typing import Literal

ShareMode = Literal["equal", "maxmin"]
EncodingMode = Literal["tile_split", "single_qp"]
ObsMode = Literal["full", "compact"]
ShareAttr = Literal["tdma_share_last", "rb_share_last"]


@dataclass(frozen=True)
class VariantSpec:
    share_mode: ShareMode
    relay_enabled: bool
    encoding_mode: EncodingMode
    obs_mode: ObsMode
    share_attr: ShareAttr
