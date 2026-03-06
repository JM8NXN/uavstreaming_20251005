from onpolicy.envs.uav.core import UAVStreamCoreEnv, VariantSpec


class UAVStreamEqualDivisionEnv(UAVStreamCoreEnv):
    def __init__(self, args, **kwargs):
        super().__init__(
            args,
            variant_spec=VariantSpec(
                share_mode="equal",
                relay_enabled=True,
                encoding_mode="tile_split",
                obs_mode="full",
                share_attr="allocation_share_last",
            ),
            **kwargs,
        )


# Backward-compatible alias
UAVStreamEqualDivisionRBEnv = UAVStreamEqualDivisionEnv
