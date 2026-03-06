from onpolicy.envs.uav.core import UAVStreamCoreEnv, VariantSpec


class UAVStreamNonRelayQPEnv(UAVStreamCoreEnv):
    def __init__(self, args, **kwargs):
        super().__init__(
            args,
            variant_spec=VariantSpec(
                share_mode="equal",
                relay_enabled=False,
                encoding_mode="single_qp",
                obs_mode="compact",
                share_attr="allocation_share_last",
            ),
            **kwargs,
        )
