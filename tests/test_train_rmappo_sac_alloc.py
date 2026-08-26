import sys
import types

import pytest

pytest.importorskip("torch")


class _Flags:
    def __call__(self, argv):
        return argv


if "absl" not in sys.modules:
    flags_module = types.ModuleType("absl.flags")
    flags_module.FLAGS = _Flags()
    absl_module = types.ModuleType("absl")
    absl_module.flags = flags_module
    sys.modules["absl"] = absl_module
    sys.modules["absl.flags"] = flags_module

if "wandb" not in sys.modules:
    wandb_module = types.ModuleType("wandb")
    wandb_module.run = None
    wandb_module.init = lambda *args, **kwargs: None
    wandb_module.log = lambda *args, **kwargs: None
    sys.modules["wandb"] = wandb_module

from onpolicy.config import get_config  # noqa: E402
from onpolicy.scripts.train import train as train_module  # noqa: E402


def _base_cli_args():
    return [
        "--algorithm_name", "rmappo_sac_alloc",
        "--env_name", "uavstreaming",
        "--scenario_name", "chicago",
        "--experiment_name", "test",
        "--user_name", "test",
        "--seed", "1",
        "--num_agents", "3",
        "--episode_length", "1",
        "--num_env_steps", "1",
        "--n_rollout_threads", "1",
        "--n_eval_rollout_threads", "1",
        "--time_allocation_mode", "dirichlet",
        "--relay_mode", "on",
        "--tile_split_mode", "split",
        "--link_selection_mode", "rl_score",
        "--use_wandb",
    ]


def test_parser_accepts_rmappo_sac_alloc():
    parser = get_config()
    parsed = train_module.parse_args(_base_cli_args(), parser)
    assert parsed.algorithm_name == "rmappo_sac_alloc"


def test_parser_accepts_rmappo_ddpg_alloc_with_matched_defaults():
    args = _base_cli_args()
    args[args.index("rmappo_sac_alloc")] = "rmappo_ddpg_alloc"
    parsed = train_module.parse_args(args, get_config())
    assert parsed.algorithm_name == "rmappo_ddpg_alloc"
    assert parsed.ddpg_actor_lr == pytest.approx(3.0e-4)
    assert parsed.ddpg_critic_lr == pytest.approx(3.0e-4)
    assert parsed.ddpg_buffer_size == 200000
    assert parsed.ddpg_batch_size == 256
    assert parsed.ddpg_learning_starts == 10000
    assert parsed.ddpg_tau == pytest.approx(0.005)
    assert parsed.ddpg_exploration_noise == pytest.approx(0.1)


def test_train_main_rejects_non_dirichlet_allocator_mode():
    args = _base_cli_args()
    idx = args.index("dirichlet")
    args[idx] = "equal"

    with pytest.raises(ValueError, match="supports only --time_allocation_mode dirichlet"):
        train_module.main(args)


def test_train_main_rejects_non_box_allocator_action_space(monkeypatch):
    class _Box:
        shape = (1,)
        dtype = "float32"

    class _Discrete:
        n = 3

    class _FakeEnv:
        observation_space = [_Box(), _Box(), _Box(), _Box(), _Box(), _Box(), _Box()]
        share_observation_space = observation_space
        action_space = [_Discrete(), _Discrete(), _Discrete(), _Discrete(), _Discrete(), _Discrete(), _Discrete()]

    monkeypatch.setattr(train_module, "make_train_env", lambda all_args, env_cls: _FakeEnv())
    monkeypatch.setattr(train_module, "make_eval_env", lambda all_args, env_cls: None)

    with pytest.raises(ValueError, match="requires a Box allocator action space"):
        train_module.main(_base_cli_args())
