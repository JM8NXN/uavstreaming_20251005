from argparse import Namespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gym = pytest.importorskip("gym")

from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import CrossAttentionLinkScorerActor
from onpolicy.algorithms.utils.distributions import FixedCategorical
from onpolicy.algorithms.utils.util import check


def _make_args(use_recurrent_policy=True, link_attention_layers=1):
    return Namespace(
        hidden_size=32,
        gain=0.05,
        use_orthogonal=True,
        use_feature_normalization=True,
        use_policy_active_masks=True,
        use_naive_recurrent_policy=False,
        use_recurrent_policy=use_recurrent_policy,
        recurrent_N=1,
        actor_layer_N=2,
        use_ReLU=True,
        link_attention_heads=4,
        link_attention_layers=link_attention_layers,
        link_attention_ffn_mult=2,
        link_attention_dropout=0.0,
    )


def _make_inputs(actor, batch_size, use_available_actions):
    obs = torch.randn(batch_size, actor.n_links * actor.link_feature_dim)
    rnn_states = torch.randn(batch_size, actor._recurrent_N, actor.hidden_size)
    masks = torch.ones(batch_size, 1)
    available_actions = None
    if use_available_actions:
        available_actions = torch.ones(batch_size, actor.n_links)
        if actor.n_links > 1:
            available_actions[0, -1] = 0.0
            available_actions[-1, 0] = 0.0
    return obs, rnn_states, masks, available_actions


def _legacy_compute_logits(actor, obs, rnn_states, masks, available_actions=None):
    obs = check(obs).to(**actor.tpdv)
    rnn_states = check(rnn_states).to(**actor.tpdv)
    masks = check(masks).to(**actor.tpdv)
    if available_actions is not None:
        available_actions = check(available_actions).to(**actor.tpdv)

    link_embed = actor._encode_links(obs)
    temporal_context, rnn_states = actor._temporal_context(link_embed, rnn_states, masks)
    logits = []
    for link_idx in range(actor.n_links):
        own = link_embed[:, link_idx, :]
        if actor.n_links > 1:
            other_indices = [idx for idx in range(actor.n_links) if idx != link_idx]
            others = link_embed[:, other_indices, :]
        else:
            others = link_embed.new_zeros((link_embed.size(0), 0, actor.hidden_size))

        query_state = actor.query_seed(torch.cat((own, temporal_context), dim=-1))
        other_context = own.new_zeros(own.shape)
        for block in actor.cross_attn_blocks:
            query_state, other_context = block(query_state, others)

        scorer_input = torch.cat((own, other_context, temporal_context), dim=-1)
        logits.append(actor.scorer(scorer_input).squeeze(-1))

    logits = torch.stack(logits, dim=1)
    if available_actions is not None:
        logits = logits.masked_fill(available_actions == 0, -1.0e10)
    return logits, rnn_states


@pytest.mark.parametrize("n_links", [1, 10])
@pytest.mark.parametrize("use_available_actions", [False, True])
@pytest.mark.parametrize("use_recurrent_policy", [False, True])
@pytest.mark.parametrize("link_attention_layers", [1, 2])
def test_crossattn_logits_match_legacy_sequential(
    n_links,
    use_available_actions,
    use_recurrent_policy,
    link_attention_layers,
):
    torch.manual_seed(7)
    link_feature_dim = 7
    args = _make_args(
        use_recurrent_policy=use_recurrent_policy,
        link_attention_layers=link_attention_layers,
    )
    obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(n_links * link_feature_dim,), dtype=np.float32)
    action_space = gym.spaces.Discrete(n_links)
    actor = CrossAttentionLinkScorerActor(args, obs_space, action_space)

    obs, rnn_states, masks, available_actions = _make_inputs(actor, batch_size=5, use_available_actions=use_available_actions)
    new_logits, new_rnn_states = actor._compute_logits(obs, rnn_states, masks, available_actions)
    legacy_logits, legacy_rnn_states = _legacy_compute_logits(actor, obs, rnn_states, masks, available_actions)

    assert torch.allclose(new_logits, legacy_logits, atol=1.0e-6, rtol=1.0e-6)
    assert torch.allclose(new_rnn_states, legacy_rnn_states, atol=1.0e-6, rtol=1.0e-6)


@pytest.mark.parametrize("use_recurrent_policy", [False, True])
def test_crossattn_forward_and_evaluate_match_legacy_sequential(use_recurrent_policy):
    torch.manual_seed(11)
    n_links = 10
    link_feature_dim = 7
    args = _make_args(use_recurrent_policy=use_recurrent_policy, link_attention_layers=2)
    obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(n_links * link_feature_dim,), dtype=np.float32)
    action_space = gym.spaces.Discrete(n_links)
    actor = CrossAttentionLinkScorerActor(args, obs_space, action_space)

    obs, rnn_states, masks, available_actions = _make_inputs(actor, batch_size=4, use_available_actions=True)
    legacy_logits, legacy_rnn_states = _legacy_compute_logits(actor, obs, rnn_states, masks, available_actions)
    legacy_dist = FixedCategorical(logits=legacy_logits)
    legacy_actions = legacy_dist.mode()
    legacy_log_probs = legacy_dist.log_probs(legacy_actions)
    active_masks = torch.ones(obs.size(0), 1)
    legacy_entropy = (legacy_dist.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()

    actions, action_log_probs, next_rnn_states = actor.forward(
        obs,
        rnn_states,
        masks,
        available_actions=available_actions,
        deterministic=True,
    )
    eval_log_probs, eval_entropy = actor.evaluate_actions(
        obs,
        rnn_states,
        legacy_actions,
        masks,
        available_actions=available_actions,
        active_masks=active_masks,
    )

    assert torch.equal(actions, legacy_actions)
    assert torch.allclose(action_log_probs, legacy_log_probs, atol=1.0e-6, rtol=1.0e-6)
    assert torch.allclose(eval_log_probs, legacy_log_probs, atol=1.0e-6, rtol=1.0e-6)
    assert torch.allclose(eval_entropy, legacy_entropy, atol=1.0e-6, rtol=1.0e-6)
    assert torch.allclose(next_rnn_states, legacy_rnn_states, atol=1.0e-6, rtol=1.0e-6)
