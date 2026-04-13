import torch
import torch.nn as nn
import gym
import math
from copy import deepcopy
from onpolicy.algorithms.utils.util import init, check
from onpolicy.algorithms.utils.cnn import CNNBase
from onpolicy.algorithms.utils.mlp import MLPBase, MLPLayer
from onpolicy.algorithms.utils.rnn import RNNLayer
from onpolicy.algorithms.utils.act import ACTLayer
from onpolicy.algorithms.utils.distributions import FixedCategorical
from onpolicy.algorithms.utils.popart import PopArt
from onpolicy.utils.util import get_shape_from_obs_space


class AllLinkScorerActor(nn.Module):
    """Shared link scorer used by rl_all link-selection agents."""

    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(AllLinkScorerActor, self).__init__()
        self.hidden_size = args.hidden_size
        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_feature_normalization = args.use_feature_normalization
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self.tpdv = dict(dtype=torch.float32, device=device)

        obs_shape = get_shape_from_obs_space(obs_space)
        if len(obs_shape) != 1:
            raise ValueError("AllLinkScorerActor expects a flat Box observation space.")

        self.n_links = int(action_space.n)
        obs_dim = int(obs_shape[0])
        if obs_dim % self.n_links != 0:
            raise ValueError(
                f"rl_all observation dim {obs_dim} is not divisible by number of links {self.n_links}."
            )
        self.link_feature_dim = obs_dim // self.n_links

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(self.link_feature_dim)

        self.encoder = MLPLayer(
            self.link_feature_dim,
            self.hidden_size,
            args.actor_layer_N,
            self._use_orthogonal,
            args.use_ReLU,
        )

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
            scorer_dim = 2 * self.hidden_size
        else:
            scorer_dim = self.hidden_size

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=self._gain)

        self.scorer = init_(nn.Linear(scorer_dim, 1))
        self.to(device)

    def _compute_logits(self, obs, rnn_states, masks, available_actions=None):
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        batch_size = obs.shape[0]
        link_obs = obs.view(batch_size, self.n_links, self.link_feature_dim)
        if self._use_feature_normalization:
            link_obs = self.feature_norm(link_obs)

        link_embed = self.encoder(link_obs.reshape(batch_size * self.n_links, self.link_feature_dim))
        link_embed = link_embed.view(batch_size, self.n_links, self.hidden_size)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            pooled = link_embed.mean(dim=1)
            context, rnn_states = self.rnn(pooled, rnn_states, masks)
            context = context.unsqueeze(1).expand(-1, self.n_links, -1)
            scorer_input = torch.cat((link_embed, context), dim=-1)
        else:
            scorer_input = link_embed

        logits = self.scorer(scorer_input).squeeze(-1)
        if available_actions is not None:
            logits = logits.masked_fill(available_actions == 0, -1.0e10)
        return logits, rnn_states

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        logits, rnn_states = self._compute_logits(obs, rnn_states, masks, available_actions)
        action_logits = FixedCategorical(logits=logits)
        actions = action_logits.mode() if deterministic else action_logits.sample()
        action_log_probs = action_logits.log_probs(actions)
        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        logits, _ = self._compute_logits(obs, rnn_states, masks, available_actions)
        action = check(action).to(**self.tpdv)
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        action_logits = FixedCategorical(logits=logits)
        action_log_probs = action_logits.log_probs(action)
        if active_masks is not None:
            dist_entropy = (action_logits.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
        else:
            dist_entropy = action_logits.entropy().mean()
        return action_log_probs, dist_entropy


class _LinkCrossAttentionBlock(nn.Module):
    """Cross-attention block for comparing one target link against other links."""

    def __init__(self, hidden_size, n_heads, ffn_mult, dropout, use_orthogonal, use_relu):
        super(_LinkCrossAttentionBlock, self).__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                f"hidden_size {hidden_size} must be divisible by link_attention_heads {n_heads}."
            )

        self.hidden_size = int(hidden_size)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_size // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.dropout = nn.Dropout(float(dropout))
        self.norm1 = nn.LayerNorm(self.hidden_size)
        self.norm2 = nn.LayerNorm(self.hidden_size)

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        gain = nn.init.calculate_gain(["tanh", "relu"][use_relu])
        active_func = [nn.Tanh(), nn.ReLU()][use_relu]
        ffn_hidden = max(int(hidden_size * ffn_mult), self.hidden_size)

        def init_hidden_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        self.query_proj = init_hidden_(nn.Linear(self.hidden_size, self.hidden_size))
        self.key_proj = init_hidden_(nn.Linear(self.hidden_size, self.hidden_size))
        self.value_proj = init_hidden_(nn.Linear(self.hidden_size, self.hidden_size))
        self.out_proj = init_hidden_(nn.Linear(self.hidden_size, self.hidden_size))
        self.ffn = nn.Sequential(
            init_hidden_(nn.Linear(self.hidden_size, ffn_hidden)),
            active_func,
            nn.Dropout(float(dropout)),
            init_hidden_(nn.Linear(ffn_hidden, self.hidden_size)),
        )

    def forward(self, query_state, other_tokens, attn_mask=None):
        squeeze_query = False
        if query_state.dim() == 2:
            query_state = query_state.unsqueeze(1)
            squeeze_query = True

        if other_tokens.size(1) == 0:
            zero_context = torch.zeros_like(query_state)
            updated_query = self.norm2(query_state + self.ffn(self.norm1(query_state)))
            if squeeze_query:
                return updated_query.squeeze(1), zero_context.squeeze(1)
            return updated_query, zero_context

        batch_size, query_len = query_state.shape[:2]
        key_len = other_tokens.size(1)
        query = self.query_proj(query_state).view(batch_size, query_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        keys = self.key_proj(other_tokens).view(batch_size, key_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        values = self.value_proj(other_tokens).view(batch_size, key_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        scores = torch.matmul(query, keys.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn_mask = check(attn_mask).to(device=scores.device)
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 3:
                attn_mask = attn_mask.unsqueeze(1)
            attn_mask = attn_mask.to(dtype=torch.bool)
            scores = scores.masked_fill(attn_mask, torch.finfo(scores.dtype).min)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, values).permute(0, 2, 1, 3).contiguous().view(batch_size, query_len, self.hidden_size)
        context = self.out_proj(context)
        attn_residual = self.norm1(query_state + self.dropout(context))
        updated_query = self.norm2(attn_residual + self.dropout(self.ffn(attn_residual)))
        if squeeze_query:
            return updated_query.squeeze(1), context.squeeze(1)
        return updated_query, context


class CrossAttentionLinkScorerActor(nn.Module):
    """Cross-attention scorer that separates own-link features from other-link context."""

    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(CrossAttentionLinkScorerActor, self).__init__()
        self.hidden_size = args.hidden_size
        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_feature_normalization = args.use_feature_normalization
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self.n_attention_heads = int(getattr(args, "link_attention_heads", 4))
        self.n_attention_layers = int(getattr(args, "link_attention_layers", 1))
        self.attention_ffn_mult = int(getattr(args, "link_attention_ffn_mult", 2))
        self.attention_dropout = float(getattr(args, "link_attention_dropout", 0.0))
        self.tpdv = dict(dtype=torch.float32, device=device)

        if self.n_attention_heads <= 0:
            raise ValueError("--link_attention_heads must be >= 1.")
        if self.n_attention_layers <= 0:
            raise ValueError("--link_attention_layers must be >= 1.")
        if self.attention_ffn_mult <= 0:
            raise ValueError("--link_attention_ffn_mult must be >= 1.")

        obs_shape = get_shape_from_obs_space(obs_space)
        if len(obs_shape) != 1:
            raise ValueError("CrossAttentionLinkScorerActor expects a flat Box observation space.")

        self.n_links = int(action_space.n)
        obs_dim = int(obs_shape[0])
        if obs_dim % self.n_links != 0:
            raise ValueError(
                f"rl_all_crossattn observation dim {obs_dim} is not divisible by number of links {self.n_links}."
            )
        self.link_feature_dim = obs_dim // self.n_links

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(self.link_feature_dim)

        self.encoder = MLPLayer(
            self.link_feature_dim,
            self.hidden_size,
            args.actor_layer_N,
            self._use_orthogonal,
            args.use_ReLU,
        )

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        hidden_gain = nn.init.calculate_gain(["tanh", "relu"][args.use_ReLU])
        active_func = [nn.Tanh(), nn.ReLU()][args.use_ReLU]

        def init_hidden_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=hidden_gain)

        def init_output_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=self._gain)

        self.query_seed = nn.Sequential(
            init_hidden_(nn.Linear(2 * self.hidden_size, self.hidden_size)),
            active_func,
            nn.LayerNorm(self.hidden_size),
        )
        self.cross_attn_blocks = nn.ModuleList(
            [
                _LinkCrossAttentionBlock(
                    self.hidden_size,
                    self.n_attention_heads,
                    self.attention_ffn_mult,
                    self.attention_dropout,
                    self._use_orthogonal,
                    args.use_ReLU,
                )
                for _ in range(self.n_attention_layers)
            ]
        )
        self.scorer = nn.Sequential(
            init_hidden_(nn.Linear(3 * self.hidden_size, self.hidden_size)),
            active_func,
            nn.LayerNorm(self.hidden_size),
            init_output_(nn.Linear(self.hidden_size, 1)),
        )
        self.to(device)

    def _encode_links(self, obs):
        batch_size = obs.shape[0]
        link_obs = obs.view(batch_size, self.n_links, self.link_feature_dim)
        if self._use_feature_normalization:
            link_obs = self.feature_norm(link_obs)

        link_embed = self.encoder(link_obs.reshape(batch_size * self.n_links, self.link_feature_dim))
        return link_embed.view(batch_size, self.n_links, self.hidden_size)

    def _temporal_context(self, link_embed, rnn_states, masks):
        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            pooled = link_embed.mean(dim=1)
            context, rnn_states = self.rnn(pooled, rnn_states, masks)
            return context, rnn_states
        context = torch.zeros(
            link_embed.size(0),
            self.hidden_size,
            dtype=link_embed.dtype,
            device=link_embed.device,
        )
        return context, rnn_states

    def _score_all_links(self, link_embed, temporal_context):
        temporal_context = temporal_context.unsqueeze(1).expand(-1, self.n_links, -1)
        query_state = self.query_seed(torch.cat((link_embed, temporal_context), dim=-1))
        other_context = torch.zeros_like(query_state)

        if self.n_links > 1:
            self_mask = torch.eye(self.n_links, dtype=torch.bool, device=link_embed.device)
            for block in self.cross_attn_blocks:
                query_state, other_context = block(query_state, link_embed, attn_mask=self_mask)

        scorer_input = torch.cat((link_embed, other_context, temporal_context), dim=-1)
        return self.scorer(scorer_input).squeeze(-1)

    def _compute_logits(self, obs, rnn_states, masks, available_actions=None):
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        link_embed = self._encode_links(obs)
        temporal_context, rnn_states = self._temporal_context(link_embed, rnn_states, masks)
        logits = self._score_all_links(link_embed, temporal_context)

        if available_actions is not None:
            logits = logits.masked_fill(available_actions == 0, -1.0e10)
        return logits, rnn_states

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        logits, rnn_states = self._compute_logits(obs, rnn_states, masks, available_actions)
        action_logits = FixedCategorical(logits=logits)
        actions = action_logits.mode() if deterministic else action_logits.sample()
        action_log_probs = action_logits.log_probs(actions)
        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        logits, _ = self._compute_logits(obs, rnn_states, masks, available_actions)
        action = check(action).to(**self.tpdv)
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        action_logits = FixedCategorical(logits=logits)
        action_log_probs = action_logits.log_probs(action)
        if active_masks is not None:
            dist_entropy = (action_logits.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
        else:
            dist_entropy = action_logits.entropy().mean()
        return action_log_probs, dist_entropy


class _TokenSelfAttentionBlock(nn.Module):
    """Self-attention block over a short token sequence."""

    def __init__(self, hidden_size, n_heads, ffn_mult, dropout, use_orthogonal, use_relu):
        super(_TokenSelfAttentionBlock, self).__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                f"hidden_size {hidden_size} must be divisible by link_temporal_heads {n_heads}."
            )

        self.hidden_size = int(hidden_size)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_size // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.dropout = nn.Dropout(float(dropout))
        self.norm1 = nn.LayerNorm(self.hidden_size)
        self.norm2 = nn.LayerNorm(self.hidden_size)

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        gain = nn.init.calculate_gain(["tanh", "relu"][use_relu])
        active_func = [nn.Tanh(), nn.ReLU()][use_relu]
        ffn_hidden = max(int(hidden_size * ffn_mult), self.hidden_size)

        def init_hidden_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        self.query_proj = init_hidden_(nn.Linear(self.hidden_size, self.hidden_size))
        self.key_proj = init_hidden_(nn.Linear(self.hidden_size, self.hidden_size))
        self.value_proj = init_hidden_(nn.Linear(self.hidden_size, self.hidden_size))
        self.out_proj = init_hidden_(nn.Linear(self.hidden_size, self.hidden_size))
        self.ffn = nn.Sequential(
            init_hidden_(nn.Linear(self.hidden_size, ffn_hidden)),
            active_func,
            nn.Dropout(float(dropout)),
            init_hidden_(nn.Linear(ffn_hidden, self.hidden_size)),
        )

    def forward(self, x):
        batch_size, seq_len = x.shape[:2]
        query = self.query_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        keys = self.key_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        values = self.value_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        scores = torch.matmul(query, keys.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, values).permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len, self.hidden_size)
        context = self.out_proj(context)
        attn_residual = self.norm1(x + self.dropout(context))
        return self.norm2(attn_residual + self.dropout(self.ffn(attn_residual)))


class GlobalLinkScorerActor(nn.Module):
    """Global UAV-link token scorer with a per-UAV query over shared link context."""

    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(GlobalLinkScorerActor, self).__init__()
        self.hidden_size = args.hidden_size
        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_feature_normalization = args.use_feature_normalization
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self.n_uavs = int(getattr(args, "num_agents", 0))
        self.n_global_heads = int(getattr(args, "link_global_heads", 4))
        self.n_global_layers = int(getattr(args, "link_global_layers", 1))
        self.global_ffn_mult = int(getattr(args, "link_global_ffn_mult", 2))
        self.global_dropout = float(getattr(args, "link_global_dropout", 0.0))
        self.tpdv = dict(dtype=torch.float32, device=device)

        if self.n_uavs <= 0:
            raise ValueError("--num_agents must be >= 1 for rl_all_global.")
        if self.n_global_heads <= 0:
            raise ValueError("--link_global_heads must be >= 1.")
        if self.n_global_layers <= 0:
            raise ValueError("--link_global_layers must be >= 1.")
        if self.global_ffn_mult <= 0:
            raise ValueError("--link_global_ffn_mult must be >= 1.")

        obs_shape = get_shape_from_obs_space(obs_space)
        if len(obs_shape) != 1:
            raise ValueError("GlobalLinkScorerActor expects a flat Box observation space.")

        self.n_links = int(action_space.n)
        if self.n_links != self.n_uavs:
            raise ValueError(
                f"rl_all_global expects action dim {self.n_uavs}, got {self.n_links}."
            )

        obs_dim = int(obs_shape[0])
        if obs_dim <= self.n_uavs:
            raise ValueError("rl_all_global observation dim must include global tokens plus a UAV query.")

        self.query_dim = self.n_uavs
        self.token_obs_dim = obs_dim - self.query_dim
        self.n_global_tokens = self.n_uavs * self.n_links
        if self.token_obs_dim % self.n_global_tokens != 0:
            raise ValueError(
                f"rl_all_global token dim {self.token_obs_dim} is not divisible by {self.n_global_tokens} global tokens."
            )
        self.link_feature_dim = self.token_obs_dim // self.n_global_tokens

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(self.link_feature_dim)

        self.encoder = MLPLayer(
            self.link_feature_dim,
            self.hidden_size,
            args.actor_layer_N,
            self._use_orthogonal,
            args.use_ReLU,
        )

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        hidden_gain = nn.init.calculate_gain(["tanh", "relu"][args.use_ReLU])

        def init_hidden_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=hidden_gain)

        def init_output_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=self._gain)

        self.source_pos_embedding = nn.Parameter(
            torch.zeros(1, self.n_uavs, 1, self.hidden_size)
        )
        self.partner_pos_embedding = nn.Parameter(
            torch.zeros(1, 1, self.n_links, self.hidden_size)
        )
        nn.init.normal_(self.source_pos_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.partner_pos_embedding, mean=0.0, std=0.02)

        self.global_blocks = nn.ModuleList(
            [
                _TokenSelfAttentionBlock(
                    self.hidden_size,
                    self.n_global_heads,
                    self.global_ffn_mult,
                    self.global_dropout,
                    self._use_orthogonal,
                    args.use_ReLU,
                )
                for _ in range(self.n_global_layers)
            ]
        )

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
            scorer_dim = 2 * self.hidden_size
        else:
            scorer_dim = self.hidden_size

        self.scorer = init_output_(nn.Linear(scorer_dim, 1))
        self.to(device)

    def _encode_global_tokens(self, token_obs):
        batch_size = token_obs.shape[0]
        if self._use_feature_normalization:
            token_obs = self.feature_norm(token_obs)

        token_embed = self.encoder(
            token_obs.reshape(batch_size * self.n_global_tokens, self.link_feature_dim)
        )
        token_embed = token_embed.view(batch_size, self.n_uavs, self.n_links, self.hidden_size)
        token_embed = token_embed + self.source_pos_embedding + self.partner_pos_embedding
        global_tokens = token_embed.view(batch_size, self.n_global_tokens, self.hidden_size)

        for block in self.global_blocks:
            global_tokens = block(global_tokens)

        return global_tokens

    def _compute_logits(self, obs, rnn_states, masks, available_actions=None):
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        batch_size = obs.shape[0]
        token_obs_flat = obs[:, :self.token_obs_dim]
        query_obs = obs[:, self.token_obs_dim:]
        unique_token_obs_flat, inverse_idx = torch.unique(
            token_obs_flat,
            dim=0,
            return_inverse=True,
        )
        unique_token_obs = unique_token_obs_flat.view(
            unique_token_obs_flat.shape[0],
            self.n_uavs,
            self.n_links,
            self.link_feature_dim,
        )
        unique_global_tokens = self._encode_global_tokens(unique_token_obs)
        unique_global_tokens = unique_global_tokens.view(
            unique_token_obs_flat.shape[0],
            self.n_uavs,
            self.n_links,
            self.hidden_size,
        )

        query_uav_idx = torch.argmax(query_obs, dim=-1)
        source_token_rows = unique_global_tokens.view(
            unique_token_obs_flat.shape[0] * self.n_uavs,
            self.n_links,
            self.hidden_size,
        )
        query_row_idx = inverse_idx * self.n_uavs + query_uav_idx
        query_tokens = source_token_rows[query_row_idx]

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            pooled = unique_global_tokens.view(
                unique_token_obs_flat.shape[0],
                self.n_global_tokens,
                self.hidden_size,
            ).mean(dim=1)
            pooled = pooled[inverse_idx]
            context, rnn_states = self.rnn(pooled, rnn_states, masks)
            scorer_input = torch.cat(
                (query_tokens, context.unsqueeze(1).expand(-1, self.n_links, -1)),
                dim=-1,
            )
        else:
            scorer_input = query_tokens

        logits = self.scorer(scorer_input).squeeze(-1)
        if available_actions is not None:
            logits = logits.masked_fill(available_actions == 0, -1.0e10)
        return logits, rnn_states

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        logits, rnn_states = self._compute_logits(obs, rnn_states, masks, available_actions)
        action_logits = FixedCategorical(logits=logits)
        actions = action_logits.mode() if deterministic else action_logits.sample()
        action_log_probs = action_logits.log_probs(actions)
        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        logits, _ = self._compute_logits(obs, rnn_states, masks, available_actions)
        action = check(action).to(**self.tpdv)
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        action_logits = FixedCategorical(logits=logits)
        action_log_probs = action_logits.log_probs(action)
        if active_masks is not None:
            dist_entropy = (action_logits.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
        else:
            dist_entropy = action_logits.entropy().mean()
        return action_log_probs, dist_entropy


class FeatureTokenLinkScorerActor(nn.Module):
    """Transformer scorer that treats each scalar link feature as one token."""

    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(FeatureTokenLinkScorerActor, self).__init__()
        self.hidden_size = args.hidden_size
        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_feature_normalization = args.use_feature_normalization
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self.n_feature_heads = int(getattr(args, "link_feature_heads", 1))
        self.n_feature_layers = int(getattr(args, "link_feature_layers", 1))
        self.feature_ffn_mult = int(getattr(args, "link_feature_ffn_mult", 1))
        self.feature_dropout = float(getattr(args, "link_feature_dropout", 0.0))
        self.tpdv = dict(dtype=torch.float32, device=device)

        if self.n_feature_heads <= 0:
            raise ValueError("--link_feature_heads must be >= 1.")
        if self.n_feature_layers <= 0:
            raise ValueError("--link_feature_layers must be >= 1.")
        if self.feature_ffn_mult <= 0:
            raise ValueError("--link_feature_ffn_mult must be >= 1.")

        obs_shape = get_shape_from_obs_space(obs_space)
        if len(obs_shape) != 1:
            raise ValueError("FeatureTokenLinkScorerActor expects a flat Box observation space.")

        self.n_links = int(action_space.n)
        obs_dim = int(obs_shape[0])
        if obs_dim % self.n_links != 0:
            raise ValueError(
                f"rl_all_featureattn observation dim {obs_dim} is not divisible by number of links {self.n_links}."
            )
        self.link_feature_dim = obs_dim // self.n_links

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(self.link_feature_dim)

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        hidden_gain = nn.init.calculate_gain(["tanh", "relu"][args.use_ReLU])

        def init_hidden_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=hidden_gain)

        def init_output_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=self._gain)

        self.value_encoder = nn.Sequential(
            init_hidden_(nn.Linear(1, self.hidden_size)),
            nn.LayerNorm(self.hidden_size),
        )
        self.feature_pos_embedding = nn.Parameter(
            torch.zeros(1, self.link_feature_dim + 1, self.hidden_size)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        nn.init.normal_(self.feature_pos_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

        self.feature_blocks = nn.ModuleList(
            [
                _TokenSelfAttentionBlock(
                    self.hidden_size,
                    self.n_feature_heads,
                    self.feature_ffn_mult,
                    self.feature_dropout,
                    self._use_orthogonal,
                    args.use_ReLU,
                )
                for _ in range(self.n_feature_layers)
            ]
        )

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
            scorer_dim = 2 * self.hidden_size
        else:
            scorer_dim = self.hidden_size

        self.scorer = init_output_(nn.Linear(scorer_dim, 1))
        self.to(device)

    def _encode_links(self, obs):
        batch_size = obs.shape[0]
        link_obs = obs.view(batch_size, self.n_links, self.link_feature_dim)
        if self._use_feature_normalization:
            link_obs = self.feature_norm(link_obs)

        feature_tokens = self.value_encoder(
            link_obs.reshape(batch_size * self.n_links * self.link_feature_dim, 1)
        )
        feature_tokens = feature_tokens.view(
            batch_size * self.n_links,
            self.link_feature_dim,
            self.hidden_size,
        )

        cls_tokens = self.cls_token.expand(batch_size * self.n_links, -1, -1)
        token_sequence = torch.cat((cls_tokens, feature_tokens), dim=1)
        token_sequence = token_sequence + self.feature_pos_embedding

        for block in self.feature_blocks:
            token_sequence = block(token_sequence)

        return token_sequence[:, 0, :].view(batch_size, self.n_links, self.hidden_size)

    def _compute_logits(self, obs, rnn_states, masks, available_actions=None):
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        link_embed = self._encode_links(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            pooled = link_embed.mean(dim=1)
            context, rnn_states = self.rnn(pooled, rnn_states, masks)
            context = context.unsqueeze(1).expand(-1, self.n_links, -1)
            scorer_input = torch.cat((link_embed, context), dim=-1)
        else:
            scorer_input = link_embed

        logits = self.scorer(scorer_input).squeeze(-1)
        if available_actions is not None:
            logits = logits.masked_fill(available_actions == 0, -1.0e10)
        return logits, rnn_states

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        logits, rnn_states = self._compute_logits(obs, rnn_states, masks, available_actions)
        action_logits = FixedCategorical(logits=logits)
        actions = action_logits.mode() if deterministic else action_logits.sample()
        action_log_probs = action_logits.log_probs(actions)
        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        logits, _ = self._compute_logits(obs, rnn_states, masks, available_actions)
        action = check(action).to(**self.tpdv)
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        action_logits = FixedCategorical(logits=logits)
        action_log_probs = action_logits.log_probs(action)
        if active_masks is not None:
            dist_entropy = (action_logits.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
        else:
            dist_entropy = action_logits.entropy().mean()
        return action_log_probs, dist_entropy


class TemporalLinkScorerActor(nn.Module):
    """Temporal transformer scorer over a short history of link observations."""

    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(TemporalLinkScorerActor, self).__init__()
        self.hidden_size = args.hidden_size
        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_feature_normalization = args.use_feature_normalization
        self._use_policy_active_masks = args.use_policy_active_masks
        self.link_temporal_history_len = int(getattr(args, "link_temporal_history_len", 4))
        self.link_temporal_heads = int(getattr(args, "link_temporal_heads", 4))
        self.link_temporal_layers = int(getattr(args, "link_temporal_layers", 1))
        self.link_temporal_ffn_mult = int(getattr(args, "link_temporal_ffn_mult", 2))
        self.link_temporal_dropout = float(getattr(args, "link_temporal_dropout", 0.0))
        self.tpdv = dict(dtype=torch.float32, device=device)

        if self.link_temporal_history_len <= 0:
            raise ValueError("--link_temporal_history_len must be >= 1.")
        if self.link_temporal_heads <= 0:
            raise ValueError("--link_temporal_heads must be >= 1.")
        if self.link_temporal_layers <= 0:
            raise ValueError("--link_temporal_layers must be >= 1.")
        if self.link_temporal_ffn_mult <= 0:
            raise ValueError("--link_temporal_ffn_mult must be >= 1.")

        obs_shape = get_shape_from_obs_space(obs_space)
        if len(obs_shape) != 1:
            raise ValueError("TemporalLinkScorerActor expects a flat Box observation space.")

        self.n_links = int(action_space.n)
        obs_dim = int(obs_shape[0])
        if obs_dim % self.link_temporal_history_len != 0:
            raise ValueError(
                f"rl_all_temporal observation dim {obs_dim} is not divisible by history length {self.link_temporal_history_len}."
            )
        self.link_obs_single_step_dim = obs_dim // self.link_temporal_history_len
        if self.link_obs_single_step_dim % self.n_links != 0:
            raise ValueError(
                f"rl_all_temporal single-step observation dim {self.link_obs_single_step_dim} is not divisible by number of links {self.n_links}."
            )
        self.link_feature_dim = self.link_obs_single_step_dim // self.n_links

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(self.link_feature_dim)

        self.encoder = MLPLayer(
            self.link_feature_dim,
            self.hidden_size,
            args.actor_layer_N,
            self._use_orthogonal,
            args.use_ReLU,
        )

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        hidden_gain = nn.init.calculate_gain(["tanh", "relu"][args.use_ReLU])

        def init_hidden_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=hidden_gain)

        def init_output_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=self._gain)

        self.temporal_pos_embedding = nn.Parameter(
            torch.zeros(1, self.link_temporal_history_len, self.hidden_size)
        )
        nn.init.normal_(self.temporal_pos_embedding, mean=0.0, std=0.02)
        self.temporal_blocks = nn.ModuleList(
            [
                _TokenSelfAttentionBlock(
                    self.hidden_size,
                    self.link_temporal_heads,
                    self.link_temporal_ffn_mult,
                    self.link_temporal_dropout,
                    self._use_orthogonal,
                    args.use_ReLU,
                )
                for _ in range(self.link_temporal_layers)
            ]
        )
        self.scorer = init_output_(nn.Linear(self.hidden_size, 1))
        self.to(device)

    def _compute_logits(self, obs, rnn_states, masks, available_actions=None):
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        _ = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        batch_size = obs.shape[0]
        link_obs = obs.view(
            batch_size,
            self.link_temporal_history_len,
            self.n_links,
            self.link_feature_dim,
        )
        if self._use_feature_normalization:
            link_obs = self.feature_norm(link_obs)

        link_embed = self.encoder(
            link_obs.reshape(batch_size * self.link_temporal_history_len * self.n_links, self.link_feature_dim)
        )
        link_embed = link_embed.view(
            batch_size,
            self.link_temporal_history_len,
            self.n_links,
            self.hidden_size,
        )
        link_embed = link_embed.permute(0, 2, 1, 3).reshape(
            batch_size * self.n_links,
            self.link_temporal_history_len,
            self.hidden_size,
        )
        link_embed = link_embed + self.temporal_pos_embedding

        for block in self.temporal_blocks:
            link_embed = block(link_embed)

        temporal_link_embed = link_embed[:, -1, :].view(batch_size, self.n_links, self.hidden_size)
        logits = self.scorer(temporal_link_embed).squeeze(-1)

        if available_actions is not None:
            logits = logits.masked_fill(available_actions == 0, -1.0e10)
        return logits, rnn_states

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        logits, rnn_states = self._compute_logits(obs, rnn_states, masks, available_actions)
        action_logits = FixedCategorical(logits=logits)
        actions = action_logits.mode() if deterministic else action_logits.sample()
        action_log_probs = action_logits.log_probs(actions)
        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        logits, _ = self._compute_logits(obs, rnn_states, masks, available_actions)
        action = check(action).to(**self.tpdv)
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        action_logits = FixedCategorical(logits=logits)
        action_log_probs = action_logits.log_probs(action)
        if active_masks is not None:
            dist_entropy = (action_logits.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
        else:
            dist_entropy = action_logits.entropy().mean()
        return action_log_probs, dist_entropy


class TransformerAllocatorActor(nn.Module):
    """UAV-token self-attention actor for Dirichlet resource allocation."""

    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(TransformerAllocatorActor, self).__init__()
        self.hidden_size = args.hidden_size
        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_feature_normalization = args.use_feature_normalization
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self.n_uavs = int(getattr(args, "num_agents", 0))
        self.n_heads = int(getattr(args, "allocator_transformer_heads", 1))
        self.n_layers = int(getattr(args, "allocator_transformer_layers", 1))
        self.ffn_mult = int(getattr(args, "allocator_transformer_ffn_mult", 1))
        self.dropout = float(getattr(args, "allocator_transformer_dropout", 0.0))
        self.tpdv = dict(dtype=torch.float32, device=device)

        if self.n_uavs <= 0:
            raise ValueError("--num_agents must be >= 1 for transformer allocator.")
        if self.n_heads <= 0:
            raise ValueError("--allocator_transformer_heads must be >= 1.")
        if self.n_layers <= 0:
            raise ValueError("--allocator_transformer_layers must be >= 1.")
        if self.ffn_mult <= 0:
            raise ValueError("--allocator_transformer_ffn_mult must be >= 1.")

        obs_shape = get_shape_from_obs_space(obs_space)
        if len(obs_shape) != 1:
            raise ValueError("TransformerAllocatorActor expects a flat Box observation space.")

        obs_dim = int(obs_shape[0])
        if obs_dim % self.n_uavs != 0:
            raise ValueError(
                f"Transformer allocator observation dim {obs_dim} is not divisible by number of UAVs {self.n_uavs}."
            )
        self.uav_feature_dim = obs_dim // self.n_uavs

        if action_space.__class__.__name__ != "Box":
            raise ValueError("TransformerAllocatorActor expects a Box action space for Dirichlet allocation.")
        action_dim = int(action_space.shape[0])
        if action_dim != self.n_uavs:
            raise ValueError(
                f"Transformer allocator action dim {action_dim} must match number of UAVs {self.n_uavs}."
            )

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(self.uav_feature_dim)

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        hidden_gain = nn.init.calculate_gain(["tanh", "relu"][args.use_ReLU])
        active_func = [nn.Tanh(), nn.ReLU()][args.use_ReLU]

        def init_hidden_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=hidden_gain)

        self.token_encoder = nn.Sequential(
            init_hidden_(nn.Linear(self.uav_feature_dim, self.hidden_size)),
            active_func,
            nn.LayerNorm(self.hidden_size),
        )
        self.transformer_blocks = nn.ModuleList(
            [
                _TokenSelfAttentionBlock(
                    self.hidden_size,
                    self.n_heads,
                    self.ffn_mult,
                    self.dropout,
                    self._use_orthogonal,
                    args.use_ReLU,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.output_encoder = nn.Sequential(
            init_hidden_(nn.Linear(self.hidden_size * self.n_uavs, self.hidden_size)),
            active_func,
            nn.LayerNorm(self.hidden_size),
        )
        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)
        self.act = ACTLayer(
            action_space,
            self.hidden_size,
            self._use_orthogonal,
            self._gain,
            args,
        )
        self.to(device)

    def _actor_features(self, obs):
        obs = check(obs).to(**self.tpdv)
        batch_size = obs.shape[0]
        uav_obs = obs.view(batch_size, self.n_uavs, self.uav_feature_dim)
        if self._use_feature_normalization:
            uav_obs = self.feature_norm(uav_obs)

        uav_embed = self.token_encoder(uav_obs.reshape(batch_size * self.n_uavs, self.uav_feature_dim))
        uav_embed = uav_embed.view(batch_size, self.n_uavs, self.hidden_size)
        for block in self.transformer_blocks:
            uav_embed = block(uav_embed)
        return self.output_encoder(uav_embed.reshape(batch_size, self.n_uavs * self.hidden_size))

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        rnn_states = check(rnn_states).to(**self.tpdv)
        _ = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)
        actor_features = self._actor_features(obs)
        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)
        actions, action_log_probs = self.act(actor_features, available_actions, deterministic)
        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        _ = check(rnn_states).to(**self.tpdv)
        _ = check(masks).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        actor_features = self._actor_features(obs)
        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, _ = self.rnn(actor_features, rnn_states, masks)
        return self.act.evaluate_actions(actor_features, action, available_actions, active_masks)


class R_Actor(nn.Module):
    """
    Actor network class for MAPPO. Outputs actions given observations.
    :param args: (argparse.Namespace) arguments containing relevant model information.
    :param obs_space: (gym.Space) observation space.
    :param action_space: (gym.Space) action space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(R_Actor, self).__init__()
        self.hidden_size = args.hidden_size

        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self.tpdv = dict(dtype=torch.float32, device=device)
        self._use_all_link_scorer = (
            getattr(args, "agent_role", "") == "link"
            and getattr(args, "link_selection_mode", "") in ("rl_all", "rl_all_crossattn", "rl_all_temporal", "rl_all_featureattn", "rl_all_global")
        )
        self._use_transformer_allocator = (
            getattr(args, "agent_role", "") == "allocator"
            and getattr(args, "time_allocation_mode", "") == "dirichlet"
            and getattr(args, "allocator_actor_arch", "mlp") == "transformer"
        )

        if self._use_all_link_scorer:
            if getattr(args, "link_selection_mode", "") == "rl_all_crossattn":
                self.link_actor = CrossAttentionLinkScorerActor(args, obs_space, action_space, device=device)
            elif getattr(args, "link_selection_mode", "") == "rl_all_temporal":
                self.link_actor = TemporalLinkScorerActor(args, obs_space, action_space, device=device)
            elif getattr(args, "link_selection_mode", "") == "rl_all_featureattn":
                self.link_actor = FeatureTokenLinkScorerActor(args, obs_space, action_space, device=device)
            elif getattr(args, "link_selection_mode", "") == "rl_all_global":
                self.link_actor = GlobalLinkScorerActor(args, obs_space, action_space, device=device)
            else:
                self.link_actor = AllLinkScorerActor(args, obs_space, action_space, device=device)
            self.to(device)
            self.algo = args.algorithm_name
            if isinstance(action_space, gym.spaces.MultiDiscrete):
                self.multi_discrete = True
                self.nvec = torch.tensor(action_space.nvec, dtype=torch.long)
                self.action_dim = int(self.nvec.sum())
            else:
                self.multi_discrete = False
            return

        if self._use_transformer_allocator:
            self.allocator_actor = TransformerAllocatorActor(args, obs_space, action_space, device=device)
            self.to(device)
            self.algo = args.algorithm_name
            if isinstance(action_space, gym.spaces.MultiDiscrete):
                self.multi_discrete = True
                self.nvec = torch.tensor(action_space.nvec, dtype=torch.long)
                self.action_dim = int(self.nvec.sum())
            else:
                self.multi_discrete = False
            return

        obs_shape = get_shape_from_obs_space(obs_space)
        base = CNNBase if len(obs_shape) == 3 else MLPBase
        actor_args = deepcopy(args)
        actor_args.layer_N = args.actor_layer_N
        self.base = base(actor_args, obs_shape)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain, args)

        self.to(device)
        self.algo = args.algorithm_name

        if isinstance(action_space, gym.spaces.MultiDiscrete):
            self.multi_discrete = True
            self.nvec = torch.tensor(action_space.nvec, dtype=torch.long)
            self.action_dim = int(self.nvec.sum())
        else:
            self.multi_discrete = False

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        """
        Compute actions from the given inputs.
        :param obs: (np.ndarray / torch.Tensor) observation inputs into network.
        :param rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (np.ndarray / torch.Tensor) mask tensor denoting if hidden states should be reinitialized to zeros.
        :param available_actions: (np.ndarray / torch.Tensor) denotes which actions are available to agent
                                                              (if None, all actions available)
        :param deterministic: (bool) whether to sample from action distribution or return the mode.

        :return actions: (torch.Tensor) actions to take.
        :return action_log_probs: (torch.Tensor) log probabilities of taken actions.
        :return rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)
        if self._use_all_link_scorer:
            return self.link_actor(obs, rnn_states, masks, available_actions, deterministic)
        if self._use_transformer_allocator:
            return self.allocator_actor(obs, rnn_states, masks, available_actions, deterministic)
        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        actions, action_log_probs = self.act(actor_features, available_actions, deterministic)

        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        """
        Compute log probability and entropy of given actions.
        :param obs: (torch.Tensor) observation inputs into network.
        :param action: (torch.Tensor) actions whose entropy and log probability to evaluate.
        :param rnn_states: (torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (torch.Tensor) mask tensor denoting if hidden states should be reinitialized to zeros.
        :param available_actions: (torch.Tensor) denotes which actions are available to agent
                                                              (if None, all actions available)
        :param active_masks: (torch.Tensor) denotes whether an agent is active or dead.

        :return action_log_probs: (torch.Tensor) log probabilities of the input actions.
        :return dist_entropy: (torch.Tensor) action distribution entropy for the given inputs.
        """
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)
        if self._use_all_link_scorer:
            return self.link_actor.evaluate_actions(obs, rnn_states, action, masks, available_actions, active_masks)
        if self._use_transformer_allocator:
            return self.allocator_actor.evaluate_actions(obs, rnn_states, action, masks, available_actions, active_masks)

        actor_features = self.base(obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        if self.algo == "hatrpo":
            action_log_probs, dist_entropy ,action_mu, action_std, all_probs= self.act.evaluate_actions_trpo(actor_features,
                                                                    action, available_actions,
                                                                    active_masks=
                                                                    active_masks if self._use_policy_active_masks
                                                                    else None)

            return action_log_probs, dist_entropy, action_mu, action_std, all_probs
        else:
            action_log_probs, dist_entropy = self.act.evaluate_actions(actor_features,
                                                                    action, available_actions,
                                                                    active_masks=
                                                                    active_masks if self._use_policy_active_masks
                                                                    else None)

        return action_log_probs, dist_entropy


class R_Critic(nn.Module):
    """
    Critic network class for MAPPO. Outputs value function predictions given centralized input (MAPPO) or
                            local observations (IPPO).
    :param args: (argparse.Namespace) arguments containing relevant model information.
    :param cent_obs_space: (gym.Space) (centralized) observation space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self, args, cent_obs_space, device=torch.device("cpu")):
        super(R_Critic, self).__init__()
        self.hidden_size = args.hidden_size
        self._use_orthogonal = args.use_orthogonal
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self._use_popart = args.use_popart
        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)
        base = CNNBase if len(cent_obs_shape) == 3 else MLPBase
        critic_args = deepcopy(args)
        critic_args.layer_N = args.critic_layer_N
        self.base = base(critic_args, cent_obs_shape)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_popart:
            self.v_out = init_(PopArt(self.hidden_size, 1, device=device))
        else:
            self.v_out = init_(nn.Linear(self.hidden_size, 1))

        self.to(device)

    def forward(self, cent_obs, rnn_states, masks):
        """
        Compute actions from the given inputs.
        :param cent_obs: (np.ndarray / torch.Tensor) observation inputs into network.
        :param rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (np.ndarray / torch.Tensor) mask tensor denoting if RNN states should be reinitialized to zeros.

        :return values: (torch.Tensor) value function predictions.
        :return rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        critic_features = self.base(cent_obs)
        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks)
        values = self.v_out(critic_features)

        return values, rnn_states
