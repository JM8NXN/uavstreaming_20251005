import torch
from torch.distributions import Categorical, Normal
from torch.nn import functional as F


def discrete_autoregreesive_act(decoder, obs_rep, obs, batch_size, n_agent, action_dim, tpdv,
                                available_actions=None, deterministic=False):
    shifted_action = torch.zeros((batch_size, n_agent, action_dim + 1)).to(**tpdv)
    shifted_action[:, 0, 0] = 1
    output_action = torch.zeros((batch_size, n_agent, 1), dtype=torch.long)
    output_action_log = torch.zeros_like(output_action, dtype=torch.float32)

    for i in range(n_agent):
        logit = decoder(shifted_action, obs_rep, obs)[:, i, :]
        if available_actions is not None:
            logit[available_actions[:, i, :] == 0] = -1e10

        distri = Categorical(logits=logit)
        action = distri.probs.argmax(dim=-1) if deterministic else distri.sample()
        action_log = distri.log_prob(action)

        output_action[:, i, :] = action.unsqueeze(-1)
        output_action_log[:, i, :] = action_log.unsqueeze(-1)
        if i + 1 < n_agent:
            shifted_action[:, i + 1, 1:] = F.one_hot(action, num_classes=action_dim)
    return output_action, output_action_log


def discrete_parallel_act(decoder, obs_rep, obs, action, batch_size, n_agent, action_dim, tpdv,
                          available_actions=None, multi_branch=False, act_nvec=None):
    if not multi_branch:
        one_hot_action = F.one_hot(action.squeeze(-1), num_classes=action_dim)  # (batch, n_agent, action_dim)
        shifted_action = torch.zeros((batch_size, n_agent, action_dim + 1)).to(**tpdv)
        shifted_action[:, 0, 0] = 1
        shifted_action[:, 1:, 1:] = one_hot_action[:, :-1, :]
        logit = decoder(shifted_action, obs_rep, obs)
        if available_actions is not None:
            logit[available_actions == 0] = -1e10

        distri = Categorical(logits=logit)
        action_log = distri.log_prob(action.squeeze(-1)).unsqueeze(-1)
        entropy = distri.entropy().unsqueeze(-1)
        return action_log, entropy
    else:
        act_nvec = list(map(int, act_nvec))            # ★ ndarray → list[int]
        logits   = decoder(None, obs_rep, obs)
        split_logits = torch.split(logits, act_nvec, dim=-1)
        log_pis, ents = [], []

        for idx, br_logits in enumerate(split_logits):
            dist = Categorical(logits=br_logits)
            act  = action[..., idx]                                    # (B,Na)

            if available_actions is not None:
                start = sum(act_nvec[:idx])
                end   = start + act_nvec[idx]
                br_mask = available_actions[..., start:end] 
                br_logits = br_logits.masked_fill(br_mask == 0, -1e10)
                dist = Categorical(logits=br_logits)

            log_pis.append(dist.log_prob(act))                         # (B,Na)
            ents.append(dist.entropy())                                # (B,Na)

        action_log = torch.stack(log_pis, dim=-1)        # (B,Na,act_num)
        entropy    = torch.stack(ents, dim=-1)           # (B,Na,act_num)
        return action_log, entropy        


def continuous_autoregreesive_act(decoder, obs_rep, obs, batch_size, n_agent, action_dim, tpdv,
                                  deterministic=False):
    shifted_action = torch.zeros((batch_size, n_agent, action_dim)).to(**tpdv)
    output_action = torch.zeros((batch_size, n_agent, action_dim), dtype=torch.float32)
    output_action_log = torch.zeros_like(output_action, dtype=torch.float32)

    for i in range(n_agent):
        act_mean = decoder(shifted_action, obs_rep, obs)[:, i, :]
        action_std = torch.sigmoid(decoder.log_std) * 0.5

        # log_std = torch.zeros_like(act_mean).to(**tpdv) + decoder.log_std
        # distri = Normal(act_mean, log_std.exp())
        distri = Normal(act_mean, action_std)
        action = act_mean if deterministic else distri.sample()
        action_log = distri.log_prob(action)

        output_action[:, i, :] = action
        output_action_log[:, i, :] = action_log
        if i + 1 < n_agent:
            shifted_action[:, i + 1, :] = action

        # print("act_mean: ", act_mean)
        # print("action: ", action)

    return output_action, output_action_log


def continuous_parallel_act(decoder, obs_rep, obs, action, batch_size, n_agent, action_dim, tpdv):
    shifted_action = torch.zeros((batch_size, n_agent, action_dim)).to(**tpdv)
    shifted_action[:, 1:, :] = action[:, :-1, :]

    act_mean = decoder(shifted_action, obs_rep, obs)
    action_std = torch.sigmoid(decoder.log_std) * 0.5
    distri = Normal(act_mean, action_std)

    # log_std = torch.zeros_like(act_mean).to(**tpdv) + decoder.log_std
    # distri = Normal(act_mean, log_std.exp())

    action_log = distri.log_prob(action)
    entropy = distri.entropy()
    return action_log, entropy


def multi_discrete_autoregreesive_act(decoder, obs_rep, obs, batch_size, n_agent,
                                      act_nvec, tpdv, available_actions=None,
                                      deterministic=False):
    act_nvec = list(map(int, act_nvec))
    logits    = decoder(None, obs_rep, obs)
    split_logits = torch.split(logits, act_nvec, dim=-1)

    actions, log_probs = [], []
    for idx, br_logits in enumerate(split_logits):
        if available_actions is not None:
            start, end = sum(act_nvec[:idx]), sum(act_nvec[:idx + 1])
            br_mask = available_actions[..., start:end]
            br_logits = br_logits.masked_fill(br_mask == 0, -1e10)

        dist  = Categorical(logits=br_logits)
        act   = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        lprob = dist.log_prob(act)

        actions.append(act)          # (B,Na)
        log_probs.append(lprob)      # (B,Na)

    output_action      = torch.stack(actions, dim=-1).long()           # (B,Na,act_num)
    output_action_log  = torch.stack(log_probs, dim=-1)                        # (B,Na,act_num)
    return output_action, output_action_log