"""Step 2: small JEPA-style latent next-state predictor conditioned on retrieved memories."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from worldmodel.memory import build, cli_config


def mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(),
                         nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_out))


class WorldModel(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, latent_dim: int, hidden: int,
                 hazard_head: bool = False):
        super().__init__()
        self.dims = dict(state_dim=state_dim, action_dim=action_dim,
                         latent_dim=latent_dim, hidden=hidden, hazard_head=hazard_head)
        self.register_buffer("s_mean", torch.zeros(state_dim))
        self.register_buffer("s_std", torch.ones(state_dim))
        self.encoder = mlp(state_dim, hidden, latent_dim)
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        # attention over memory transitions: key = (s, a), value = (s, a, s')
        self.att_q = mlp(state_dim + action_dim, hidden, hidden)
        self.att_k = mlp(state_dim + action_dim, hidden, hidden)
        self.att_v = mlp(2 * state_dim + action_dim, hidden, hidden)
        self.null_k = nn.Parameter(torch.zeros(hidden))  # the "no memory" slot
        self.null_v = nn.Parameter(torch.zeros(hidden))
        self.predictor = mlp(latent_dim + action_dim + hidden, hidden, latent_dim)
        self.decoder = mlp(latent_dim, hidden, state_dim)  # only for plots
        if hazard_head:  # D-029; built last so the other weights start unchanged
            self.hazard = nn.Linear(latent_dim, 1)

    def norm(self, s):
        return (s - self.s_mean) / self.s_std

    def forward(self, s, a, mem_s, mem_a, mem_n, mask):
        """s (B,ds), a (B,da); mem_* (B,N,.), mask (B,N) is True where a transition
        exists. N may be 0. Returns the predicted latent of the next state."""
        s = self.norm(s)
        q = self.att_q(torch.cat([s, a], -1))
        keys = self.null_k.expand(len(s), 1, -1)
        vals = self.null_v.expand(len(s), 1, -1)
        full = torch.ones(len(s), 1, dtype=torch.bool)
        if mem_s.shape[1] > 0:
            ms, mn = self.norm(mem_s), self.norm(mem_n)
            keys = torch.cat([keys, self.att_k(torch.cat([ms, mem_a], -1))], 1)
            vals = torch.cat([vals, self.att_v(torch.cat([ms, mem_a, mn], -1))], 1)
            full = torch.cat([full, mask], 1)
        logits = (keys @ q.unsqueeze(-1)).squeeze(-1) / q.shape[-1] ** 0.5
        weights = torch.softmax(logits.masked_fill(~full, -1e9), 1)
        context = (weights.unsqueeze(-1) * vals).sum(1)
        return self.predictor(torch.cat([self.encoder(s), a, context], -1))

    @torch.no_grad()
    def target(self, s_next):
        return self.target_encoder(self.norm(s_next))

    @torch.no_grad()
    def decode(self, z):
        return self.decoder(z) * self.s_std + self.s_mean


def memory_tensors(memories):
    """List of Memory -> (states, actions, next_states), each (len(list), W, dim)."""
    states = torch.from_numpy(np.stack([m.window_states for m in memories]).astype(np.float32))
    actions = torch.from_numpy(np.stack([m.window_actions for m in memories]).astype(np.float32))
    return states[:, :-1], actions, states[:, 1:]


def train_world_model(bundle, verbose: bool = False) -> WorldModel:
    """Trained on the `train` episodes only. Regime labels are never read."""
    from worldmodel.memory import cut_memories
    cfg, c = bundle.cfg, bundle.cfg["predictor"]
    torch.manual_seed(bundle.seed)
    rng = np.random.default_rng([bundle.seed, 24])
    episodes = bundle.splits["train"]
    W = cfg["memory"]["window"]
    windows = cut_memories(episodes, bundle.embedder, W, 1)
    w_s, w_a, w_n = memory_tensors(windows)
    w_episode = np.array([m.episode_id for m in windows])
    w_start = np.array([m.t_start for m in windows])

    s = torch.from_numpy(np.concatenate([e.states[:-1] for e in episodes]).astype(np.float32))
    a = torch.from_numpy(np.concatenate([e.actions for e in episodes]).astype(np.float32))
    n = torch.from_numpy(np.concatenate([e.states[1:] for e in episodes]).astype(np.float32))
    ep = np.concatenate([np.full(e.length, e.episode_id) for e in episodes])
    t = np.concatenate([np.arange(e.length) for e in episodes])
    # windows from drives that happened around the same time (no regime labels needed)
    near = {i: np.flatnonzero(np.abs(w_episode - i) <= c["nearby_radius"]) for i in np.unique(ep)}
    width = max(len(v) for v in near.values())
    table = {i: np.resize(v if len(v) else np.arange(len(windows)), max(width, 1))
             for i, v in near.items()}
    near_table = np.stack([table[i] for i in ep])

    h_weight, h_col = c.get("hazard_weight", 0.0), c.get("hazard_column", 3)
    model = WorldModel(s.shape[1], a.shape[1], c["latent_dim"], c["hidden"], h_weight > 0)
    model.s_mean.copy_(s.mean(0))
    model.s_std.copy_(s.std(0) + 1e-3)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=c["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["steps"])
    B, K = c["batch"], c["max_context"]

    for step in range(c["steps"]):
        i = rng.integers(0, len(s), B)
        nearby = near_table[i[:, None], rng.integers(0, near_table.shape[1], (B, K))]
        anywhere = rng.integers(0, len(windows), (B, K))
        pick = np.where(rng.random((B, K)) < c["p_nearby"], nearby, anywhere)
        use = np.arange(K)[None, :] < rng.integers(0, K + 1, (B, 1))  # 0 = empty context
        # never show the window that contains the answer
        leak = (w_episode[pick] == ep[i][:, None]) & (w_start[pick] <= t[i][:, None]) \
            & (t[i][:, None] < w_start[pick] + W)
        mask = torch.from_numpy(use & ~leak).repeat_interleave(W, dim=1)
        p = torch.from_numpy(pick)
        mem = [x[p].flatten(1, 2) for x in (w_s, w_a, w_n)]

        z_hat = model(s[i], a[i], *mem, mask)
        z_now = model.encoder(model.norm(s[i]))
        pred_loss = ((z_hat - model.target(n[i])) ** 2).mean()
        var_loss = torch.relu(1 - z_now.std(0)).mean()  # stops the latent collapsing
        dec_loss = ((model.decoder(z_now.detach()) - model.norm(s[i])) ** 2).mean()
        loss = pred_loss + c["var_weight"] * var_loss + dec_loss
        if h_weight > 0:  # make the latent say whether the cell is hazardous (D-029)
            logits = torch.cat([model.hazard(z_hat), model.hazard(z_now)])[:, 0]
            flags = torch.cat([n[i][:, h_col], s[i][:, h_col]])
            loss = loss + h_weight * nn.functional.binary_cross_entropy_with_logits(logits, flags)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            for tp, op in zip(model.target_encoder.parameters(), model.encoder.parameters()):
                tp.mul_(c["ema"]).add_(op, alpha=1 - c["ema"])
        if verbose and (step % 500 == 0 or step == c["steps"] - 1):
            print(f"step {step:5d} pred={pred_loss.item():.4f} var={var_loss.item():.4f} "
                  f"dec={dec_loss.item():.4f}")
    return model.eval()


def _cache_key(bundle) -> str:
    # the source of this file is part of the key, so a changed model
    # definition cannot silently reuse an old checkpoint (review of PR #14)
    h = hashlib.sha1(json.dumps([bundle.seed, bundle.cfg["predictor"], bundle.cfg["memory"],
                                 bundle.cfg["split"]], sort_keys=True).encode())
    h.update(Path(__file__).read_bytes())
    for e in bundle.splits["train"]:
        h.update(np.int64(e.episode_id).tobytes() + e.states.tobytes() + e.actions.tobytes())
    return h.hexdigest()[:16]


def get_model(bundle, verbose: bool = False) -> WorldModel:
    """The bundle's trained model: from memory, else from the disk cache, else trained now."""
    if bundle.model is None:
        path = os.path.join(bundle.cfg["cache_dir"], _cache_key(bundle) + ".pt")
        if os.path.exists(path):
            blob = torch.load(path, map_location="cpu", weights_only=True)
            model = WorldModel(**blob["dims"])
            model.load_state_dict(blob["state"])
        else:
            with torch.enable_grad():  # the first caller may be inside no_grad
                model = train_world_model(bundle, verbose)
            os.makedirs(bundle.cfg["cache_dir"], exist_ok=True)
            torch.save({"dims": model.dims, "state": model.state_dict()}, path)
        bundle.model = model.eval()
    return bundle.model


def main() -> None:
    torch.set_num_threads(2)
    bundle = build(cli_config())
    get_model(bundle, verbose=True)
    print(f"model ready (cached in {bundle.cfg['cache_dir']})")


if __name__ == "__main__":
    main()
