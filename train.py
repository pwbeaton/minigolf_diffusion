"""train.py - train a tiny DDPM diffusion policy on data.csv.

What goes in:  data.csv  (rows of: ball_x, ball_y, vx, vy, sunk)
What comes out: model.pt (the trained network weights + the noise schedule)

State  s = (ball_x, ball_y)  normalized to [-1, 1] x [-1, 1].
Action a = (vx, vy)          in [-1, 1] x [-1, 1].

The model is a small MLP that predicts the noise that was added to a clean
action, given the noisy action, the diffusion timestep, and the state.
This is the standard DDPM training objective (Ho et al. 2020).

Usage:
    python train.py
"""

import csv
import math
import os

import torch
import torch.nn as nn


HERE      = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "data.csv")
CKPT_PATH = os.path.join(HERE, "model.pt")

T          = 50      # number of diffusion timesteps
N_STEPS    = 2000    # how many mini-batch updates to run
BATCH      = 64
LR         = 3e-4
HIDDEN     = 128     # MLP width
TIME_EMB   = 16      # dim of the sinusoidal time embedding


def load_data(path):
    """Read data.csv into two tensors: states (N, 2) and actions (N, 2)."""
    states, actions = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            states.append([float(row["ball_x"]), float(row["ball_y"])])
            actions.append([float(row["vx"]),    float(row["vy"])])
    if not states:
        raise SystemExit(f"no rows in {path} - run collect.py first")
    return (torch.tensor(states,  dtype=torch.float32),
            torch.tensor(actions, dtype=torch.float32))


def time_embedding(t, dim=TIME_EMB):
    """Turn the integer timestep into a `dim`-D vector of sines and cosines.
    Same trick as Transformer positional encodings (Vaswani et al. 2017).
    Why we need this: the MLP works on real numbers, and the timestep alone
    (just an int from 0..T-1) doesn't give the network enough signal to
    behave differently at different denoising steps.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) *
        torch.arange(half, device=t.device).float() / max(half - 1, 1)
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class NoiseMLP(nn.Module):
    """4-layer MLP. Input  = noisy_action(2) + time_embed(16) + state(2) = 20.
    Output = predicted noise (2).
    Total parameters: ~50k."""

    def __init__(self):
        super().__init__()
        in_dim = 2 + TIME_EMB + 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, 2),
        )

    def forward(self, a_t, t, state):
        x = torch.cat([a_t, time_embedding(t), state], dim=1)
        return self.net(x)


def make_schedule():
    """Returns three vectors of length T:
        betas[t]      noise variance added at step t
        alphas[t]     1 - betas[t]
        alpha_bar[t]  cumulative product of alphas up to t

    These come from the standard DDPM math; we don't tune them.
    """
    s = 0.008
    steps = torch.arange(T + 1, dtype=torch.float64)
    abar  = torch.cos(((steps / T + s) / (1 + s)) * math.pi / 2) ** 2
    abar  = abar / abar[0]
    betas = (1.0 - abar[1:] / abar[:-1]).clamp(max=0.999).float()
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bar


def train():
    states, actions = load_data(DATA_PATH)
    print(f"loaded {len(states)} demos from {DATA_PATH}")

    betas, alphas, alpha_bar = make_schedule()
    model = NoiseMLP()
    opt   = torch.optim.AdamW(model.parameters(), lr=LR)

    for step in range(1, N_STEPS + 1):
        # Sample a random mini-batch of demonstrations.
        idx = torch.randint(0, len(states), (BATCH,))
        s   = states[idx]
        a0  = actions[idx]

        # Pick a random diffusion timestep per sample.
        t = torch.randint(0, T, (BATCH,))

        # Forward diffusion - add `t` steps of noise to the clean action.
        #   a_t = sqrt(alpha_bar_t) * a0  +  sqrt(1 - alpha_bar_t) * eps
        eps   = torch.randn_like(a0)
        sab   = alpha_bar[t].sqrt().unsqueeze(1)
        somab = (1.0 - alpha_bar[t]).sqrt().unsqueeze(1)
        a_t   = sab * a0 + somab * eps

        # Predict the noise. Loss = MSE(predicted noise, real noise).
        eps_hat = model(a_t, t, s)
        loss = ((eps - eps_hat) ** 2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step == 1 or step % 200 == 0 or step == N_STEPS:
            print(f"step {step:5d}/{N_STEPS}    loss = {loss.item():.4f}")

    # Save everything play.py needs: weights + schedule + T.
    torch.save({
        "model_state": model.state_dict(),
        "betas":       betas,
        "alphas":      alphas,
        "alpha_bar":   alpha_bar,
        "T":           T,
    }, CKPT_PATH)
    print(f"saved {CKPT_PATH}")


def load_model(path=CKPT_PATH):
    """Re-create the model and load its trained weights from disk."""
    ckpt = torch.load(path, weights_only=False)
    model = NoiseMLP()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def sample(model, ckpt, state, n=1):
    """Draw `n` action samples for one state.

    Reverse diffusion: start from pure Gaussian noise, and iteratively
    subtract the predicted noise to land on a clean action.

    Returns a tensor of shape (n, 2) clipped to [-1, 1].
    """
    betas, alphas, abar, T_ = ckpt["betas"], ckpt["alphas"], ckpt["alpha_bar"], ckpt["T"]
    s = state.unsqueeze(0).expand(n, -1).contiguous()
    a = torch.randn(n, 2)                  # start from pure noise
    for t in reversed(range(T_)):
        t_batch = torch.full((n,), t, dtype=torch.long)
        eps_hat = model(a, t_batch, s)
        alpha   = alphas[t]
        abar_t  = abar[t]
        beta    = betas[t]
        # Posterior mean (Ho et al. 2020, eq. 11).
        mean = (1 / alpha.sqrt()) * (a - ((1 - alpha) / (1 - abar_t).sqrt()) * eps_hat)
        if t > 0:
            a = mean + beta.sqrt() * torch.randn_like(a)
        else:
            a = mean                       # last step: no noise added
    return a.clamp(-1, 1)


if __name__ == "__main__":
    train()
