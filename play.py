"""play.py - watch the trained diffusion model play.

Loads model.pt (written by train.py) and runs the SAME environment that
collect.py uses. The environment and rendering are imported from collect.py
to keep the two windows pixel-identical.

Keys:
    SPACE / M   model takes one shot from the current ball position
    G           ghost preview: overlay 8 sampled aim lines from the policy
                (this is how you SEE multimodality - distinct candidate
                shots fanned out from the ball)
    C           clear the ghost preview
    R           reset to a new random start
    Q / ESC     quit

Usage:
    python play.py
"""

import math
import os

import pygame
import torch

from collect import (
    MiniGolf, render, normalize_state, random_start,
    WIDTH, HEIGHT, COL_HUD_BG,
)
from train import load_model, sample


HERE      = os.path.dirname(__file__)
CKPT_PATH = os.path.join(HERE, "model.pt")
GHOST_LEN = 130                                  # pixels at |action|=1
GHOST_COL = (255, 180, 80)


def main():
    if not os.path.exists(CKPT_PATH):
        raise SystemExit(f"no model at {CKPT_PATH} - run train.py first")
    model, ckpt = load_model(CKPT_PATH)
    print(f"loaded model from {CKPT_PATH}")

    pygame.init()
    pygame.display.set_caption("Mini-Golf - model playback")
    screen = pygame.display.set_mode((WIDTH, HEIGHT + 40))
    font   = pygame.font.SysFont("menlo,monospace", 14)
    clock  = pygame.time.Clock()

    env = MiniGolf()
    env.reset(random_start())
    ghost = []                                   # list of (x, y) endpoints
    n_shots = n_sunk = 0
    msg, msg_until = "", 0

    def current_state():
        return torch.tensor(normalize_state(env.x, env.y), dtype=torch.float32)

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return
            if ev.type != pygame.KEYDOWN:
                continue
            if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                return

            elif ev.key in (pygame.K_SPACE, pygame.K_m):
                # Model takes one shot.
                act = sample(model, ckpt, current_state(), n=1)[0]
                vx, vy = float(act[0]), float(act[1])
                ghost = []

                def draw_frame():
                    render(screen, env)
                    _hud(screen, font, n_shots, n_sunk, msg, msg_until)
                    pygame.display.flip()
                    clock.tick(120)

                sunk = env.run_shot(vx, vy, on_frame=draw_frame)
                n_shots += 1
                if sunk:
                    n_sunk += 1
                msg = "SUNK!" if sunk else "miss"
                msg_until = pygame.time.get_ticks() + 700
                pygame.time.wait(500)
                env.reset(random_start())

            elif ev.key == pygame.K_g:
                # Ghost preview: draw 8 sampled actions as aim lines from
                # the ball - a real-time picture of the policy distribution.
                acts = sample(model, ckpt, current_state(), n=8)
                ghost = [(env.x + float(vx) * GHOST_LEN,
                          env.y + float(vy) * GHOST_LEN)
                         for vx, vy in acts]

            elif ev.key == pygame.K_c:
                ghost = []

            elif ev.key == pygame.K_r:
                env.reset(random_start())
                ghost = []

        # Idle redraw (between key presses).
        render(screen, env)
        for (gx, gy) in ghost:
            pygame.draw.line(screen, GHOST_COL, (env.x, env.y), (gx, gy), 2)
        _hud(screen, font, n_shots, n_sunk, msg, msg_until)
        pygame.display.flip()
        clock.tick(60)


def _hud(screen, font, shots, sunk, msg, msg_until):
    pygame.draw.rect(screen, COL_HUD_BG, pygame.Rect(0, HEIGHT, WIDTH, 40))
    info = font.render(f"Model shots: {shots}   Sunk: {sunk}",
                       True, (220, 220, 220))
    screen.blit(info, (10, HEIGHT + 6))
    help_ = font.render("SPACE shoot  -  G ghost  -  C clear  -  R reset  -  Q quit",
                        True, (160, 160, 160))
    screen.blit(help_, (10, HEIGHT + 22))
    if msg and pygame.time.get_ticks() < msg_until:
        m = font.render(msg, True, (255, 220, 80))
        screen.blit(m, (WIDTH - m.get_width() - 10, HEIGHT + 6))


if __name__ == "__main__":
    main()
