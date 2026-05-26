"""collect.py - the mini-golf game + demonstration recorder.

There is ONE hole. A pillar in the middle blocks the straight line from the
ball to the cup, so the player must shoot around it - either to the LEFT or
to the RIGHT. Both are valid. This is the multimodal scenario the diffusion
policy is designed to learn.

What this file does:
  - draws the table with pygame
  - simulates the ball with a tiny custom physics loop (no PyMunk)
  - on each shot, appends one row to data.csv:
        ball_x, ball_y, vx, vy, sunk
  - auto-resets the ball to a new random starting position after each shot

Usage:
    python collect.py                    # interactive play, saves to data.csv
    python collect.py --synthesize 300   # generate 300 fake demos, no window
"""

import argparse
import csv
import math
import os
import random

import pygame

# ----------------------------------------------------------------------------
# World constants - all distances in pixels
# ----------------------------------------------------------------------------
WIDTH  = 480
HEIGHT = 480
BALL_R = 8
HOLE_X, HOLE_Y, HOLE_R = 240, 80, 20

# The pillar is an axis-aligned rectangle in the middle of the table.
PILLAR = pygame.Rect(200, 200, 80, 120)   # left, top, width, height

# Physics
MAX_SPEED   = 700.0   # pixels per second when |action| == 1
DAMPING     = 0.62    # fraction of velocity retained per second
WALL_BOUNCE = 0.92    # fraction of velocity retained per wall hit
STOP_SPEED  = 28.0    # px/s below which we declare the ball "stopped"
DT          = 1/240   # physics tick in seconds
MAX_T       = 4.0     # give up after 4 seconds of simulation

DATA_PATH = os.path.join(os.path.dirname(__file__), "data.csv")


# ----------------------------------------------------------------------------
# The environment - one class, ~60 lines.
# ----------------------------------------------------------------------------
class MiniGolf:
    """One ball, one hole, one pillar. Custom physics."""

    def __init__(self):
        self.x = self.y = 0.0
        self.vx = self.vy = 0.0

    def reset(self, pos):
        """Place the ball at `pos = (x, y)` with zero velocity."""
        self.x, self.y = pos
        self.vx = self.vy = 0.0

    def kick(self, vx, vy):
        """Apply action (vx, vy in [-1, 1]) as initial velocity in px/s."""
        self.vx = vx * MAX_SPEED
        self.vy = vy * MAX_SPEED

    def step(self):
        """Advance one physics tick. Returns 'sunk', 'stopped', or None."""
        # 1) Move
        self.x += self.vx * DT
        self.y += self.vy * DT

        # 2) Friction - reduce velocity a little every tick
        damp = DAMPING ** DT
        self.vx *= damp
        self.vy *= damp

        # 3) Perimeter walls - reflect if we crossed
        if self.x < BALL_R:
            self.x = BALL_R;            self.vx = -self.vx * WALL_BOUNCE
        if self.x > WIDTH - BALL_R:
            self.x = WIDTH - BALL_R;    self.vx = -self.vx * WALL_BOUNCE
        if self.y < BALL_R:
            self.y = BALL_R;            self.vy = -self.vy * WALL_BOUNCE
        if self.y > HEIGHT - BALL_R:
            self.y = HEIGHT - BALL_R;   self.vy = -self.vy * WALL_BOUNCE

        # 4) Pillar collision - circle vs axis-aligned rectangle.
        # Closest point on the rectangle to the ball center:
        cx = max(PILLAR.left, min(self.x, PILLAR.right))
        cy = max(PILLAR.top,  min(self.y, PILLAR.bottom))
        dx, dy = self.x - cx, self.y - cy
        d = math.hypot(dx, dy)
        if 1e-6 < d < BALL_R:
            # Surface normal points from contact toward the ball.
            nx, ny = dx / d, dy / d
            # Push the ball out so it is exactly touching, not overlapping.
            self.x = cx + nx * BALL_R
            self.y = cy + ny * BALL_R
            # Reflect velocity only if it is moving INTO the pillar.
            v_into = self.vx * nx + self.vy * ny
            if v_into < 0:
                self.vx -= 2 * v_into * nx
                self.vy -= 2 * v_into * ny
                self.vx *= WALL_BOUNCE
                self.vy *= WALL_BOUNCE

        # 5) Did the ball go in?
        if (self.x - HOLE_X) ** 2 + (self.y - HOLE_Y) ** 2 < (HOLE_R - 2) ** 2:
            return "sunk"

        # 6) Did it run out of energy?
        if math.hypot(self.vx, self.vy) < STOP_SPEED:
            return "stopped"

        return None

    def run_shot(self, vx, vy, on_frame=None):
        """Apply action, simulate to completion. Returns True if sunk.

        `on_frame` (optional) is called every physics tick - the interactive
        player uses it to draw the ball as it moves.
        """
        self.kick(vx, vy)
        t = 0.0
        sunk = False
        while t < MAX_T:
            status = self.step()
            t += DT
            if on_frame is not None:
                on_frame()
            if status == "sunk":
                sunk = True
                break
            if status == "stopped":
                break
        return sunk


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def normalize_state(x, y):
    """Map pixel coords to [-1, 1] x [-1, 1] for the model."""
    return (2 * x / WIDTH - 1, 2 * y / HEIGHT - 1)


def random_start():
    """Random ball position in the bottom strip, not overlapping the pillar."""
    while True:
        x = random.uniform(60, WIDTH - 60)
        y = random.uniform(HEIGHT - 100, HEIGHT - 40)
        if not PILLAR.inflate(BALL_R * 2, BALL_R * 2).collidepoint(x, y):
            return (x, y)


# ----------------------------------------------------------------------------
# Rendering - pygame draws everything from scratch each frame
# ----------------------------------------------------------------------------
COL_BG     = (34, 139, 34)
COL_WALL   = (60, 40, 20)
COL_HOLE   = (10, 10, 10)
COL_BALL   = (245, 245, 245)
COL_AIM    = (255, 220, 50)
COL_HUD_BG = (20, 20, 20)


def render(screen, env, aim_end=None):
    screen.fill(COL_BG)
    pygame.draw.rect(screen, COL_WALL, PILLAR)
    pygame.draw.circle(screen, COL_HOLE, (HOLE_X, HOLE_Y), HOLE_R)
    if aim_end is not None:
        pygame.draw.line(screen, COL_AIM, (env.x, env.y), aim_end, 2)
    pygame.draw.circle(screen, COL_BALL, (int(env.x), int(env.y)), BALL_R)


# ----------------------------------------------------------------------------
# Data I/O - one row per shot, append-only.
# ----------------------------------------------------------------------------
def append_row(state, action, sunk):
    new = not os.path.exists(DATA_PATH)
    with open(DATA_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ball_x", "ball_y", "vx", "vy", "sunk"])
        w.writerow([f"{state[0]:.5f}", f"{state[1]:.5f}",
                    f"{action[0]:.5f}", f"{action[1]:.5f}", int(sunk)])


# ----------------------------------------------------------------------------
# Interactive play
# ----------------------------------------------------------------------------
def interactive():
    pygame.init()
    pygame.display.set_caption("Mini-Golf - collect demos")
    screen = pygame.display.set_mode((WIDTH, HEIGHT + 40))
    font = pygame.font.SysFont("menlo,monospace", 14)
    clock = pygame.time.Clock()

    env = MiniGolf()
    env.reset(random_start())

    dragging = False
    drag_end = (0, 0)
    saved = sunk_count = 0
    msg, msg_until = "", 0

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_q, pygame.K_ESCAPE):
                return
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                mx, my = ev.pos
                # Start drag only if the click is near the ball and inside the table.
                if my < HEIGHT and (mx - env.x) ** 2 + (my - env.y) ** 2 < 40 ** 2:
                    dragging = True
                    drag_end = ev.pos
            if ev.type == pygame.MOUSEMOTION and dragging:
                drag_end = ev.pos
            if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and dragging:
                dragging = False
                dx = drag_end[0] - env.x
                dy = drag_end[1] - env.y
                length = math.hypot(dx, dy)
                if length < 4:
                    continue
                # Slingshot: shoot in the OPPOSITE direction of the drag.
                power = min(1.0, length / 180.0)
                ang = math.atan2(-dy, -dx)
                vx = math.cos(ang) * power
                vy = math.sin(ang) * power

                state = normalize_state(env.x, env.y)

                def draw_frame():
                    render(screen, env)
                    _hud(screen, font, saved, sunk_count, msg, msg_until)
                    pygame.display.flip()
                    clock.tick(120)

                sunk = env.run_shot(vx, vy, on_frame=draw_frame)
                append_row(state, (vx, vy), sunk)
                saved += 1
                if sunk:
                    sunk_count += 1
                msg = "SUNK!" if sunk else "miss"
                msg_until = pygame.time.get_ticks() + 700
                pygame.time.wait(400)
                env.reset(random_start())

        # Per-frame draw (between shots)
        aim = None
        if dragging:
            aim = (env.x - (drag_end[0] - env.x), env.y - (drag_end[1] - env.y))
        render(screen, env, aim)
        _hud(screen, font, saved, sunk_count, msg, msg_until)
        pygame.display.flip()
        clock.tick(60)


def _hud(screen, font, saved, sunk_count, msg, msg_until):
    pygame.draw.rect(screen, COL_HUD_BG, pygame.Rect(0, HEIGHT, WIDTH, 40))
    info = font.render(f"Saved: {saved}   Sunk: {sunk_count}   -> data.csv",
                       True, (220, 220, 220))
    screen.blit(info, (10, HEIGHT + 6))
    help_ = font.render("Drag from ball to aim (release to shoot)  -  Q to quit",
                        True, (160, 160, 160))
    screen.blit(help_, (10, HEIGHT + 22))
    if msg and pygame.time.get_ticks() < msg_until:
        m = font.render(msg, True, (255, 220, 80))
        screen.blit(m, (WIDTH - m.get_width() - 10, HEIGHT + 6))


# ----------------------------------------------------------------------------
# Synthetic demos - generates a clearly bimodal dataset for fast pipeline tests
# ----------------------------------------------------------------------------
def synthesize(n):
    """Fake `n` demos. For each one: pick LEFT or RIGHT uniformly at random
    and aim ~45 degrees up in that direction with high power, plus noise.

    This is the cleanest possible multimodal dataset: half the demos go
    around the left side of the pillar, half go around the right. The
    diffusion model should learn both modes."""
    env = MiniGolf()
    sunk = 0
    for _ in range(n):
        env.reset(random_start())
        state = normalize_state(env.x, env.y)
        side = random.choice([-1, 1])                       # LEFT or RIGHT
        vx = side * 0.6 + random.uniform(-0.15, 0.15)
        vy = -0.85       + random.uniform(-0.08, 0.05)
        vx = max(-1, min(1, vx))
        vy = max(-1, min(1, vy))
        sunk += int(env.run_shot(vx, vy))
        append_row(state, (vx, vy), bool(sunk))
    print(f"wrote {n} synthetic demos to {DATA_PATH}  ({sunk} sunk)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthesize", type=int, default=0,
                    help="generate N fake demos without opening a window")
    args = ap.parse_args()
    if args.synthesize > 0:
        synthesize(args.synthesize)
    else:
        interactive()


if __name__ == "__main__":
    main()
