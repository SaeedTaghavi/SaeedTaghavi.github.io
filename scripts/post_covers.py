"""
scripts/post_covers.py

Motivation
----------
Thumbnails for the list of posts on the Blog page. Each post names its
cover in the front matter, as `cover: img/<name>-cover.png`,
and the list shows it next to the title. The goal is one small, text-free
picture per post that matches the petrol-blue banner of the site. It is pursued by
drawing each post's central object on the banner gradient and dot texture.

What it measures
----------------
Nothing new. It redraws, at thumbnail scale:
* euler-maruyama-cover.png: one noisy path of the harmonic oscillator in the
  phase plane, over the closed orbit without noise.
* infomeasure-cover.png: a noisy circle, with its flat least-squares line,
  the dependence that correlation misses and mutual information finds.
* lenet-web-app-cover.png: one MNIST test digit, smooth on the left and as the
  28 x 28 grid of pixels that LeNet-5 receives on the right. The digit is
  test image 30, a 3, stored in scripts/data/.
* ml-intro-cover.png: three labelled clusters in the three plot colours
  among faint unlabelled points, split by dashed boundaries.
* ml-linreg-cover.png: noisy points around a line, with the least-squares
  line in white and the residual of each point in vermilion.
* ml-gd-cover.png: the zigzag path of gradient descent in a narrow valley,
  over the contours of the valley.
* ml-md-cover.png: the gradient field of a bowl-shaped function over its
  contours, with one arrow picked out in vermilion.
* ml-linreg-ex-cover.png: points around a line with three outliers in amber,
  the least-squares line pulled towards them in vermilion, and the line
  through the bulk of the points in white.
* ml-cv-cover.png: five rows of five blocks, the fold that is held out in
  each round in vermilion and the four that are trained on in sky blue.
* ml-reg-cover.png: the constraint regions of ridge, the lasso and the
  elastic net, one inside the other, touching at four points on the axes.
* directionality-cover.png: a lopsided cross-covariance in vermilion over its
  mirror image, dashed, in sky blue, with the area between them shaded.
* devops-cover.png: the DevOps loop as an infinity sign, development in
  blue and operations in vermilion, with a dot for each of its eight phases.
* devops-voting-cover.png: the five parts of the voting app as boxes along
  the path a vote takes, services in blue and data stores in amber.
* ticket-routing-cover.png: a stack of tickets on the left, each drawn as a
  card with lines of text, routed by curved arrows into three queues on the
  right, in the three plot colours.
* local-llm-stack-cover.png: a laptop and a phone on the left, joined
  through one vermilion gate (nginx, the only open port) to a chat window and
  a GPU chip inside a dashed box (the Docker network nothing outside reaches).
* running-a-code-benchmark-cover.png: three problem cards on the left, each
  sent to a chip (the model), and on the right the grid of verdicts: a filled
  sky-blue square for an answer that passed its tests, a hollow vermilion one
  with a cross for an answer that failed.
* ticket-routing-api-cover.png: a line of ticket cards waiting at a vermilion
  gate (the lock that lets one request at a time reach the GPU), the chip
  behind it, and below them four sky-blue bars that double in height: the
  waiting time measured with 1, 2, 4 and 8 clients.
* local-llms-metabase-mcp-cover.png: a chat bubble (the model's client) on
  the left, joined through a plug to a hub (the MCP server), which fans out to
  two tools in sky blue and a database in amber.

Usage
-----
    python scripts/post_covers.py
    python scripts/post_covers.py --only infomeasure
    python scripts/post_covers.py --dpi 600
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch

from directionality import connectivity, cross_cov, input_vector, stationary
from euler_maruyama_sho import euler_maruyama_sho
from ml_linear_regression import fit_least_squares

PETROL = "#1d4e6b"
PETROL_DEEP = "#0f2e42"
LIGHT = "#f26a3d"
SKY = "#8cc3e0"
AMBER = "#ffd770"
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "blog" / "posts" / "img"
DIGIT = Path(__file__).resolve().parent / "data" / "mnist-test-00030.png"
SIZE = (4.0, 3.0)  # 4:3, the aspect the Blog list crops to


def banner_axes(fig):
    """Petrol-blue diagonal gradient with a faint dot grid, and a clear axes on top."""
    bg = fig.add_axes([0, 0, 1, 1])
    u, v = np.meshgrid(np.linspace(0, 1, 400), np.linspace(0, 1, 300))
    cmap = LinearSegmentedColormap.from_list("banner", [PETROL, PETROL_DEEP])
    bg.imshow(0.5 * (u + v), cmap=cmap, extent=(0, 4, 0, 3), aspect="auto")
    gx, gy = np.meshgrid(np.arange(0.1, 4, 0.2), np.arange(0.1, 3, 0.2))
    bg.scatter(gx, gy, s=0.6, color="white", alpha=0.12, linewidths=0)
    bg.set_xlim(0, 4)
    bg.set_ylim(0, 3)
    bg.axis("off")

    ax = fig.add_axes([0.08, 0.08, 0.84, 0.84])
    ax.set_facecolor("none")
    ax.axis("off")
    return ax


def cover_euler_maruyama(out, dpi, seed=5):
    omega, sigma, dt, T = 2.0, 0.6, 0.01, 25.0
    n = int(round(T / dt))
    x_det, v_det = euler_maruyama_sho(
        1.0, 0.0, omega, 0.0, dt, n, 1, np.random.default_rng(0)
    )
    x, v = euler_maruyama_sho(
        1.0, 0.0, omega, sigma, dt, n, 1, np.random.default_rng(seed)
    )

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    ax.plot(x[:, 0], v[:, 0], color=LIGHT, lw=0.9, alpha=0.85)
    ax.plot(x_det[:, 0], v_det[:, 0], color="white", lw=2.6)
    lim_x = 1.15 * np.abs(x).max()
    lim_v = 1.15 * np.abs(v).max()
    ax.set_xlim(-lim_x, lim_x)
    ax.set_ylim(-lim_v, lim_v)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_infomeasure(out, dpi, seed=0):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * np.pi, 1500)
    x = np.cos(theta) + 0.05 * rng.standard_normal(theta.size)
    y = np.sin(theta) + 0.05 * rng.standard_normal(theta.size)
    slope, intercept = np.polyfit(x, y, 1)

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    ax.scatter(x, y, s=6, color=SKY, alpha=0.85, linewidths=0)
    xs = np.array([-1.9, 1.9])
    ax.plot(xs, slope * xs + intercept, color=LIGHT, lw=2.6, ls=(0, (3, 2)))
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.35, 1.35)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_lenet(out, dpi, cell=12, gap=2):
    digit = plt.imread(DIGIT)  # 28 x 28 grayscale, values in [0, 1]
    if digit.ndim == 3:
        digit = digit[..., 0]
    n = digit.shape[0]
    white = LinearSegmentedColormap.from_list("ink", [(1, 1, 1, 0), (1, 1, 1, 1)])
    white.set_bad((0, 0, 0, 0))
    amber = LinearSegmentedColormap.from_list("amber", [(1, 1, 1, 0), AMBER])
    amber.set_bad((0, 0, 0, 0))

    # Every pixel becomes a cell x cell block with a transparent gap around it.
    # Empty pixels keep a faint floor so the 28 x 28 grid stays visible.
    grid = np.full((n * cell, n * cell), np.nan)
    for i in range(n):
        for j in range(n):
            r, c = i * cell, j * cell
            grid[r : r + cell - gap, c : c + cell - gap] = 0.1 + 0.9 * digit[i, j]

    fig = plt.figure(figsize=SIZE)
    banner_axes(fig)
    side = 0.4 * SIZE[0] / SIZE[1]  # square panels in figure coordinates
    left = fig.add_axes([0.04, 0.5 - side / 2, 0.4, side])
    right = fig.add_axes([0.56, 0.5 - side / 2, 0.4, side])
    left.imshow(digit, cmap=white, interpolation="bicubic", vmin=0, vmax=1)
    right.imshow(grid, cmap=amber, interpolation="nearest", vmin=0, vmax=1)
    for a in (left, right):
        a.set_facecolor("none")
        a.axis("off")
    fig.add_artist(
        FancyArrowPatch(
            (0.455, 0.5),
            (0.545, 0.5),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=16,
            lw=2.4,
            color=LIGHT,
        )
    )
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_ml_intro(out, dpi, seed=2):
    # Three labelled clusters in the three plot colours, a cloud of grey
    # unlabelled points around them, and the boundaries a learner would draw.
    rng = np.random.default_rng(seed)
    centres = [(-1.0, 0.55), (1.0, 0.55), (0.0, -0.85)]
    colours = [LIGHT, SKY, AMBER]

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    grey = rng.uniform((-2.2, -1.6), (2.2, 1.6), size=(160, 2))
    ax.scatter(grey[:, 0], grey[:, 1], s=7, color="white", alpha=0.25, linewidths=0)
    for (cx, cy), colour in zip(centres, colours):
        pts = rng.normal((cx, cy), 0.28, size=(45, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=16, color=colour, alpha=0.95, linewidths=0)
    dash = (0, (3, 2))
    ax.plot([0.0, 0.0], [1.6, -0.05], color="white", alpha=0.55, lw=1.4, ls=dash)
    ax.plot([-2.2, 0.0], [-0.55, -0.05], color="white", alpha=0.55, lw=1.4, ls=dash)
    ax.plot([0.0, 2.2], [-0.05, -0.55], color="white", alpha=0.55, lw=1.4, ls=dash)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.6, 1.6)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_devops(out, dpi):
    # The DevOps loop of scripts/devops_loop.py: a figure eight travelled with
    # t decreasing, development on the left lobe and operations on the right,
    # with a dot for each of the eight phases.
    t_dev = np.linspace(2 * np.pi, np.pi, 300)
    t_ops = np.linspace(np.pi, 0, 300)
    phases = np.array([1.9, 1.62, 1.38, 1.1, 0.9, 0.62, 0.38, 0.1]) * np.pi

    def lemniscate(t):
        return 1.85 * np.sin(t), 1.9 * np.sin(t) * np.cos(t)

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    for t, colour in ((t_dev, SKY), (t_ops, LIGHT)):
        ax.plot(*lemniscate(t), color=colour, lw=4.5, solid_capstyle="round")
    for t in phases:
        x, y = lemniscate(t)
        colour = SKY if t > np.pi else LIGHT
        ax.scatter(x, y, s=70, color=PETROL_DEEP, edgecolors=colour, linewidths=2.2, zorder=3)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.65, 1.65)
    ax.invert_yaxis()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_devops_voting(out, dpi):
    # The voting app as a path of five nodes, the same Z as in
    # includes/voting-app.svg: vote, redis, worker on top, then postgres and
    # result below. Services in sky blue, data stores in amber.
    nodes = [(-1.3, 0.55, SKY), (0.0, 0.55, AMBER), (1.3, 0.55, SKY), (0.0, -0.55, AMBER), (-1.3, -0.55, SKY)]
    route = [(-1.3, 0.55), (0.0, 0.55), (1.3, 0.55), (1.3, -0.55), (0.0, -0.55), (-1.3, -0.55)]

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    xs, ys = zip(*route)
    ax.plot(xs, ys, color="white", alpha=0.45, lw=2.2, ls=(0, (3, 2)), zorder=1)
    for x, y, colour in nodes:
        ax.add_patch(
            plt.Rectangle((x - 0.42, y - 0.24), 0.84, 0.48, facecolor=PETROL_DEEP, edgecolor=colour, lw=3, zorder=2)
        )
        ax.add_patch(plt.Rectangle((x - 0.42, y - 0.24), 0.84, 0.48, facecolor=colour, alpha=0.18, lw=0, zorder=3))
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.65, 1.65)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_ticket_routing(out, dpi):
    # Tickets on the left, as cards with lines of text, and three queues on
    # the right in the three plot colours. Each ticket is joined to the queue
    # it is routed to.
    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    queues = [(1.45, 0.95, LIGHT), (1.45, 0.0, SKY), (1.45, -0.95, AMBER)]
    tickets = [(-1.35, y) for y in (1.05, 0.35, -0.35, -1.05)]
    routes = [0, 1, 2, 1]
    for (tx, ty), q in zip(tickets, routes):
        qx, qy, colour = queues[q]
        ax.add_patch(
            FancyArrowPatch(
                (tx + 0.5, ty), (qx - 0.42, qy), connectionstyle="arc3,rad=-0.15",
                arrowstyle="-|>", mutation_scale=12, color=colour, lw=2, alpha=0.9, zorder=1,
            )
        )
    for tx, ty in tickets:
        ax.add_patch(
            plt.Rectangle((tx - 0.5, ty - 0.24), 1.0, 0.48, facecolor="white", alpha=0.92, lw=0, zorder=2)
        )
        for k, w in enumerate((0.75, 0.6, 0.68)):
            ax.plot([tx - 0.4, tx - 0.4 + w], [ty + 0.11 - 0.11 * k] * 2, color=PETROL, lw=1.6, alpha=0.6, zorder=3)
    for qx, qy, colour in queues:
        ax.add_patch(
            plt.Rectangle((qx - 0.4, qy - 0.3), 0.8, 0.6, facecolor=PETROL_DEEP, edgecolor=colour, lw=3, zorder=2)
        )
        ax.add_patch(plt.Rectangle((qx - 0.4, qy - 0.3), 0.8, 0.6, facecolor=colour, alpha=0.22, lw=0, zorder=3))
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.65, 1.65)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def _chip(ax, x, y, half, colour, pins=4):
    """A square chip with pins on all four sides, centred at (x, y)."""
    for k in range(pins):
        p = -half + (k + 0.5) * 2 * half / pins
        for (x0, y0, x1, y1) in (
            (x + p, y + half, x + p, y + half + 0.13),
            (x + p, y - half, x + p, y - half - 0.13),
            (x + half, y + p, x + half + 0.13, y + p),
            (x - half, y + p, x - half - 0.13, y + p),
        ):
            ax.plot([x0, x1], [y0, y1], color=colour, lw=2.2, solid_capstyle="round", zorder=2)
    ax.add_patch(plt.Rectangle((x - half, y - half), 2 * half, 2 * half, facecolor=PETROL_DEEP, edgecolor=colour, lw=3, zorder=3))
    ax.add_patch(plt.Rectangle((x - half, y - half), 2 * half, 2 * half, facecolor=colour, alpha=0.22, lw=0, zorder=4))
    inner = 0.45 * half
    ax.add_patch(plt.Rectangle((x - inner, y - inner), 2 * inner, 2 * inner, facecolor=colour, alpha=0.9, lw=0, zorder=5))


def cover_local_llm_stack(out, dpi):
    # Devices on the LAN on the left, one vermilion gate (nginx), then the chat
    # window and the GPU chip inside the dashed Docker network.
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    dash = (0, (3, 2))

    # Docker network: everything behind the gate.
    ax.add_patch(
        FancyBboxPatch((-0.35, -1.25), 2.5, 2.5, boxstyle="round,pad=0,rounding_size=0.12",
                       facecolor="none", edgecolor="white", alpha=0.45, lw=1.6, ls=dash, zorder=1)
    )
    # Laptop: screen and base. Phone: a tall rounded rectangle.
    ax.add_patch(FancyBboxPatch((-2.05, 0.35), 0.85, 0.58, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor="none", edgecolor="white", lw=2.4, zorder=3))
    ax.plot([-2.18, -1.07], [0.3, 0.3], color="white", lw=3, solid_capstyle="round", zorder=3)
    ax.add_patch(FancyBboxPatch((-1.88, -1.05), 0.45, 0.78, boxstyle="round,pad=0,rounding_size=0.07",
                                facecolor="none", edgecolor="white", lw=2.4, zorder=3))
    # Both devices reach the single gate.
    for (x0, y0) in ((-1.1, 0.62), (-1.38, -0.66)):
        ax.add_patch(FancyArrowPatch((x0, y0), (-0.72, 0.0), connectionstyle="arc3,rad=0.0",
                                     arrowstyle="-|>", mutation_scale=11, color="white", alpha=0.7, lw=1.8, zorder=2))
    # The gate: nginx, the only published port.
    ax.add_patch(FancyBboxPatch((-0.68, -0.62), 0.22, 1.24, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=LIGHT, edgecolor="none", zorder=4))
    ax.add_patch(FancyArrowPatch((-0.44, 0.0), (-0.12, 0.0), arrowstyle="-|>", mutation_scale=11,
                                 color=LIGHT, lw=2.2, zorder=4))
    # Chat window (Open WebUI) with two speech bubbles.
    ax.add_patch(FancyBboxPatch((-0.08, -0.62), 1.05, 1.24, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=PETROL_DEEP, edgecolor=SKY, lw=3, zorder=3))
    ax.add_patch(FancyBboxPatch((0.04, 0.12), 0.62, 0.3, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=SKY, alpha=0.9, edgecolor="none", zorder=4))
    ax.add_patch(FancyBboxPatch((0.27, -0.42), 0.58, 0.42, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor="white", alpha=0.85, edgecolor="none", zorder=4))
    for k, w in enumerate((0.42, 0.32, 0.38)):
        ax.plot([0.35, 0.35 + w], [-0.1 - 0.1 * k] * 2, color=PETROL, lw=1.4, alpha=0.7, zorder=5)
    # Model on the GPU.
    ax.plot([0.99, 1.19], [0.0, 0.0], color="white", alpha=0.7, lw=2.4, solid_capstyle="round", zorder=2)
    _chip(ax, 1.62, 0.0, 0.3, AMBER)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.65, 1.65)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_local_llms_metabase_mcp(out, dpi):
    # A chat bubble (the model's client) plugged into a hub (the MCP server),
    # which fans out to two tools and a database.
    from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)

    # Chat bubble with a tail and three dots.
    ax.add_patch(FancyBboxPatch((-2.0, -0.38), 1.0, 0.76, boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=LIGHT, edgecolor="none", zorder=3))
    ax.add_patch(Polygon([(-1.78, -0.36), (-1.9, -0.62), (-1.56, -0.36)], closed=True,
                         facecolor=LIGHT, edgecolor="none", zorder=3))
    for x in (-1.72, -1.5, -1.28):
        ax.scatter(x, 0.0, s=42, color="white", zorder=4, linewidths=0)

    # Plug: a socket on the bubble, two prongs on the hub side.
    ax.plot([-1.0, -0.62], [0, 0], color="white", lw=3, solid_capstyle="round", zorder=2)
    ax.add_patch(plt.Rectangle((-0.64, -0.17), 0.18, 0.34, facecolor="white", lw=0, zorder=3))
    for dy in (0.08, -0.08):
        ax.plot([-0.46, -0.32], [dy, dy], color="white", lw=2.4, solid_capstyle="butt", zorder=3)
    ax.plot([-0.26, -0.04], [0, 0], color="white", lw=3, alpha=0.8, solid_capstyle="round", zorder=2)

    # Hub: the MCP server.
    ax.scatter(0.25, 0.0, s=1500, color=PETROL_DEEP, edgecolors="white", linewidths=3, zorder=4)
    ax.scatter(0.25, 0.0, s=260, color="white", zorder=5, linewidths=0)

    # Spokes to two tools (sky) and a database (amber).
    targets = [(1.55, 0.95, SKY), (1.55, 0.0, AMBER), (1.55, -0.95, SKY)]
    for tx, ty, colour in targets:
        ax.add_patch(FancyArrowPatch((0.5, 0.0), (tx - 0.36, ty), connectionstyle="arc3,rad=-0.12",
                                     arrowstyle="<|-|>", mutation_scale=10, color=colour, lw=2, alpha=0.9, zorder=2))
    for tx, ty, colour in (targets[0], targets[2]):
        ax.add_patch(FancyBboxPatch((tx - 0.34, ty - 0.24), 0.68, 0.48, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=PETROL_DEEP, edgecolor=colour, lw=3, zorder=3))
        ax.add_patch(FancyBboxPatch((tx - 0.34, ty - 0.24), 0.68, 0.48, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=colour, alpha=0.22, edgecolor="none", zorder=4))
    # Database cylinder.
    dx, dy = targets[1][:2]
    w, h, e = 0.62, 0.5, 0.16
    ax.add_patch(plt.Rectangle((dx - w / 2, dy - h / 2), w, h, facecolor=PETROL_DEEP, lw=0, zorder=3))
    ax.add_patch(plt.Rectangle((dx - w / 2, dy - h / 2), w, h, facecolor=AMBER, alpha=0.22, lw=0, zorder=4))
    ax.plot([dx - w / 2] * 2, [dy - h / 2, dy + h / 2], color=AMBER, lw=3, zorder=5)
    ax.plot([dx + w / 2] * 2, [dy - h / 2, dy + h / 2], color=AMBER, lw=3, zorder=5)
    ax.add_patch(Ellipse((dx, dy - h / 2), w, e, facecolor=PETROL_DEEP, edgecolor=AMBER, lw=3, zorder=4))
    ax.add_patch(Ellipse((dx, dy + h / 2), w, e, facecolor=AMBER, edgecolor=AMBER, lw=3, zorder=6))
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.65, 1.65)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_ml_linreg(out, dpi, seed=7, n=11):
    # The picture of least squares: noisy points around a line, the fitted
    # line in white, and the residual of each point, the distance the loss
    # measures, in vermilion.
    rng = np.random.default_rng(seed)
    x = np.linspace(0.06, 0.94, n) + rng.uniform(-0.02, 0.02, n)
    y = 0.16 + 0.68 * x + 0.13 * rng.standard_normal(n)
    w = fit_least_squares(np.column_stack([np.ones_like(x), x]), y)
    xx = np.array([0.0, 1.0])

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    ax.vlines(x, w[0] + w[1] * x, y, color=LIGHT, lw=2.6, zorder=2)
    ax.plot(xx, w[0] + w[1] * xx, color="white", lw=3.0, solid_capstyle="round", zorder=3)
    ax.scatter(x, y, s=70, color=SKY, edgecolors=PETROL_DEEP, linewidths=1.0, zorder=4)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0.0, 1.0)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_ml_gd(out, dpi):
    # Gradient descent in a narrow valley: the contours of a stretched bowl
    # in white, the zigzag path in vermilion, the minimum as an amber dot.
    kappa = 12.0
    h = np.array([1.0, kappa])
    w = np.array([3.6, 1.0])
    path = [w.copy()]
    for _ in range(40):
        w = w - 2.0 / (1.0 + kappa) * h * w
        path.append(w.copy())
    path = np.array(path)

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    g1, g2 = np.meshgrid(np.linspace(-4.4, 4.4, 300), np.linspace(-3.3, 3.3, 300))
    J = 0.5 * (g1**2 + kappa * g2**2)
    ax.contour(g1, g2, J, levels=[0.6, 2.5, 6.0, 12.0, 21.0, 34.0], colors="white", linewidths=1.3, alpha=0.6)
    ax.plot(path[:, 0], path[:, 1], color=LIGHT, lw=2.2, marker="o", ms=3.5)
    ax.scatter(0, 0, s=90, color=AMBER, edgecolors=PETROL_DEEP, linewidths=1.2, zorder=4)
    ax.set_xlim(-4.4, 4.4)
    ax.set_ylim(-3.3, 3.3)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_ml_md(out, dpi):
    # A gradient field: the contours of a bowl in white, the gradient at a
    # grid of points in sky blue, and one of the arrows in vermilion.
    A = np.array([[1.0, 0.4], [0.4, 2.0]])

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    g1, g2 = np.meshgrid(np.linspace(-3.2, 3.2, 300), np.linspace(-2.4, 2.4, 300))
    F = 0.5 * (A[0, 0] * g1**2 + 2 * A[0, 1] * g1 * g2 + A[1, 1] * g2**2)
    ax.contour(g1, g2, F, levels=[0.3, 1.2, 2.7, 4.8, 7.5], colors="white", linewidths=1.3, alpha=0.6)
    q1, q2 = np.meshgrid(np.linspace(-2.6, 2.6, 7), np.linspace(-1.8, 1.8, 5))
    u, v = A[0, 0] * q1 + A[0, 1] * q2, A[1, 0] * q1 + A[1, 1] * q2
    ax.quiver(q1, q2, u, v, color=SKY, angles="xy", scale_units="xy", scale=7.5, width=0.009)
    p = np.array([1.3, 0.9])
    g = A @ p
    ax.quiver(p[0], p[1], g[0], g[1], color=LIGHT, angles="xy", scale_units="xy", scale=3.0, width=0.016, zorder=4)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-2.4, 2.4)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_ml_linreg_ex(out, dpi, seed=3, n=14):
    # The exercise on losses in miniature: points around a line, three of them
    # far too high, in amber. The least-squares line, in vermilion, is pulled
    # towards them. The line that follows the bulk of the points is white.
    rng = np.random.default_rng(seed)
    x = np.linspace(0.07, 0.93, n) + rng.uniform(-0.02, 0.02, n)
    clean = 0.12 + 0.42 * x
    y = clean + 0.035 * rng.standard_normal(n)
    bad = np.array([2, 6, 11])
    y[bad] += np.array([0.42, 0.36, 0.3])
    X = np.column_stack([np.ones_like(x), x])
    w = fit_least_squares(X, y)
    good = np.setdiff1d(np.arange(n), bad)
    w_bulk = fit_least_squares(X[good], y[good])
    xx = np.array([0.0, 1.0])

    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    ax.plot(xx, w[0] + w[1] * xx, color=LIGHT, lw=2.6, solid_capstyle="round", zorder=2)
    ax.plot(xx, w_bulk[0] + w_bulk[1] * xx, color="white", lw=3.0, solid_capstyle="round", zorder=3)
    ax.scatter(x[good], y[good], s=70, color=SKY, edgecolors=PETROL_DEEP, linewidths=1.0, zorder=4)
    ax.scatter(x[bad], y[bad], s=90, marker="D", color=AMBER, edgecolors=PETROL_DEEP, linewidths=1.0, zorder=4)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0.0, 1.0)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_ml_cv(out, dpi):
    # Five-fold cross-validation as a staircase: five rows of five blocks, the
    # block that is held out in vermilion and the four that are trained on in
    # sky blue.
    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    k, width, height, gap = 5, 0.62, 0.36, 0.1
    for row in range(k):
        for col in range(k):
            held_out = col == row
            x = (col - (k - 1) / 2) * (width + gap) - width / 2
            y = ((k - 1) / 2 - row) * (height + gap) - height / 2
            ax.add_patch(plt.Rectangle((x, y), width, height, facecolor=LIGHT if held_out else SKY,
                                       alpha=1.0 if held_out else 0.55, lw=0))
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.65, 1.65)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_ml_reg(out, dpi):
    # Regularisation as a choice of shape: the disc of ridge in sky blue, the
    # diamond of the lasso in white, and between them the region of the
    # elastic net in vermilion.
    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    g1, g2 = np.meshgrid(np.linspace(-1.5, 1.5, 500), np.linspace(-1.5, 1.5, 500))
    a1, a2 = np.abs(g1), np.abs(g2)
    ax.contour(g1, g2, g1**2 + g2**2, levels=[1.0], colors=[SKY], linewidths=2.4)
    ax.contour(g1, g2, (0.5 * (a1 + a2) + 0.25 * (g1**2 + g2**2)) / 0.75, levels=[1.0], colors=[LIGHT], linewidths=2.8)
    ax.contour(g1, g2, a1 + a2, levels=[1.0], colors=["white"], linewidths=2.4)
    ax.scatter([1, 0, -1, 0], [0, 1, 0, -1], s=60, color=AMBER, edgecolors=PETROL_DEEP, linewidths=1.0, zorder=4)
    ax.set_aspect("equal")
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.5, 1.5)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_directionality(out, dpi):
    # Direction as a lopsided curve: the cross-covariance of two signals in
    # vermilion, and its mirror image, dashed, in sky blue. The area between
    # the two is what the asymmetry score measures.
    A, S0 = stationary(connectivity(), input_vector(1.4))
    taus = np.linspace(-6.0, 6.0, 601)
    c = cross_cov(A, S0, taus)
    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    ax.fill_between(taus, c, c[::-1], where=c > c[::-1], color=LIGHT, alpha=0.3, lw=0)
    ax.plot([0, 0], [0, 1.08 * c.max()], color="white", lw=1.0, alpha=0.6)
    ax.plot(taus, c[::-1], color=SKY, lw=2.2, ls=(0, (3, 2)))
    ax.plot(taus, c, color=LIGHT, lw=2.8)
    ax.set_xlim(-6.4, 6.4)
    ax.set_ylim(-0.12 * c.max(), 1.2 * c.max())
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_running_benchmark(out, dpi):
    # Problems on the left, as cards with lines of text, each sent to the model
    # (the chip). On the right, one square per answer: filled sky blue for
    # passed, hollow vermilion with a cross for failed, so the two also differ
    # in shape and stay apart in greyscale.
    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    cards = [(-1.5, y) for y in (0.9, 0.0, -0.9)]
    for cx, cy in cards:
        ax.add_patch(
            FancyArrowPatch(
                (cx + 0.5, cy), (-0.52, 0.28 * np.sign(cy)), connectionstyle="arc3,rad=0.0",
                arrowstyle="-|>", mutation_scale=11, color="white", alpha=0.7, lw=1.8, zorder=1,
            )
        )
        ax.add_patch(
            plt.Rectangle((cx - 0.46, cy - 0.25), 0.92, 0.5, facecolor="white", alpha=0.92, lw=0, zorder=2)
        )
        for k, w in enumerate((0.7, 0.52, 0.62)):
            ax.plot([cx - 0.36, cx - 0.36 + w], [cy + 0.12 - 0.12 * k] * 2, color=PETROL, lw=1.6, alpha=0.6, zorder=3)
    _chip(ax, 0.0, 0.0, 0.32, AMBER)
    ax.add_patch(
        FancyArrowPatch((0.5, 0.0), (0.82, 0.0), arrowstyle="-|>", mutation_scale=11,
                        color="white", alpha=0.7, lw=1.8, zorder=1)
    )
    side, step = 0.24, 0.34
    failed = {(1, 0), (3, 2), (0, 3)}
    for row in range(5):
        for col in range(4):
            x = 0.98 + col * step
            y = 0.68 - row * step
            if (col, row) in failed:
                ax.add_patch(
                    plt.Rectangle((x - side / 2, y - side / 2), side, side,
                                  facecolor=PETROL_DEEP, edgecolor=LIGHT, lw=2.2, zorder=2)
                )
                d = 0.055
                ax.plot([x - d, x + d], [y - d, y + d], color=LIGHT, lw=2.0, solid_capstyle="round", zorder=3)
                ax.plot([x - d, x + d], [y + d, y - d], color=LIGHT, lw=2.0, solid_capstyle="round", zorder=3)
            else:
                ax.add_patch(
                    plt.Rectangle((x - side / 2, y - side / 2), side, side,
                                  facecolor=SKY, alpha=0.95, lw=0, zorder=2)
                )
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.65, 1.65)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def cover_ticket_routing_api(out, dpi):
    # A line of tickets waits at a gate, one passes at a time to the model
    # (the chip). Below, the waiting time for 1, 2, 4 and 8 clients as bars
    # that double. The gate is vermilion and the bars are sky blue; they also
    # differ in shape, so nothing depends on colour alone.
    fig = plt.figure(figsize=SIZE)
    ax = banner_axes(fig)
    y = 0.85
    for cx in (-1.75, -1.15, -0.55):
        ax.add_patch(plt.Rectangle((cx - 0.24, y - 0.2), 0.48, 0.4, facecolor="white", alpha=0.92, lw=0, zorder=2))
        for k, w in enumerate((0.34, 0.24, 0.3)):
            ax.plot([cx - 0.17, cx - 0.17 + w], [y + 0.1 - 0.1 * k] * 2, color=PETROL, lw=1.4, alpha=0.6, zorder=3)
    gate = 0.08
    for y0, y1 in ((y + 0.26, y + 0.62), (y - 0.62, y - 0.26)):
        ax.plot([gate, gate], [y0, y1], color=LIGHT, lw=5, solid_capstyle="round", zorder=3)
    ax.add_patch(
        FancyArrowPatch((-0.2, y), (0.72, y), arrowstyle="-|>", mutation_scale=12,
                        color="white", alpha=0.8, lw=1.8, zorder=1)
    )
    _chip(ax, 1.35, y, 0.34, AMBER)
    base, width = -1.45, 0.42
    for k, height in enumerate((0.13, 0.26, 0.52, 1.04)):
        x = -1.55 + 0.95 * k
        ax.add_patch(plt.Rectangle((x, base), width, height, facecolor=SKY, alpha=0.95, lw=0, zorder=2))
    ax.plot([-1.75, 1.95], [base, base], color="white", lw=1.2, alpha=0.6, zorder=1)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.65, 1.65)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


COVERS = {
    "euler": ("euler-maruyama-cover.png", cover_euler_maruyama),
    "infomeasure": ("infomeasure-cover.png", cover_infomeasure),
    "lenet": ("lenet-web-app-cover.png", cover_lenet),
    "ml-intro": ("ml-intro-cover.png", cover_ml_intro),
    "devops": ("devops-cover.png", cover_devops),
    "devops-voting": ("devops-voting-cover.png", cover_devops_voting),
    "ticket-routing": ("ticket-routing-cover.png", cover_ticket_routing),
    "local-llm-stack": ("local-llm-stack-cover.png", cover_local_llm_stack),
    "mcp-metabase": ("local-llms-metabase-mcp-cover.png", cover_local_llms_metabase_mcp),
    "benchmark": ("running-a-code-benchmark-cover.png", cover_running_benchmark),
    "routing-api": ("ticket-routing-api-cover.png", cover_ticket_routing_api),
    "ml-linreg": ("ml-linreg-cover.png", cover_ml_linreg),
    "ml-md": ("ml-md-cover.png", cover_ml_md),
    "ml-gd": ("ml-gd-cover.png", cover_ml_gd),
    "ml-linreg-ex": ("ml-linreg-ex-cover.png", cover_ml_linreg_ex),
    "ml-cv": ("ml-cv-cover.png", cover_ml_cv),
    "ml-reg": ("ml-reg-cover.png", cover_ml_reg),
    "directionality": ("directionality-cover.png", cover_directionality),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", choices=sorted(COVERS), default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for key, (name, draw) in COVERS.items():
        if args.only and key != args.only:
            continue
        out = args.out_dir / name
        draw(out, args.dpi)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
