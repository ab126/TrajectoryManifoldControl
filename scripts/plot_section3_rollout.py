"""Render the Section 3 one-step trajectory manifold with NumPy and Matplotlib."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d


DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "docs/visualization/section3/one_step_rollout.pdf"
)


def next_state(u, x):
    return 2 * (1 - u**2) * x


def admissible_path(s):
    t = 1 - s
    return np.array([t, t, next_state(t, t)])


def render(output):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(5.25, 4.25))
    ax = fig.add_axes([0.07, 0.04, 0.83, 0.85], projection="3d",
                      computed_zorder=False)
    ax.set_proj_type("ortho")
    ax.view_init(elev=23, azim=-63)
    ax.set_box_aspect((1.32, 1.08, 1.53))
    ax.set(xlim=(-0.35, 1.25), ylim=(-0.23, 1.25), zlim=(-1.45, 2.45),
           xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], zticks=[-1, 0, 1, 2],
           xlabel=r"$u_0$", ylabel=r"$x_0$", zlabel=r"$x_1$")
    ax.tick_params(pad=0, labelsize=8, colors="#46515b")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.labelpad = 1
        axis.pane.set_facecolor("#f7f8fa")
        axis.pane.set_edgecolor("#e3e8ec")
        axis.line.set_color("#aeb8c0")

    surface_color = "#b8c9d7"
    slice_color = "#a34e0b"
    path_color = "#006b79"
    chord_color = "#414956"
    u_samples = np.linspace(-0.33, 1.22, 301)
    u, x = np.meshgrid(np.linspace(-0.33, 1.22, 35),
                       np.linspace(-0.20, 1.19, 24))
    ax.plot_surface(u, x, next_state(u, x), color=surface_color, shade=False,
                    edgecolor="#c3cfd8", linewidth=0.24, alpha=0.29, zorder=1)
    ax.plot(u_samples, np.ones_like(u_samples), next_state(u_samples, 1),
            color=slice_color, linewidth=1.6, zorder=3)
    plan, reference = admissible_path(0), admissible_path(1)
    ax.plot(*np.column_stack((plan, reference)), color=chord_color,
            linewidth=1.05, linestyle=(0, (4, 3)), zorder=2)
    path = admissible_path(np.linspace(0, 1, 401))
    ax.plot(*path, color=path_color, linewidth=2.5, zorder=4)

    for point, color in ((plan, slice_color), (reference, path_color)):
        ax.plot(*point[:, None], marker="o", markersize=6.3, color=color,
                markeredgecolor="white", markeredgewidth=0.9, zorder=6)

    # Project two nearby path points to align the arrowhead with the visible
    # curve in the direction of increasing s.
    fig.canvas.draw()

    def project(point):
        return proj3d.proj_transform(*point, ax.get_proj())[:2]

    ax.annotate("", xy=project(admissible_path(0.56)),
                xytext=project(admissible_path(0.50)),
                arrowprops={"arrowstyle": "-|>", "color": path_color,
                            "lw": 1.1, "mutation_scale": 15,
                            "shrinkA": 0, "shrinkB": 0}, zorder=5)
    ax.annotate(r"$\mathbf{w}$", xy=project(plan), xytext=(8, 1),
                textcoords="offset points", color=slice_color,
                ha="left", va="center", fontsize=12, zorder=7)
    ax.annotate(r"$\mathbf{w}_{\mathrm{ref}}$", xy=project(reference),
                xytext=(-8, -1), textcoords="offset points", color=path_color,
                ha="right", va="center", fontsize=12, zorder=7)

    handles = [
        Patch(facecolor=surface_color, edgecolor="#a4b6c4", alpha=0.55,
              label=r"Rollout surface $\mathfrak{B}_1^+$"),
        Line2D([], [], color=slice_color, lw=1.6,
               label=r"Measured slice $x_0=\bar{x}=1$"),
        Line2D([], [], color=path_color, lw=2.5,
               label=r"Admissible path $\gamma$"),
        Line2D([], [], color=chord_color, lw=1.05, linestyle=(0, (4, 3)),
               label="Straight chord"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.98),
               ncol=2, frameon=False, columnspacing=2.4, handlelength=2.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "One-step rollout manifold",
                                 "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output path (defaults to the manuscript figure PDF).")
    render(parser.parse_args().output)
