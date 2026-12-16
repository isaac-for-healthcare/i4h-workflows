#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the December 2026 catheter navigation 256 px Nsight summary PNG.

Requires Matplotlib and the original saved capture extracts and benchmarks; this
is a historical report, not a plotter for arbitrary new Nsight captures. Labels,
revision IDs, and comparison stages describe those original measurements.

Usage:
    python3 scripts/nsight_profile_png_256.py /path/to/20261211_nsys256 \
        --output /tmp/catheter-nsight-profile-256.png

The run directory must contain rl256_guidance_{on,off}_{1,16,64}/, each with
nsys_extract.json and nsys/stats_{cuda_api_sum,nvtx_pushpop_sum}.csv. Its parent
must also contain the original 20261210_render_levers, 20261210_guidance_switch,
and 20261210_demo256 benchmark directories. Raw data is not bundled here.
"""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("run_dir", help="original 20261211_nsys256 capture directory")
parser.add_argument("--output", help="output PNG path (default: inside run_dir)")
args = parser.parse_args()
HERE = os.path.abspath(args.run_dir)
RUNS = os.path.dirname(HERE)
OUT = os.path.abspath(args.output) if args.output else os.path.join(HERE, "catheter-nsight-profile-256.png")
WORLDS = (1, 16, 64)
STEPS = 30


def capture(variant, worlds):
    folder = os.path.join(HERE, f"rl256_guidance_{variant}_{worlds}")
    with open(os.path.join(folder, "nsys_extract.json"), encoding="utf-8") as stream:
        d = json.load(stream)
    with open(os.path.join(folder, "nsys", "stats_cuda_api_sum.csv"), encoding="utf-8", newline="") as stream:
        d["api"] = {
            r["Name"].split("_v")[0]: (int(r["Num Calls"]) / STEPS, int(r["Total Time (ns)"]) / STEPS / 1e6)
            for r in csv.DictReader(stream)
        }
    with open(os.path.join(folder, "nsys", "stats_nvtx_pushpop_sum.csv"), encoding="utf-8", newline="") as stream:
        d["ranges"] = {
            r["Range"].lstrip(":"): (int(r["Instances"]), int(r["Total Time (ns)"]) / int(r["Instances"]) / 1e6)
            for r in csv.DictReader(stream)
        }
    return d


cap = {(v, w): capture(v, w) for v in ("on", "off") for w in WORLDS}


def bench(path):
    with open(os.path.join(RUNS, path), encoding="utf-8") as stream:
        return json.load(stream)["mean_ms"]["control_loop_s"]


levers = "20261210_render_levers"
stages = [
    ("256 px (#383)", [bench(f"{levers}/r256_base_{w}.json") for w in WORLDS], "#d8dee4"),
    ("+ DSA off, hw sampling (#392)", [bench(f"{levers}/r256_hw_nodsa_{w}.json") for w in WORLDS], "#8c959f"),
    ("+ fused CR (physics #86)", [bench(f"20261210_guidance_switch/rl256_base_{w}.json") for w in WORLDS], "#0969da"),
    (
        "+ no guidance strokes (#395)",
        [bench(f"20261210_guidance_switch/rl256_noguide_{w}.json") for w in WORLDS],
        "#1a7f37",
    ),
]
demo256 = [bench(f"20261210_demo256/demo256_{w}.json") for w in WORLDS]
now = stages[-1][1]

INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
RED, ORANGE, GREY, BLUE, GREEN, PURPLE, PALE = (
    "#cf222e",
    "#bc4c00",
    "#8c959f",
    "#0969da",
    "#1a7f37",
    "#8250df",
    "#d8dee4",
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)

fig = plt.figure(figsize=(16, 37), dpi=110)
gs = GridSpec(
    11,
    2,
    figure=fig,
    height_ratios=[0.25, 0.55, 1.3, 1.3, 1.15, 0.6, 0.5, 1.2, 0.85, 0.6, 0.2],
    hspace=0.95,
    wspace=0.3,
    left=0.09,
    right=0.97,
    top=0.985,
    bottom=0.01,
)

ax = fig.add_subplot(gs[0, :])
ax.axis("off")
ax.text(0, 0.95, "Catheter navigation at 256 px: RL configuration, Nsight profile", fontsize=22, weight="bold")
ax.text(
    0,
    0.5,
    "endoluminal_navigation, numerical solver, patient twin s0011, Slang fluoroscopy on CUDA at 256 px, "
    "hardware sampling, no DSA march (the RL profile's rendering).",
    fontsize=11,
    color=MUTED,
)
ax.text(
    0,
    0.2,
    "GB300, Nsight Systems 2025.6.3, 5 warmup + 30 captured steps per capture, CUDA graph node tracing. "
    "Captures at 1 / 16 / 64 envs, guidance strokes on and off.",
    fontsize=11,
    color=MUTED,
)
ax.text(
    0,
    -0.1,
    "Tree: workflows main + #395 (d7a9967), physics 9e18537 + #86 (943fafb), sensor #106 (664a11c). "
    "Step times in cards and scaling come from the un-profiled benchmark.",
    fontsize=11,
    color=MUTED,
)

ax = fig.add_subplot(gs[1, :])
ax.axis("off")
off64, on64 = cap[("off", 64)], cap[("on", 64)]
cards = [
    (f"{now[2]:.1f} ms", "RL step at 64 envs", GREEN, f"was {stages[2][1][2]:.1f} ms before #395"),
    (f"{64e3 / now[2]:,.0f}", "Env-steps/s at 64 envs", GREEN, f"was {64e3 / stages[0][1][2]:.0f} at 256 px start"),
    (f"{1e3 / now[2]:.1f}", "FPS per env at 64 envs", GREEN, f"was {1e3 / stages[0][1][2]:.1f}"),
    (f"{now[0]:.1f} ms", "RL step at 1 env", GREEN, f"{1e3 / now[0]:.0f} FPS; was {stages[0][1][0]:.1f} ms"),
    (
        f"{100 * off64['gpu_busy_ms'] / off64['step_ms']:.0f}%",
        "GPU busy, 64-env render step",
        ORANGE,
        f"{off64['gpu_busy_ms']:.0f} of {off64['step_ms']:.0f} ms; was "
        f"{100 * on64['gpu_busy_ms'] / on64['step_ms']:.0f}%",
    ),
    (
        f"{off64['api']['cudaStreamSynchronize'][0]:.0f}",
        "Stream syncs per step, 64 envs",
        ORANGE,
        f"{cap[('off', 1)]['api']['cudaStreamSynchronize'][0]:.1f} at 1 env",
    ),
]
for i, (value, label, color, before) in enumerate(cards):
    x = i / len(cards)
    ax.text(x, 0.62, value, fontsize=24, weight="bold", color=color)
    ax.text(x, 0.32, label, fontsize=10.5, color=MUTED)
    ax.text(x, 0.12, before, fontsize=10, color=GREY, style="italic")
ax.text(
    0,
    -0.12,
    f"At 256 px the RL step at 64 envs went from {stages[0][1][2]:.0f} to {now[2]:.0f} ms "
    f"({stages[0][1][2] / now[2]:.1f}x). Frames render on every second step. With the strokes gone, a 64-env "
    f"render step is {off64['render_median_ms']:.0f} ms and a physics-only step {off64['plain_median_ms']:.0f} ms;"
    "\nthe GPU is still idle over half of the render step, waiting on host work in the cine filters, the catheter "
    "stage and per-environment syncs.",
    fontsize=11,
    color=ORANGE,
    va="top",
)

GROUPS = [
    ("Rod solve (cyclic reduction)", ["Rod solve"], RED),
    ("Containment", ["Containment"], ORANGE),
    ("Other physics kernels", ["Vessel rod PBD", "Rod assembly", "Other physics", "Other PyTorch"], GREY),
    (
        "Fluoroscopy kernels",
        ["Fluoroscopy DRR", "Percentile", "Fluoroscopy catheter", "Fluoroscopy filters", "Fluoroscopy other"],
        BLUE,
    ),
]
SPANS = [
    ("fluoroscopy.overlays", "strokes", PURPLE),
    ("fluoroscopy.cine", "cine", BLUE),
    ("fluoroscopy.catheter", "catheter", ORANGE),
]


def timeline_panel(ax, d, title, xmax, show_legend=False):
    bin_ms = d["bin_ms"]
    fluoro = next((r for r in d["nvtx"] if r["name"] == "fluoroscopy.update"), None)
    timeline = []
    for i, b in enumerate(d["timeline"]):
        b = dict(b)
        if fluoro and i * bin_ms >= fluoro["start_ms"] - bin_ms:
            for key in ("Other physics", "Other PyTorch"):
                if key in b:
                    b["Fluoroscopy other"] = b.get("Fluoroscopy other", 0.0) + b.pop(key)
        timeline.append(b)
    x = [i * bin_ms for i in range(len(timeline))]
    bottom = [0.0] * len(x)
    for name, members, color in GROUPS:
        values = [min(100.0, 100 * sum(b.get(m, 0) for m in members) / bin_ms) for b in timeline]
        ax.bar(x, values, width=bin_ms * 0.9, bottom=bottom, color=color, label=name, align="edge")
        bottom = [a + b for a, b in zip(bottom, values, strict=False)]
    if fluoro:
        ax.annotate(
            "", xy=(0, 112), xytext=(fluoro["start_ms"], 112), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8)
        )
        ax.text(fluoro["start_ms"] / 2, 115, "4 physics substeps", ha="center", fontsize=9, color=MUTED)
    for name, label, color in SPANS:
        for r in d["nvtx"]:
            if r["name"] == name and r["duration_ms"] > 1.0:
                ax.axvspan(r["start_ms"], r["start_ms"] + r["duration_ms"], ymin=0.9, ymax=0.935, color=color)
                ax.text(
                    r["start_ms"] + r["duration_ms"] / 2,
                    103,
                    f"{label} {r['duration_ms']:.0f}",
                    ha="center",
                    fontsize=8.5,
                    color=color,
                )
    ax.set_ylim(0, 125)
    ax.set_xlim(0, xmax)
    ax.set_title(title, loc="left", fontsize=12, weight="bold")
    ax.set_xlabel("Time from start of env.step (ms)")
    ax.set_ylabel("Share of bin busy (%)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if show_legend:
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncol=4, frameon=False, fontsize=9)


sub = gs[2, :].subgridspec(1, 2, wspace=0.12)
timeline_panel(fig.add_subplot(sub[0]), on64, f"64 envs, strokes on: render step ({on64['step_ms']:.0f} ms)", 125, True)
ax = fig.add_subplot(sub[1])
timeline_panel(ax, off64, f"64 envs, strokes off (#395): render step ({off64['step_ms']:.0f} ms)", 125)
ax.text(
    0,
    -0.15,
    "Bars are GPU kernel time; the coloured strips mark host ranges. The 50 ms strokes gap is gone; the\n"
    "cine filters and the catheter stage are now the long host stretches with an idle GPU.",
    transform=ax.transAxes,
    fontsize=9.5,
    color=MUTED,
    va="top",
)

sub = gs[3, :].subgridspec(1, 2, wspace=0.12)
for i, w in enumerate((1, 16)):
    d = cap[("off", w)]
    a = fig.add_subplot(sub[i])
    timeline_panel(a, d, f"{w} env{'s' if w > 1 else ''}, strokes off: render step ({d['step_ms']:.0f} ms)", 60)
    note = (
        "One env: the rod solve (red) is the largest block; one thread block per env leaves the GPU half idle."
        if w == 1
        else "16 envs: physics fills the first 25 ms; fluoroscopy adds 11 ms, 4 of it cine on the host."
    )
    a.text(0, -0.15, note, transform=a.transAxes, fontsize=9.5, color=MUTED, va="top")

ax = fig.add_subplot(gs[4, 0])


def breakdown(d):
    fam, rng = d["family_mean_ms"], d["ranges"]
    renders = rng["fluoroscopy.update"][0] and rng.get("fluoroscopy.cine", (0, 0))[0] / STEPS
    physics_gpu = sum(
        fam.get(k, 0) for k in ("Rod solve", "Containment", "Vessel rod PBD", "Rod assembly", "Other physics")
    )
    fluoro = rng["fluoroscopy.update"][1] * rng["fluoroscopy.update"][0] / STEPS
    parts = {
        "Physics kernels": physics_gpu,
        "Fluoroscopy": fluoro,
        "- strokes": rng.get("fluoroscopy.overlays", (0, 0))[1] * renders,
        "- cine": rng.get("fluoroscopy.cine", (0, 0))[1] * renders,
        "- catheter": rng.get("fluoroscopy.catheter", (0, 0))[1] * renders,
        "Control": rng["catheter.control"][1] * rng["catheter.control"][0] / STEPS,
    }
    parts["Host + syncs"] = d["mean_step_ms"] - physics_gpu - fluoro - parts["Control"]
    return parts


b_on, b_off = breakdown(on64), breakdown(off64)
cats = list(b_off)[::-1]
ys = range(len(cats))
colors = {"Physics kernels": RED, "Fluoroscopy": BLUE, "- strokes": PURPLE, "Host + syncs": GREEN}
ax.barh([y + 0.2 for y in ys], [b_on[c] for c in cats], height=0.38, color=PALE, label="Strokes on")
ax.barh(
    [y - 0.2 for y in ys],
    [b_off[c] for c in cats],
    height=0.38,
    color=[colors.get(c, GREY) for c in cats],
    label="Strokes off (#395)",
)
for y, c in zip(ys, cats, strict=False):
    ax.text(b_off[c] + 0.4, y - 0.2, f"{b_off[c]:.1f} ms", va="center", fontsize=9.5, weight="bold")
    ax.text(b_on[c] + 0.4, y + 0.2, f"{b_on[c]:.1f}", va="center", fontsize=8.5, color=GREY)
ax.set_yticks(list(ys))
ax.set_yticklabels(cats)
ax.set_xlim(0, 45)
ax.set_title("Where the time goes, 64 envs (mean ms per step)", loc="left", fontsize=13, weight="bold")
ax.set_xlabel(
    f"Profiled mean step: strokes on {on64['mean_step_ms']:.1f} ms, off {off64['mean_step_ms']:.1f} ms "
    "(Nsight adds ~8 ms)"
)
ax.legend(loc="lower right", frameon=False)
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)

ax = fig.add_subplot(gs[4, 1])
for (v, w), color, label in [
    (("on", 64), PALE, "64 envs, strokes on"),
    (("off", 64), GREEN, "64 envs, strokes off"),
    (("off", 16), BLUE, "16 envs, strokes off"),
    (("off", 1), GREY, "1 env, strokes off"),
]:
    ax.plot(range(1, STEPS + 1), cap[(v, w)]["durations_ms"], color=color, lw=1.4, marker="o", ms=3, label=label)
ax.set_xlim(0, STEPS + 1)
ax.set_ylim(0, 130)
ax.set_title("Step time across each capture", loc="left", fontsize=13, weight="bold")
ax.set_xlabel("Captured step")
ax.set_ylabel("env.step duration (ms)")
ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
ax.grid(color=GRID, lw=0.5)
ax.text(
    0,
    -0.17,
    "Steps alternate: a frame renders on every second step.\nRender / physics-only medians at 64 envs: "
    f"{on64['render_median_ms']:.0f} / {on64['plain_median_ms']:.0f} ms with strokes, "
    f"{off64['render_median_ms']:.0f} / {off64['plain_median_ms']:.0f} ms without.",
    transform=ax.transAxes,
    fontsize=9.5,
    color=MUTED,
    va="top",
)


def table(axis, title, headers, rows, widths, colors=None, scale=1.7):
    axis.axis("off")
    axis.set_title(title, loc="left", fontsize=13, weight="bold")
    t = axis.table(cellText=rows, colLabels=headers, colWidths=widths, loc="upper left", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(9.2)
    t.scale(1, scale)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f6f8fa")
        elif colors and colors[r - 1] and c == 0:
            cell.set_text_props(color=colors[r - 1], weight="bold")


def api_cell(w, name):
    calls, ms = cap[("off", w)]["api"].get(name, (0, 0))
    return f"{calls:.1f} / {ms:.2f}"


api_names = [
    ("cudaStreamSynchronize", "cudaStreamSynchronize"),
    ("cuStreamSynchronize", "cuStreamSync (Fabric)"),
    ("cudaLaunchKernel", "cudaLaunchKernel"),
    ("cudaMemcpyAsync", "cudaMemcpyAsync"),
    ("cudaGraphLaunch", "cudaGraphLaunch"),
]
table(
    fig.add_subplot(gs[5, 0]),
    "Host CUDA API per step, strokes off (count / host ms)",
    ["Call", "1 env", "16 envs", "64 envs"],
    [[label] + [api_cell(w, name) for w in WORLDS] for name, label in api_names],
    [0.34, 0.22, 0.22, 0.22],
    colors=[ORANGE, ORANGE, None, None, None],
    scale=1.6,
)


def range_row(name, label, gpu):
    on = on64["ranges"].get(name, (0, 0))[1]
    off = off64["ranges"].get(name, (0, 0))[1]
    return [label, f"{on:.1f}", f"{off:.1f}", gpu]


fam = off64["family_ms"]
table(
    fig.add_subplot(gs[5, 1]),
    "Fluoroscopy host ranges per render, 64 envs (ms)",
    ["Range", "Strokes on", "Strokes off", "GPU kernels in it"],
    [
        range_row("fluoroscopy.overlays", "Guidance strokes", "none (PIL on host)"),
        range_row("fluoroscopy.cine", "Cine filters", f"{fam.get('Fluoroscopy filters', 0):.2f}"),
        range_row("fluoroscopy.catheter", "Catheter integral", f"{fam.get('Fluoroscopy catheter', 0):.2f}"),
        range_row("fluoroscopy.drr", "DRR march (queue)", f"{fam.get('Fluoroscopy DRR', 0):.2f}"),
        range_row("fluoroscopy.display", "Display mapping", "small"),
    ],
    [0.3, 0.2, 0.2, 0.3],
    colors=[PURPLE, BLUE, ORANGE, None, None],
    scale=1.6,
)

physics_means = [cap[("off", w)]["family_mean_ms"] for w in WORLDS]
table(
    fig.add_subplot(gs[6, :]),
    "Physics GPU kernel time per step by env count, strokes off (ms)",
    ["Family", "1 env", "16 envs", "64 envs", "Reading"],
    [
        ["Rod solve (fused CR, #86)"]
        + [f"{means['Rod solve']:.2f}" for means in physics_means]
        + ["flat: one block per env runs in parallel; per-row math on one thread is the floor"],
        ["Containment (32-lane search)"]
        + [f"{means['Containment']:.2f}" for means in physics_means]
        + ["grows 4x from 1 to 64 envs: the next physics kernel to fuse or batch"],
        ["Rod assembly + vessel PBD"]
        + [f"{means['Rod assembly'] + means['Vessel rod PBD']:.2f}" for means in physics_means]
        + ["launch-bound, ~5 launches x 64 per step"],
        ["Other physics"] + [f"{means['Other physics']:.2f}" for means in physics_means] + ["many small kernels"],
    ],
    [0.22, 0.1, 0.1, 0.1, 0.48],
    colors=[RED, ORANGE, GREY, GREY],
    scale=1.6,
)

ax = fig.add_subplot(gs[7, 0])
envs = ["1 env", "16 envs", "64 envs"]
width = 0.2
for k, (name, values, color) in enumerate(stages):
    xs = [i + (k - 1.5) * width for i in range(len(envs))]
    ax.bar(xs, values, width=width * 0.95, color=color, label=name)
    for x, v in zip(xs, values, strict=False):
        ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
ax.plot(
    [i for i in range(len(envs))],
    demo256,
    ls="none",
    marker="_",
    ms=40,
    mew=2,
    color=RED,
    label="demo config at 256 px (DSA on)",
)
for i in range(len(envs)):
    ax.text(i, 122, f"{stages[0][1][i] / now[i]:.2f}x", ha="center", fontsize=10.5, weight="bold", color=GREEN)
ax.set_ylim(0, 130)
ax.set_xticks(range(len(envs)))
ax.set_xticklabels(envs)
ax.set_ylabel("ms per control step")
ax.set_title("RL step at 256 px, change by change (benchmark)", loc="left", fontsize=13, weight="bold")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=9, ncol=2)
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)

rows = []
for i, w in enumerate(WORLDS):
    rows.append(
        [str(w)]
        + [f"{s[1][i]:.1f} ms\n{w * 1e3 / s[1][i]:,.0f} steps/s" for s in stages]
        + [f"{demo256[i]:.1f} ms\n{w * 1e3 / demo256[i]:,.0f} steps/s"]
    )
table(
    fig.add_subplot(gs[7, 1]),
    "Step and env-steps/s at 256 px",
    ["Envs", "256 px\n(#383)", "+ #392", "+ physics\n#86", "+ #395", "Demo 256\n(DSA on)"],
    rows,
    [0.08, 0.184, 0.184, 0.184, 0.184, 0.184],
    scale=3.3,
)

table(
    fig.add_subplot(gs[8, :]),
    "What is left at 256 px, from this profile (largest first at 64 envs)",
    ["Opportunity", "Evidence (64 envs, strokes off)", "Expected / next step", "Owner / risk"],
    [
        [
            "Batch the cine filters across envs",
            f"cine {off64['ranges']['fluoroscopy.cine'][1]:.1f} ms host per render, "
            f"{fam.get('Fluoroscopy filters', 0):.2f} ms GPU",
            "~5 ms per step (half the cine range)",
            "workflows; bit-identical",
        ],
        [
            "Remove per-env stream syncs",
            f"{off64['api']['cudaStreamSynchronize'][0]:.0f} syncs/step vs "
            f"{cap[('off', 1)]['api']['cudaStreamSynchronize'][0]:.1f} at 1 env (~5 per env)",
            "find the per-env reads; ~4-8 ms",
            "workflows / Arena",
        ],
        [
            "Catheter stage now waits on the march",
            f"{off64['ranges']['fluoroscopy.catheter'][1]:.1f} ms host (3.5 with "
            f"strokes), DRR {fam.get('Fluoroscopy DRR', 0):.1f} ms GPU",
            "overlap the march with cine prep; ~1-3 ms",
            "workflows; the strokes used to hide it",
        ],
        [
            "Overlap rendering with physics",
            f"render step {off64['render_median_ms']:.0f} ms, GPU busy " f"{off64['gpu_busy_ms']:.0f} ms",
            "~1.3x at 64 envs (estimate)",
            "one-step observation lag",
        ],
        [
            "Containment kernel",
            f"{off64['family_mean_ms']['Containment']:.1f} ms, 4x its 1-env cost",
            "fuse into the rod iteration",
            "physics; same-math rewrite",
        ],
        [
            "Split a CR row across threads",
            f"rod solve {cap[('off', 1)]['family_mean_ms']['Rod solve']:.1f} ms at every " "env count",
            "2-4 ms at all env counts (estimate)",
            "physics; numerics order changes",
        ],
        [
            "Fabric syncs",
            f"2 per step, {off64['api']['cuStreamSynchronize'][1]:.0f} ms (mostly waiting on physics)",
            "shrinks as GPU work shrinks",
            "Isaac Lab; measure after the above",
        ],
    ],
    [0.25, 0.32, 0.25, 0.18],
    colors=[BLUE, ORANGE, ORANGE, GREY, RED, RED, GREY],
    scale=1.75,
)

table(
    fig.add_subplot(gs[9, :]),
    "256 px changes: status",
    ["Change", "Mechanism", "Measured effect at 64 envs", "Status"],
    [
        [
            "256 px for RL (#383)",
            "RL profiles set fluoro_resolution 256",
            "583.7 -> 108.8 ms vs 1024 px",
            "Merged; needs a 256 px checkpoint",
        ],
        [
            "No DSA march, hardware sampling (#392)",
            "one march per frame, texture-filtered",
            "108.8 -> 93.9 ms",
            "Merged",
        ],
        ["Fused cyclic reduction (physics #86)", "one thread block per env", "93.9 -> 74.5 ms", "Open"],
        [
            "No guidance strokes under RL (#395)",
            "skip PIL strokes only guidance views carry",
            "74.5 -> 51.9 ms",
            "Open; rgb bit-identical",
        ],
    ],
    [0.28, 0.32, 0.2, 0.2],
    colors=[GREEN, GREEN, BLUE, BLUE],
    scale=2.0,
)

ax = fig.add_subplot(gs[10, :])
ax.axis("off")
ax.text(
    0,
    0.9,
    "Captures: profile_render_levers.py --nsys (no timing syncs), 30 steps after 5 warmup; Nsight adds ~5-8 "
    "ms per step at 64 envs, so card and scaling numbers use the un-profiled 40-step benchmark.\nRaw reports on the "
    "GB300: perf-catheter-20261207/runs/endoluminal_navigation/20261211_nsys256/. Extracts and stats: "
    "runs/endoluminal_navigation/20261211_nsys256/.",
    fontsize=10.5,
    color=MUTED,
    va="top",
    linespacing=1.6,
)

fig.savefig(OUT, facecolor="white")
print(OUT)
