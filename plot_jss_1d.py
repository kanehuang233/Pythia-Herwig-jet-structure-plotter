#!/usr/bin/env python3
"""Pythia vs Herwig 1D distributions from the jet-substructure skim (skim_jss_to_json.C).

Inputs are skim JSON files, given per generator:
  --pythia P1.json P2.json ...   solid lines
  --herwig H1.json H2.json ...   dashed lines
The k-th Pythia file and the k-th Herwig file are one sample point (the same
model parameters) and share a colour, so give both lists in the same order.
Either list may be left out or be shorter than the other. The pairing is
printed before plotting.

Legend: the line style marks the generator (names set by --pythia-label and
--herwig-label) and the colour marks the sample point (names set by --labels;
the default is the file name, with the LambdaNPHV_X_mpiLambda_Y scan names
shortened).

Each variable gets one figure. --ratio adds a ratio panel, meant for a few
sample points, e.g. one Pythia file and its Herwig counterpart:
  - with both generators: Herwig / Pythia for every sample point that has both;
  - with one generator: every file over the first file of the figure ("ref.").
At most --per-figure sample points share a figure (default and maximum 8, the
number of palette colours); more points are split over numbered figures
(mass_1.pdf, mass_2.pdf, ...), and every variable uses the same split.

Normalisation (--norm):
  jets    1/N_jets dN/dx, where N_jets counts every jet that passes the cuts,
          including jets outside the plotted range (shape comparison).
  events  1/N_events dN/dx, where N_events is the file's n_events_read
          (keeps differences in the number of jets per event).
Error bars are Poisson sqrt(N); ratio error bars combine both histograms'
uncertainties, treating the samples as independent.

A jet whose value of a variable is the skim's invalid value (-1) is skipped for
that variable only and counted in the printed summary. Eta and phi, where -1 is
a valid value, are never skipped.

Example:
  python3 plot_jss_1d.py \\
      --pythia pythia/model_a.json pythia/model_b.json \\
      --herwig herwig/model_a.json herwig/model_b.json \\
      --labels "model a" "model b" --outdir plots/
"""
import argparse
import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# label, (low, high, nbins), log y by default
VARIABLES = {
    "pt":     (r"Jet $p_{T}$ [GeV]",                (200., 1200., 50), True),
    "eta":    (r"Jet $\eta$",                       (-5., 5., 50),     False),
    "mass":   (r"Jet mass $m$ [GeV]",               (0., 300., 60),    False),
    "msd":    (r"Soft-drop mass $m_{SD}$ [GeV]",    (0., 300., 60),    False),
    "rho":    (r"$\rho = m^{2}/(p_{T}R)^{2}$",      (0., 0.3, 60),     False),
    "nconst": (r"Number of constituents",          (-0.5, 199.5, 50), False),
    "lha":    (r"LHA $\lambda^{1}_{0.5}$",          (0., 0.8, 40),     False),
    "c2":     (r"$C_{2}^{(\beta=1)}$",              (0., 0.6, 60),     False),
    "tau21":  (r"$\tau_{21} = \tau_{2}/\tau_{1}$",  (0., 1., 50),      False),
    "tau32":  (r"$\tau_{32} = \tau_{3}/\tau_{2}$",  (0., 1., 50),      False),
}
DEFAULT_VARIABLES = ["mass", "msd", "lha", "c2", "tau21", "tau32"]
GEV_VARIABLES = {"pt", "mass", "msd"}
SIGNED_VARIABLES = {"eta", "phi"}
# Settings that may differ between files without making the comparison invalid.
PER_FILE_SETTINGS = {"input", "max_events"}

GENERATORS = ["pythia", "herwig"]
LINESTYLES = {"pythia": "-", "herwig": "--"}
# Categorical order of the reference palette (adjacent pairs pass the
# colour-vision-deficiency checks); a sample point keeps its colour in every figure.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Line widths in points: histogram and ratio lines, their error bars.
LINE_WIDTH, ERROR_WIDTH = 0.9, 0.6
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK})


def parse_args():
    parser = argparse.ArgumentParser(
        description="Overlay Pythia and Herwig 1D jet-substructure distributions "
                    "from skim_jss_to_json.C outputs.")
    parser.add_argument("--pythia", nargs="+", default=[], metavar="JSON",
                        help="Pythia skim files (solid lines).")
    parser.add_argument("--herwig", nargs="+", default=[], metavar="JSON",
                        help="Herwig skim files (dashed lines), in the same sample order as --pythia.")
    parser.add_argument("--labels", nargs="+",
                        help="One legend label per sample point (default: from the file name).")
    parser.add_argument("--pythia-label", default="Pythia", help="Legend name of the Pythia files.")
    parser.add_argument("--herwig-label", default="Herwig", help="Legend name of the Herwig files.")
    parser.add_argument("--outdir", required=True, help="Output directory for the plots.")
    parser.add_argument("--prefix", default="", help="Prefix for the output file names.")
    parser.add_argument("--formats", nargs="+", default=["pdf"], help="Output formats, e.g. pdf png.")
    parser.add_argument("--variables", nargs="+", default=DEFAULT_VARIABLES,
                        help=f"Variables to plot (default: {' '.join(DEFAULT_VARIABLES)}). "
                             f"Predefined binning: {' '.join(VARIABLES)}; any other JSON field "
                             "gets a range from its 0.5-99.5 percentiles.")
    parser.add_argument("--binning", action="append", default=[], metavar="VAR=LOW,HIGH,NBINS",
                        help="Override the binning of one variable; repeat for several.")
    parser.add_argument("--norm", choices=["jets", "events"], default="jets",
                        help="Normalise to the number of jets (shape) or of events.")
    parser.add_argument("--ptmin", type=float, help="Extra jet pT cut [GeV], on top of the skim's.")
    parser.add_argument("--ptmax", type=float, help="Extra jet pT cut [GeV], on top of the skim's.")
    parser.add_argument("--abseta-max", type=float, help="Keep jets with |eta| below this value.")
    parser.add_argument("--leading", type=int,
                        help="Keep only the N hardest jets of each event (jet index < N).")
    parser.add_argument("--per-figure", type=int, default=len(COLORS),
                        help=f"Sample points per figure (1-{len(COLORS)}).")
    parser.add_argument("--logy", action="store_true", help="Log y axis for every variable.")
    parser.add_argument("--ratio", action="store_true",
                        help="Add a ratio panel: Herwig/Pythia per sample point with both "
                             "generators, otherwise each file over the first one.")
    parser.add_argument("--ratio-range", nargs=2, type=float, default=[0.5, 1.5], metavar=("LOW", "HIGH"),
                        help="y range of the ratio panel (with --ratio).")
    parser.add_argument("--title", default="", help="Extra line in the plot annotation.")
    args = parser.parse_args()
    if not args.pythia and not args.herwig:
        parser.error("give --pythia and/or --herwig files")
    n_points = max(len(args.pythia), len(args.herwig))
    if args.labels is not None and len(args.labels) != n_points:
        parser.error(f"--labels needs one label per sample point ({n_points})")
    if not 1 <= args.per_figure <= len(COLORS):
        parser.error(f"--per-figure must be between 1 and {len(COLORS)}")
    return args


def default_label(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    match = re.search(r"LambdaNPHV_([0-9p]+)_mpiLambda_([0-9p]+)", stem)
    if match:
        lam, mpi = (value.replace("p", ".") for value in match.groups())
        return f"LambdaNPHV {lam}, mpiLambda {mpi}"
    return stem


def load(path, generator):
    with open(path) as handle:
        data = json.load(handle)
    fields = data["fields"]
    jets = np.asarray(data["jets"], dtype=float).reshape(-1, len(fields))
    if len(jets) != data["n_jets"]:
        sys.exit(f"{path}: n_jets = {data['n_jets']} but {len(jets)} rows")
    return {"path": path, "generator": generator, "settings": data["settings"],
            "n_events": data["n_events_read"],
            "columns": {name: jets[:, i] for i, name in enumerate(fields)}}


def build_points(args):
    """Sample points: the k-th file of each generator, with a legend label."""
    points = []
    for k in range(max(len(args.pythia), len(args.herwig))):
        point = {}
        for generator in GENERATORS:
            files = getattr(args, generator)
            point[generator] = load(files[k], generator) if k < len(files) else None
        first = point["pythia"] or point["herwig"]
        point["label"] = args.labels[k] if args.labels else default_label(first["path"])
        points.append(point)
    return points


def check_settings(samples):
    reference = samples[0]["settings"]
    for sample in samples[1:]:
        keys = set(reference) | set(sample["settings"])
        differ = sorted(k for k in keys - PER_FILE_SETTINGS
                        if reference.get(k) != sample["settings"].get(k))
        if differ:
            print(f"WARNING: {sample['path']} was skimmed with different settings from "
                  f"{samples[0]['path']}: "
                  + ", ".join(f"{k} ({reference.get(k)} vs {sample['settings'].get(k)})" for k in differ))


def jet_mask(columns, args):
    mask = np.ones(len(columns["pt"]), dtype=bool)
    if args.ptmin is not None:
        mask &= columns["pt"] > args.ptmin
    if args.ptmax is not None:
        mask &= columns["pt"] < args.ptmax
    if args.abseta_max is not None:
        mask &= np.abs(columns["eta"]) < args.abseta_max
    if args.leading is not None:
        mask &= columns["jet"] < args.leading
    return mask


def binning(variable, samples, overrides):
    if variable in overrides:
        low, high, nbins = overrides[variable]
    elif variable in VARIABLES:
        low, high, nbins = VARIABLES[variable][1]
    else:
        pooled = np.concatenate([s["values"][variable] for s in samples])
        if len(pooled) == 0:
            sys.exit(f"No valid values of {variable} to set a range from")
        low, high = np.percentile(pooled, [0.5, 99.5])
        if high <= low:
            high = low + 1.
        nbins = 50
    return np.linspace(low, high, int(nbins) + 1)


def histogram(sample, variable, edges, norm):
    counts, _ = np.histogram(sample["values"][variable], bins=edges)
    denominator = sample["n_jets"] if norm == "jets" else sample["n_events"]
    scale = 1. / (max(denominator, 1) * np.diff(edges))
    return counts * scale, np.sqrt(counts) * scale


def ratio(numerator, denominator):
    (num, num_err), (den, den_err) = numerator, denominator
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(den > 0, num / den, np.nan)
        rel2 = np.where(num > 0, (num_err / num) ** 2, 0.) + np.where(den > 0, (den_err / den) ** 2, 0.)
    return value, value * np.sqrt(rel2)


def steps(edges, values):
    """Histogram outline as x, y arrays; NaN values leave gaps."""
    return np.repeat(edges, 2)[1:-1], np.repeat(values, 2)


def draw(ax, edges, values, errors, color, linestyle):
    centres = 0.5 * (edges[1:] + edges[:-1])
    ax.plot(*steps(edges, values), color=color, linestyle=linestyle, linewidth=LINE_WIDTH)
    ax.errorbar(centres, values, yerr=errors, fmt="none", ecolor=color, elinewidth=ERROR_WIDTH)


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
    ax.tick_params(colors=INK_2, labelcolor=INK_2, direction="in", top=True, right=True)


def plot_figure(variable, points, edges, args, context, out_stem):
    """One figure: every sample point of this figure, both generators, optional ratio panel."""
    paired = context["paired"]
    if args.ratio:
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06})
        rax.axhline(1., color=AXIS, linewidth=0.8)
    else:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        rax = None
    reference = None
    drawn = []
    for i, point in enumerate(points):
        color = COLORS[i]
        hists = {}
        for generator in GENERATORS:
            if point[generator] is not None:
                hists[generator] = histogram(point[generator], variable, edges, args.norm)
                draw(ax, edges, *hists[generator], color, LINESTYLES[generator])
                drawn.append(hists[generator][0])
        if rax is None:
            continue
        if paired:
            if len(hists) == 2:
                draw(rax, edges, *ratio(hists["herwig"], hists["pythia"]), color, LINESTYLES["herwig"])
        else:
            (generator, hist), = hists.items()
            if reference is None:
                reference = hist
            else:
                draw(rax, edges, *ratio(hist, reference), color, LINESTYLES[generator])

    # Legend: line style = generator, colour = sample point.
    handles = [Line2D([], [], color=INK, linestyle=LINESTYLES[g], linewidth=LINE_WIDTH, label=context["names"][g])
               for g in context["generators"]]
    for i, point in enumerate(points):
        ref_mark = " (ref.)" if rax is not None and not paired and i == 0 and len(points) > 1 else ""
        handles.append(Line2D([], [], color=COLORS[i], linewidth=2, label=point["label"] + ref_mark))
    ncol = 1 if len(handles) <= 6 else 2
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=ncol)

    unit = r" [GeV$^{-1}$]" if variable in GEV_VARIABLES else ""
    denominator = r"N_\mathrm{jets}" if args.norm == "jets" else r"N_\mathrm{events}"
    ax.set_ylabel(rf"$1/{denominator}\;dN/dx${unit}")
    ymax = max(np.max(values) for values in drawn)
    logy = args.logy or (variable in VARIABLES and VARIABLES[variable][2])
    if logy:
        positive = [values[values > 0] for values in drawn]
        ymin = min((np.min(p) for p in positive if len(p)), default=1e-6)
        ax.set_yscale("log")
        ax.set_ylim(0.5 * ymin, ymax * 10. ** (1. + 0.3 * math.ceil(len(handles) / ncol)))
    else:
        # Headroom for the legend grows with its number of rows.
        rows = math.ceil(len(handles) / ncol)
        ax.set_ylim(0., (1.25 + 0.07 * rows) * ymax if ymax > 0 else 1.)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_title(context["annotation"], loc="left", fontsize=9, color=INK_2, linespacing=1.4)

    bottom = ax
    if rax is not None:
        rax.set_ylim(*args.ratio_range)
        rax.set_ylabel(f"{context['names']['herwig']} / {context['names']['pythia']}" if paired else "Ratio to ref.")
        bottom = rax
    bottom.set_xlabel(VARIABLES[variable][0] if variable in VARIABLES else variable)
    for axis in (ax, rax):
        if axis is not None:
            style_axes(axis)

    os.makedirs(args.outdir, exist_ok=True)
    for fmt in args.formats:
        out = os.path.join(args.outdir, f"{out_stem}.{fmt}")
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print(f"Wrote {out}")
    plt.close(fig)


def annotation_text(settings, args):
    lines = [rf"anti-$k_t$ $R$ = {settings['R']:g}, {settings['ptmin']:g} < $p_T$ < {settings['ptmax']:g} GeV, "
             f"{settings['stage']} particles"]
    cuts = []
    if args.ptmin is not None or args.ptmax is not None:
        low = args.ptmin if args.ptmin is not None else settings["ptmin"]
        high = args.ptmax if args.ptmax is not None else settings["ptmax"]
        cuts.append(rf"$p_T$ in ({low:g}, {high:g}) GeV")
    if args.abseta_max is not None:
        cuts.append(rf"$|\eta|$ < {args.abseta_max:g}")
    if args.leading is not None:
        cuts.append(f"{args.leading} leading jet{'s' if args.leading > 1 else ''}")
    if cuts:
        lines.append(", ".join(cuts))
    if args.title:
        lines.append(args.title)
    return "\n".join(lines)


def main():
    args = parse_args()
    overrides = {}
    for item in args.binning:
        try:
            name, spec = item.split("=")
            low, high, nbins = spec.split(",")
            overrides[name] = (float(low), float(high), int(nbins))
        except ValueError:
            sys.exit(f"Cannot parse --binning {item!r}; expected VAR=LOW,HIGH,NBINS")

    points = build_points(args)
    samples = [p[g] for p in points for g in GENERATORS if p[g] is not None]
    check_settings(samples)
    for sample in samples:
        missing = [v for v in args.variables if v not in sample["columns"]]
        if missing:
            sys.exit(f"{sample['path']} has no field(s) {', '.join(missing)}")
        mask = jet_mask(sample["columns"], args)
        sample["n_jets"] = int(mask.sum())
        sample["values"], sample["invalid"] = {}, {}
        for variable in args.variables:
            column = sample["columns"][variable][mask]
            valid = column if variable in SIGNED_VARIABLES else column[column >= 0.]
            sample["values"][variable] = valid
            sample["invalid"][variable] = len(column) - len(valid)
    edges = {v: binning(v, samples, overrides) for v in args.variables}

    names = {"pythia": args.pythia_label, "herwig": args.herwig_label}
    print("Sample points (the k-th Pythia and k-th Herwig file are compared):")
    for k, point in enumerate(points, 1):
        print(f"  [{k}] {point['label']}")
        for generator in GENERATORS:
            sample = point[generator]
            print(f"      {names[generator]:<8} {sample['path'] if sample else '-'}")
    print(f"\n{'sample point':<36} {'generator':<9} {'events':>8} {'jets':>8}  "
          "variable: skipped invalid / outside range")
    for point in points:
        for generator in GENERATORS:
            sample = point[generator]
            if sample is None:
                continue
            report = []
            for variable in args.variables:
                values = sample["values"][variable]
                outside = np.count_nonzero((values < edges[variable][0]) | (values >= edges[variable][-1]))
                report.append(f"{variable}: {sample['invalid'][variable]}/{outside}")
            print(f"{point['label'][:36]:<36} {names[generator][:9]:<9} {sample['n_events']:>8} "
                  f"{sample['n_jets']:>8}  " + ", ".join(report))
    print()

    context = {
        "paired": any(p["pythia"] is not None and p["herwig"] is not None for p in points),
        "generators": [g for g in GENERATORS if getattr(args, g)],
        "names": names,
        "annotation": annotation_text(samples[0]["settings"], args),
    }
    figures = [points[i:i + args.per_figure] for i in range(0, len(points), args.per_figure)]
    for variable in args.variables:
        for n, figure_points in enumerate(figures, 1):
            suffix = f"_{n}" if len(figures) > 1 else ""
            plot_figure(variable, figure_points, edges[variable], args, context,
                        f"{args.prefix}{variable}{suffix}")


if __name__ == "__main__":
    main()
