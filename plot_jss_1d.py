#!/usr/bin/env python3
"""Herwig vs Pythia 1D distributions from the jet-substructure skim (skim_jss_to_json.C),
in the plotting style of the paper's figures.

Inputs are skim JSON files, given per generator:
  --herwig H1.json H2.json ...   red solid line, red band
  --pythia P1.json P2.json ...   black dashed line, grey band
The k-th Herwig file and the k-th Pythia file are one sample point (the same
model parameters), so give both lists in the same order. Either list may be
left out or be shorter than the other. The pairing is printed before plotting.

Each panel shows the Herwig and Pythia distributions of one variable for one
sample point, with their statistical uncertainties as shaded bands. --ratio
adds a Herwig/Pythia pad below every panel whose point has both generators.

Output, in --outdir (each figure in every --formats; --outputs picks which):
  figures/<var1>_<var2>_...      paper figures, one per --figure (default
                                 lha,mass,msd and c2,tau21,tau32): one row per
                                 variable, one column per sample point (up to
                                 --per-page); point labels as column titles,
                                 one y range per row, y labels on the left
                                 column only, one legend at the bottom
  by_variable/<variable>         one page per variable: one column per sample
                                 point, titled with its label, --columns per
                                 row and --per-page per page; more points
                                 continue on <variable>_2, <variable>_3, ...
  by_point/<point>/summary       one page per sample point: one panel per
                                 variable (a 2 x 3 grid for the default six)
  by_point/<point>/<variable>    each of those panels on its own
<point> is the file name of the point's Pythia file, or of its Herwig file if
it has no Pythia file.

Sample-point labels: --labels, one per point ("\\n" starts a new line), or by
default from the file name: LambdaNPHV_<L>_mpiLambda_<r> and LD<L>_MPI_OVER_LD<r>
become "Lambda_D = <L> GeV / m_piD/Lambda_D = <r>"; other names are used as
they are.

Normalisation (--norm):
  jets    1/N_jets dN/dx, where N_jets counts every jet that passes the cuts,
          including jets outside the plotted range (shape comparison).
  events  1/N_events dN/dx, where N_events is the file's n_events_read
          (keeps differences in the number of jets per event).
Uncertainties are statistical: sqrt(N) for a bin with N jets, scaled like the
bin content. The ratio uncertainty adds both relative uncertainties in
quadrature (independent samples).

A jet whose value of a variable is the skim's invalid value (-1) is skipped for
that variable only and counted in the printed summary. Eta and phi, where -1 is
a valid value, are never skipped.

Example:
  python3 plot_jss_1d.py \\
      --herwig herwig/model_a.json herwig/model_b.json \\
      --pythia pythia/model_a.json pythia/model_b.json \\
      --labels "model a" "model b" --ratio --outdir plots/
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
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter, ScalarFormatter
import numpy as np

# axis label, panel name, symbol in dN/d(symbol), (low, high, nbins)
VARIABLES = {
    "pt":     (r"Jet $p_{T}$ [GeV]",               r"Jet $p_{T}$",   r"p_{T}",              (200., 1200., 50)),
    "eta":    (r"Jet $\eta$",                      r"Jet $\eta$",    r"\eta",               (-5., 5., 50)),
    "mass":   (r"Jet mass $m$ [GeV]",              "Jet mass",       r"m",                  (0., 300., 60)),
    "msd":    (r"Soft-drop mass $m_{SD}$ [GeV]",   "Soft-drop mass", r"m_{SD}",             (0., 300., 60)),
    "rho":    (r"$\rho = m^{2}/(p_{T}R)^{2}$",     r"$\rho$",        r"\rho",               (0., 0.3, 60)),
    "nconst": (r"Number of constituents",         "Constituents",   r"N",                  (-0.5, 199.5, 50)),
    "lha":    (r"LHA $\lambda^{1}_{0.5}$",         "LHA",            r"\lambda^{1}_{0.5}",  (0., 0.8, 40)),
    "c2":     (r"$C_{2}^{(\beta=1)}$",             r"$C_{2}$",       r"C_{2}",              (0., 0.6, 60)),
    "tau21":  (r"$\tau_{21} = \tau_{2}/\tau_{1}$", r"$\tau_{21}$",   r"\tau_{21}",          (0., 1., 50)),
    "tau32":  (r"$\tau_{32} = \tau_{3}/\tau_{2}$", r"$\tau_{32}$",   r"\tau_{32}",          (0., 1., 50)),
}
DEFAULT_VARIABLES = ["mass", "msd", "lha", "c2", "tau21", "tau32"]
# Paper figures: one row per variable, one column per sample point.
DEFAULT_FIGURES = [["lha", "mass", "msd"], ["c2", "tau21", "tau32"]]
OUTPUTS = ["figures", "by_variable", "by_point"]
GEV_VARIABLES = {"pt", "mass", "msd"}
INTEGER_VARIABLES = {"nconst"}
SIGNED_VARIABLES = {"eta", "phi"}
# Settings that may differ between files without making the comparison invalid.
PER_FILE_SETTINGS = {"input", "max_events"}
# File-name patterns of the dark-shower scan: Lambda_D [GeV] and m_piD / Lambda_D.
SCAN_NAMES = [re.compile(r"LambdaNPHV_([0-9p]+)_mpiLambda_([0-9p]+)"),
              re.compile(r"LD([0-9p]+)_MPI_OVER_LD([0-9p]+)")]

# Plotting style of the paper's figures.
HERWIG, PYTHIA = "herwig", "pythia"
GENERATORS = [PYTHIA, HERWIG]  # drawing order: Herwig on top
STYLE = {
    HERWIG: dict(color="#ff2020", linestyle="-",  linewidth=1.4, band="#ff2020", band_alpha=0.30),
    PYTHIA: dict(color="#222222", linestyle="--", linewidth=1.3, band="#888888", band_alpha=0.35),
}
RATIO_COLOR = "#ff2020"
# Ratio line and its +-1 sigma dotted lines, in points (scaled by --line-scale).
RATIO_WIDTH, RATIO_UNC_WIDTH = 1.2, 0.6
# Labelled ticks of the log-scale ratio pad, written as powers of ten like the main axis.
RATIO_TICKS = (0.1, 0.2, 0.5, 1, 2, 5, 10)
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
})


def parse_args(default_figures=DEFAULT_FIGURES, default_outputs=OUTPUTS):
    """Command-line options; another script can pass its own default figures and outputs."""
    parser = argparse.ArgumentParser(
        description="Herwig vs Pythia 1D jet-substructure distributions from skim_jss_to_json.C "
                    "outputs, in the paper's plotting style.")
    parser.add_argument("--herwig", nargs="+", default=[], metavar="JSON",
                        help="Herwig skim files (red, solid).")
    parser.add_argument("--pythia", nargs="+", default=[], metavar="JSON",
                        help="Pythia skim files (black, dashed), in the same sample order as --herwig.")
    parser.add_argument("--labels", nargs="+",
                        help=r"One label per sample point; '\n' starts a new line (default: from the file name).")
    parser.add_argument("--herwig-label", default="Herwig 7", help="Legend name of the Herwig files.")
    parser.add_argument("--pythia-label", default="Pythia 8", help="Legend name of the Pythia files.")
    parser.add_argument("--outdir", required=True, help="Output directory for the plots.")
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
    parser.add_argument("--ratio", action="store_true",
                        help="Add a Herwig/Pythia ratio pad below each panel of a point with both generators.")
    parser.add_argument("--ratio-range", nargs=2, type=float, default=[0.2, 2.0], metavar=("LOW", "HIGH"),
                        help="y range of the ratio pad, on a log scale (default 0.2 2.0).")
    parser.add_argument("--liny", action="store_true", help="Linear y axis (default: log).")
    parser.add_argument("--line-scale", type=float, default=1.0,
                        help="Multiply every line width by this factor (default 1).")
    parser.add_argument("--columns", type=int, default=4,
                        help="Sample points per row on the by_variable pages (default 4).")
    parser.add_argument("--per-page", type=int, default=8,
                        help="Sample points per by_variable page (default 8).")
    parser.add_argument("--figure", action="append", metavar="VAR,VAR,...",
                        help="One paper figure: a row per listed variable, a column per sample point; "
                             "repeat for several (default: "
                             + " and ".join(",".join(figure) for figure in default_figures) + ").")
    parser.add_argument("--outputs", nargs="+", choices=OUTPUTS, default=list(default_outputs),
                        help=f"Outputs to make (default: {' '.join(default_outputs)}).")
    parser.add_argument("--annotate", action="store_true",
                        help="Write the jet selection (and cuts) in every panel.")
    parser.add_argument("--title", default="", help="Extra text line written in every panel.")
    args = parser.parse_args()
    if not args.pythia and not args.herwig:
        parser.error("give --herwig and/or --pythia files")
    n_points = max(len(args.pythia), len(args.herwig))
    if args.labels is not None and len(args.labels) != n_points:
        parser.error(f"--labels needs one label per sample point ({n_points})")
    if args.line_scale <= 0:
        parser.error("--line-scale must be positive")
    if args.columns < 1 or args.per_page < 1:
        parser.error("--columns and --per-page must be at least 1")
    if not 0 < args.ratio_range[0] < args.ratio_range[1]:
        parser.error("--ratio-range needs 0 < LOW < HIGH (log scale)")
    args.figures = ([[v for v in item.split(",") if v] for item in args.figure] if args.figure
                    else [list(figure) for figure in default_figures])
    if not all(args.figures):
        parser.error("every --figure needs at least one variable")
    return args


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
def default_label(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    for pattern in SCAN_NAMES:
        match = pattern.search(stem)
        if match:
            lam, ratio = (value.replace("p", ".") for value in match.groups())
            if "." not in ratio:
                ratio += ".0"
            return rf"$\Lambda_D = {lam}$ GeV" + "\n" + rf"$m_{{\pi_D}}/\Lambda_D = {ratio}$"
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
    """Sample points: the k-th file of each generator, with a label and a file-name tag."""
    points, seen = [], {}
    for k in range(max(len(args.pythia), len(args.herwig))):
        point = {}
        for generator in GENERATORS:
            files = getattr(args, generator)
            point[generator] = load(files[k], generator) if k < len(files) else None
        first = point[PYTHIA] or point[HERWIG]
        point["label"] = args.labels[k].replace("\\n", "\n") if args.labels else default_label(first["path"])
        tag = os.path.splitext(os.path.basename(first["path"]))[0]
        seen[tag] = seen.get(tag, 0) + 1
        point["tag"] = tag if seen[tag] == 1 else f"{tag}_{seen[tag]}"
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


# --------------------------------------------------------------------------- #
# Histogramming
# --------------------------------------------------------------------------- #
def binning(variable, samples, overrides):
    if variable in overrides:
        low, high, nbins = overrides[variable]
    elif variable in VARIABLES:
        low, high, nbins = VARIABLES[variable][3]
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


def ratio_with_err(num, num_err, den, den_err):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((den > 0) & (num > 0), num / den, np.nan)
        rel = np.sqrt((num_err / num) ** 2 + (den_err / den) ** 2)
    return r, r * rel


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def step_line(ax, edges, values, logy=False, gaps=False, **kw):
    """Histogram outline as a plain line. Empty bins drop to the bottom of the
    axis; gaps=True leaves undefined values (NaN) as gaps instead (ratios)."""
    values = np.asarray(values, dtype=float)
    if not gaps:
        values = np.nan_to_num(values, nan=0.0)
        if logy:
            values = np.where(values > 0, values, 1e-30)
    ax.plot(np.repeat(edges, 2)[1:-1], np.repeat(values, 2), **kw)


def step_band(ax, edges, low, high, **kw):
    """Shaded band that follows the histogram steps (one flat level per bin)."""
    ax.fill_between(edges, np.append(low, low[-1]), np.append(high, high[-1]),
                    step="post", linewidth=0, **kw)


def power_of_ten(value, _position=None):
    """Tick label in power-of-ten notation: 0.2 -> 2x10^-1, 1 -> 10^0."""
    exponent = math.floor(math.log10(value) + 1e-9)
    mantissa = value / 10. ** exponent
    if abs(mantissa - 1.) < 1e-6:
        return rf"$\mathdefault{{10^{{{exponent}}}}}$"
    return rf"$\mathdefault{{{mantissa:g}\times10^{{{exponent}}}}}$"


class RightEdgeBlankFormatter(ScalarFormatter):
    """Default tick labels without the one at the axis's right edge, which in a
    figure with narrow column gaps would run into the next column's left-edge
    label (300 and 0 would read as 3000)."""

    def __init__(self, low, high):
        super().__init__()
        self.cut = high - 0.02 * (high - low)

    def __call__(self, value, pos=None):
        return "" if value >= self.cut else super().__call__(value, pos)


def has_ratio(args, point):
    return args.ratio and point[PYTHIA] is not None and point[HERWIG] is not None


def panel_pair(fig, spec, with_ratio):
    """Split a gridspec cell into main (3) + ratio (1) axes, or one main axis."""
    if not with_ratio:
        return fig.add_subplot(spec), None
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=[3, 1], hspace=0.06)
    ax = fig.add_subplot(sub[0])
    return ax, fig.add_subplot(sub[1], sharex=ax)


def describe(variable):
    """Axis label, panel name and dN/d(symbol) symbol of a variable."""
    if variable in VARIABLES:
        return VARIABLES[variable][:3]
    return variable, variable, "x"


def draw_panel(ax, rax, point, variable, edges, args, text, annotation):
    """One main panel (+ ratio pad if rax is not None) for one sample point."""
    logy = not args.liny
    xlabel, _, symbol = describe(variable)
    hists = {}
    for generator in GENERATORS:
        if point[generator] is None:
            continue
        values, errors = hists[generator] = histogram(point[generator], variable, edges, args.norm)
        style = STYLE[generator]
        low = values - errors
        if logy:
            low = np.where(low > 0, low, np.nan)  # no band down to 0 on a log axis
        step_band(ax, edges, low, values + errors, color=style["band"], alpha=style["band_alpha"])
        step_line(ax, edges, values, logy=logy, color=style["color"],
                  linestyle=style["linestyle"], linewidth=style["linewidth"] * args.line_scale)

    if text:
        ax.text(0.07, 0.93, text, transform=ax.transAxes, fontsize=13, va="top")
    if annotation:
        ax.text(0.07, 0.86 if text else 0.93, annotation, transform=ax.transAxes, fontsize=9, va="top",
                color="#555555", linespacing=1.3)
    unit = r" [GeV$^{-1}$]" if variable in GEV_VARIABLES else ""
    # --norm jets gives a unit-area density; --norm events does not, so it keeps the formula.
    ax.set_ylabel(f"Density{unit}" if args.norm == "jets"
                  else rf"$1/N_\mathrm{{events}}\;dN/d{symbol}${unit}")
    if logy:
        ax.set_yscale("log")
    set_main_ylim(ax, [values for values, _ in hists.values()], logy)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_xlim(edges[0], edges[-1])
    if variable in INTEGER_VARIABLES:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    if rax is None:
        ax.set_xlabel(xlabel)
        return hists
    ax.tick_params(labelbottom=False)
    low_limit, high_limit = args.ratio_range
    r, r_err = ratio_with_err(*hists[HERWIG], *hists[PYTHIA])
    step_band(rax, edges, np.clip(r - r_err, low_limit, None), r + r_err, color=RATIO_COLOR, alpha=0.30)
    step_line(rax, edges, r, gaps=True, color=RATIO_COLOR, linewidth=RATIO_WIDTH * args.line_scale)
    for bound in (r - r_err, r + r_err):
        step_line(rax, edges, bound, gaps=True, color=RATIO_COLOR,
                  linewidth=RATIO_UNC_WIDTH * args.line_scale, linestyle=":")
    rax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    rax.set_yscale("log")
    rax.set_ylim(low_limit, high_limit)
    # A few labelled ticks (0.2, 0.5, 1, 2 by default) in the main axis's power-of-ten notation.
    ticks = [t for t in RATIO_TICKS if low_limit <= t <= high_limit]
    if len(ticks) < 3:
        ticks = sorted(set(ticks) | {t for t in (0.67, 0.8, 1, 1.25, 1.5) if low_limit <= t <= high_limit})
    rax.yaxis.set_major_locator(FixedLocator(ticks))
    rax.yaxis.set_major_formatter(FuncFormatter(power_of_ten))
    rax.yaxis.set_minor_formatter(NullFormatter())
    rax.set_ylabel("Herwig / Pythia")
    rax.set_xlabel(xlabel)
    rax.grid(True, linestyle=":", alpha=0.6)
    rax.set_xlim(edges[0], edges[-1])
    return hists


def set_main_ylim(ax, curves, logy):
    """y range of a main panel holding the given curves, with headroom for the
    panel text: ~30% of the decades shown (log) or 35% (linear)."""
    if logy:
        positive = np.concatenate([values[values > 0] for values in curves]) if curves else np.array([])
        if positive.size:
            ymin, ymax = positive.min(), positive.max()
            ax.set_ylim(ymin / 2, ymax * (ymax / ymin) ** 0.3 * 2)
    else:
        top = max((values.max() for values in curves if values.size), default=0.)
        ax.set_ylim(0., 1.35 * top if top > 0 else 1.)


def legend_handles(context, label=None, with_ratio=False):
    scale = context["line_scale"]
    handles = []
    if label:
        # Text only: a coloured line here would look like a generator.
        handles.append(Line2D([], [], linestyle="none", label=label))
    if HERWIG in context["generators"]:
        handles.append(Line2D([], [], color=STYLE[HERWIG]["color"], linestyle="-",
                              linewidth=STYLE[HERWIG]["linewidth"] * scale,
                              label=context["names"][HERWIG]))
    if PYTHIA in context["generators"]:
        handles.append(Line2D([], [], color=STYLE[PYTHIA]["color"], linestyle="--",
                              linewidth=STYLE[PYTHIA]["linewidth"] * scale,
                              label=context["names"][PYTHIA]))
    if with_ratio:
        handles.append(Line2D([], [], color="gray", linestyle=":", linewidth=1.5 * RATIO_UNC_WIDTH * scale,
                              label="Stat. unc. (ratio)"))
    handles.append(Patch(color="#cccccc", label="Stat. unc. (distribution)"))
    return handles


def save(fig, stem, args):
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    for fmt in args.formats:
        out = f"{stem}.{fmt}"
        fig.savefig(out, dpi=200)
        print(f"Wrote {out}")
    plt.close(fig)


def grid_page(panels, args, context, stem, ncols, label=None):
    """One page of panels, ncols per row.

    panels are (point, variable, edges, text, title): text is written inside
    the panel, title (or None) above it, like the column titles of the paper's
    Lund-plane figure.
    """
    ncols = min(ncols, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    handles = legend_handles(context, label, any(has_ratio(args, p[0]) for p in panels))
    legend_columns = {1: 2, 2: 3}.get(ncols, 5)
    legend_rows = math.ceil(len(handles) / legend_columns)
    titles = any(p[4] for p in panels)
    # Inches, as in the paper's 19 x 13 inch 2 x 3 summary page; 3 or more
    # columns share its 19 inch width.
    width = 19. if ncols >= 3 else 6.33 * ncols
    height = 6.5 * nrows + (0.6 if titles else 0.)
    left, right = 1.14, 0.38
    # A fixed 1.35 inch gap between columns leaves room for the y labels and the
    # power-of-ten ratio ticks (the paper's 3-column page has about this gap).
    gap = 1.35
    axis_width = (width - left - right - (ncols - 1) * gap) / ncols
    fig = plt.figure(figsize=(width, height))
    outer = GridSpec(nrows, ncols, figure=fig, wspace=gap / axis_width, hspace=0.30 if titles else 0.22,
                     left=left / width, right=1 - right / width,
                     top=1 - (1.0 if titles else 0.39) / height,
                     bottom=(0.95 + 0.35 * legend_rows) / height)
    for k, (point, variable, edges, text, title) in enumerate(panels):
        ax, rax = panel_pair(fig, outer[k // ncols, k % ncols], has_ratio(args, point))
        draw_panel(ax, rax, point, variable, edges, args, text, context["annotation"])
        if title:
            ax.set_title(title, fontsize=13)
    fig.legend(handles=handles, loc="lower center", ncol=legend_columns, frameon=False,
               fontsize=13 if ncols > 1 else 10, bbox_to_anchor=(0.5, 0.01))
    save(fig, stem, args)


def figure_page(points, variables, edges, args, context, stem):
    """Paper figure: one row per variable, one column per sample point.

    The point labels are column titles on the top row only. All panels of a row
    share one y range, so only the left column has y tick labels and y-axis
    titles; each row's x-axis label names its variable. One legend at the bottom.
    """
    nrows, ncols = len(variables), len(points)
    any_ratio = any(has_ratio(args, p) for p in points)
    handles = legend_handles(context, None, any_ratio)
    legend_columns = len(handles) if ncols >= 3 else 2
    legend_rows = math.ceil(len(handles) / legend_columns)
    # Inches: one panel (main + ratio pad), gaps and margins.
    panel_width, panel_height = 3.8, (4.6 if any_ratio else 3.6)
    left, right, top = 1.3, 0.3, 0.85
    gap_x, gap_y = 0.2, 0.85
    bottom = 0.75 + 0.35 * legend_rows
    width = left + ncols * panel_width + (ncols - 1) * gap_x + right
    height = top + nrows * panel_height + (nrows - 1) * gap_y + bottom
    fig = plt.figure(figsize=(width, height))
    outer = GridSpec(nrows, ncols, figure=fig, left=left / width, right=1 - right / width,
                     top=1 - top / height, bottom=bottom / height,
                     wspace=gap_x / panel_width, hspace=gap_y / panel_height)
    for row, variable in enumerate(variables):
        main_axes, curves = [], []
        for col, point in enumerate(points):
            ax, rax = panel_pair(fig, outer[row, col], has_ratio(args, point))
            annotation = context["annotation"] if row == 0 and col == 0 else ""
            hists = draw_panel(ax, rax, point, variable, edges[variable], args, "", annotation)
            main_axes.append(ax)
            curves += [values for values, _ in hists.values()]
            if row == 0:
                ax.set_title(point["label"], fontsize=13)
            if col < ncols - 1:
                labelled = rax if rax is not None else ax
                labelled.xaxis.set_major_formatter(RightEdgeBlankFormatter(edges[variable][0], edges[variable][-1]))
            if col > 0:
                for axis in (ax, rax):
                    if axis is not None:
                        axis.set_ylabel("")
                        axis.tick_params(labelleft=False)
        for ax in main_axes:
            set_main_ylim(ax, curves, not args.liny)
    fig.legend(handles=handles, loc="lower center", ncol=legend_columns, frameon=False,
               fontsize=13, bbox_to_anchor=(0.5, 0.01))
    save(fig, stem, args)


def single_panel(point, variable, edges, args, context, stem, text, label):
    """One panel on its own page, as the paper's individual panels."""
    fig = plt.figure(figsize=(6.5, 6.5))
    spec = GridSpec(1, 1, figure=fig, left=0.15, right=0.97, top=0.97, bottom=0.20)
    with_ratio = has_ratio(args, point)
    ax, rax = panel_pair(fig, spec[0], with_ratio)
    draw_panel(ax, rax, point, variable, edges, args, text, context["annotation"])
    fig.legend(handles=legend_handles(context, label, with_ratio), loc="lower center",
               ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    save(fig, stem, args)


def annotation_text(settings, args):
    lines = []
    if args.annotate:
        lines.append(rf"anti-$k_t$ $R$ = {settings['R']:g}, {settings['ptmin']:g} < $p_T$ < "
                     rf"{settings['ptmax']:g} GeV, {settings['stage']} particles")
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


# --------------------------------------------------------------------------- #
def main(default_figures=DEFAULT_FIGURES, default_outputs=OUTPUTS):
    args = parse_args(default_figures, default_outputs)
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
    # Variables of the pages and of the paper figures, each once, in order.
    needed = list(dict.fromkeys(args.variables + [v for figure in args.figures for v in figure]))
    for sample in samples:
        missing = [v for v in needed if v not in sample["columns"]]
        if missing:
            sys.exit(f"{sample['path']} has no field(s) {', '.join(missing)}")
        mask = jet_mask(sample["columns"], args)
        sample["n_jets"] = int(mask.sum())
        sample["values"], sample["invalid"] = {}, {}
        for variable in needed:
            column = sample["columns"][variable][mask]
            valid = column if variable in SIGNED_VARIABLES else column[column >= 0.]
            sample["values"][variable] = valid
            sample["invalid"][variable] = len(column) - len(valid)
    edges = {v: binning(v, samples, overrides) for v in needed}

    names = {HERWIG: args.herwig_label, PYTHIA: args.pythia_label}
    print("Sample points (the k-th Herwig and k-th Pythia file are compared):")
    for k, point in enumerate(points, 1):
        print(f"  [{k}] {point['label'].replace(chr(10), ', ')}  ->  by_point/{point['tag']}")
        for generator in (HERWIG, PYTHIA):
            sample = point[generator]
            print(f"      {names[generator]:<9} {sample['path'] if sample else '-'}")
    print(f"\n{'point':<8} {'generator':<9} {'events':>8} {'jets':>8}  "
          "variable: skipped invalid / outside range")
    for k, point in enumerate(points, 1):
        for generator in (HERWIG, PYTHIA):
            sample = point[generator]
            if sample is None:
                continue
            report = []
            for variable in needed:
                values = sample["values"][variable]
                outside = np.count_nonzero((values < edges[variable][0]) | (values >= edges[variable][-1]))
                report.append(f"{variable}: {sample['invalid'][variable]}/{outside}")
            print(f"[{k}]{'':<5} {names[generator][:9]:<9} {sample['n_events']:>8} "
                  f"{sample['n_jets']:>8}  " + ", ".join(report))
    print()

    context = {
        "generators": [g for g in (HERWIG, PYTHIA) if getattr(args, g)],
        "names": names,
        "line_scale": args.line_scale,
        "annotation": annotation_text(samples[0]["settings"], args),
    }

    pages = [points[i:i + args.per_page] for i in range(0, len(points), args.per_page)]

    # Paper figures: one row per variable, one column per sample point.
    if "figures" in args.outputs:
        for figure in args.figures:
            for n, page in enumerate(pages, 1):
                suffix = f"_{n}" if len(pages) > 1 else ""
                figure_page(page, figure, edges, args, context,
                            os.path.join(args.outdir, "figures", "_".join(figure) + suffix))

    # One page per variable: one column per sample point, titled with its label.
    for variable in (args.variables if "by_variable" in args.outputs else []):
        for n, page in enumerate(pages, 1):
            suffix = f"_{n}" if len(pages) > 1 else ""
            panels = [(point, variable, edges[variable], describe(variable)[1], point["label"]) for point in page]
            grid_page(panels, args, context, os.path.join(args.outdir, "by_variable", f"{variable}{suffix}"),
                      args.columns)

    # One page per sample point (one panel per variable), plus each panel on its own.
    for point in (points if "by_point" in args.outputs else []):
        base = os.path.join(args.outdir, "by_point", point["tag"])
        panels = [(point, v, edges[v], describe(v)[1], None) for v in args.variables]
        grid_page(panels, args, context, os.path.join(base, "summary"), 3, label=point["label"])
        for variable in args.variables:
            single_panel(point, variable, edges[variable], args, context,
                         os.path.join(base, variable), describe(variable)[1], point["label"])


if __name__ == "__main__":
    main()
