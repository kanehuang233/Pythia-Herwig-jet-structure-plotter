# pvh-jet-substructure

Jet-substructure observables for comparing Pythia and Herwig dark-shower samples.

- `skim_jss_to_json.C` clusters jets in Delphes ROOT files and writes one row of observables per jet to a JSON file.
- `plot_jss_1d.py` overlays the 1D distributions from those files in the paper's style, with Herwig as red solid lines and Pythia as black dashed lines, and optional Herwig/Pythia ratio pads. `plot_jss_4variables.py` uses the same code for an alternative figure with four variables.
- `batch/` runs the skim on many files with HTCondor.

The observables are the jet mass, soft-drop mass, Les Houches angularity (LHA), $C_2$, and the N-subjettiness ratios $\tau_{21}$ and $\tau_{32}$.

## Contents

| File | Purpose |
|---|---|
| `skim_jss_to_json.C` | ROOT macro: Delphes file → per-jet JSON |
| `plot_jss_1d.py` | 1D Pythia vs Herwig distributions from the JSON files |
| `plot_jss_4variables.py` | alternative figure: LHA, soft-drop mass, $C_2$ and $\tau_{32}$, one row each, one column per sample point |
| `batch/run_jss_skim_condor.sh` | HTCondor job: skim one file, check the output, copy it to the output directory |
| `batch/jss_skim.sub` | HTCondor submit file: one job per line of `batch/samples.txt` |
| `batch/samples.example.txt` | Format of `batch/samples.txt` |

## Requirements

- ROOT 6.
- A built Delphes (the directory holding `libDelphes.so`). The skim uses the FastJet that comes with Delphes, including its Nsubjettiness and RecursiveTools contribs; no separate FastJet installation is needed.
- Python 3 with numpy and matplotlib (3.4 or later), for the plots.
- HTCondor, for batch processing. `batch/jss_skim.sub` has two settings specific to CERN lxplus, marked in the file.

## Running the skim

The skim reads the generator-level `Particle` branch of the `Delphes` tree, not the reconstructed objects.

```bash
export DELPHES_DIR=/path/to/Delphes
export LD_LIBRARY_PATH=$DELPHES_DIR:$LD_LIBRARY_PATH
export ROOT_INCLUDE_PATH=$DELPHES_DIR:$DELPHES_DIR/external:$ROOT_INCLUDE_PATH
# Only if Delphes was built with Pythia 8, i.e. `ldd $DELPHES_DIR/libDelphes.so` lists libpythia8.so:
export PYTHIA8=/path/to/pythia8
export LD_LIBRARY_PATH=$PYTHIA8/lib:$LD_LIBRARY_PATH

root -l -b -q 'skim_jss_to_json.C("sample.root", "sample.json", "visible")'
```

Optional arguments follow the stage, in this order:

| Argument | Default | Meaning |
|---|---|---|
| `R` | 1.0 | anti-$k_t$ jet radius |
| `ptmin`, `ptmax` | 200, 8000 | jet $p_T$ window [GeV] |
| `maxEvents` | 100000 | events to read; 0 or less reads all |
| `tauBeta` | 1 | N-subjettiness angular exponent $\beta$: 1 or 2 |
| `ecfMaxConstituents` | 0 | use only the N hardest constituents for $e_2$, $e_3$; 0 or less uses all |

For example, `skim_jss_to_json.C("in.root", "out.json", "visible", 0.8, 300., 8000., -1)` uses R = 0.8 jets with $p_T$ > 300 GeV and reads all events.

### Particle stages

Only stable particles (status 1) are clustered.

| Stage | Particles clustered |
|---|---|
| `visible` | everything except neutrinos (12, 14, 16), the invisible hidden-valley states 51 and 53, and any stable hidden-valley dark-sector particle (4900000 < \|PID\| ≤ 5000000) |
| `darkHadron` | stable dark-sector particles only (\|PID\| > 4900000) |
| `smHadron` | hadrons (100 < \|PID\| < 10⁹), which also includes any stable dark-sector hadron |

How a generator represents invisible dark-sector particles depends on its settings. Pythia decays the invisible dark hadrons to 51 or 53, and some Herwig setups leave them stable with PID 4900ij1. The `visible` stage removes both. For a new generator setup, check which stable PIDs above 100000 appear before you trust the `visible` jets.

## Output format

Each output file is one JSON document:

```json
{
  "settings": {"stage": "visible", "R": 1, "ptmin": 200, "tau_beta": 1, "...": "..."},
  "fields": ["event", "jet", "pt", "eta", "phi", "mass", "rho", "msd", "nconst",
             "lha", "e2", "e3", "c2", "tau1", "tau2", "tau3", "tau21", "tau32"],
  "jets": [[2, 0, 783.6, 0.13, -2.60, 63.2, 0.0065, 55.1, 46, 0.25, ...], ...],
  "n_events_read": 100000,
  "n_jets": 18710
}
```

- `settings` records every choice the skim made (stage, jet definition, observable conventions).
- Each row of `jets` is one jet, with its values ordered as in `fields`.
- `event` is the entry number in the input tree.
- `jet` is the jet's $p_T$ rank in its event (0 = leading).
- A value that cannot be computed, for example $\tau_{21}$ when $\tau_1 = 0$, is written as −1.
- The document is written in one pass and only parses once it is complete, so a truncated file fails to load instead of being read as a partial sample.

## Observables

All observables use the jet's own constituents, with $z_i = p_{T,i} / \sum_j p_{T,j}$.

| Field | Definition |
|---|---|
| `pt`, `eta`, `phi` | jet kinematics (anti-$k_t$, E-scheme) |
| `mass` | jet mass $m = \sqrt{\max(m^2, 0)}$ |
| `rho` | $\rho = m^2 / (p_T R)^2$ |
| `msd` | soft-drop mass: $\beta = 0$, $z_\text{cut} = 0.1$, $R_0 = R$ (Cambridge/Aachen reclustering) |
| `nconst` | number of constituents |
| `lha` | Les Houches angularity $\lambda^1_{0.5} = \sum_i z_i (\Delta R_i / R)^{0.5}$, with $\Delta R_i$ in $(\eta, \phi)$ to the jet axis |
| `e2`, `e3` | normalised energy correlation functions with $\beta = 1$, $\Delta R$ in $(y, \phi)$ |
| `c2` | $C_2 = e_3 / e_2^2$ |
| `tau1`, `tau2`, `tau3` | N-subjettiness $\tau_N = \frac{1}{R^\beta} \sum_i z_i \min_a \Delta R_{ia}^\beta$, with $\beta = 1$ and one-pass $k_t$ axes |
| `tau21`, `tau32` | $\tau_2/\tau_1$ and $\tau_3/\tau_2$ |

The conventions follow `jetVariables.py` of [eth-svj/SVJanalysis](https://github.com/eth-svj/SVJanalysis), `utilities/variablesComputation/awkwardArray/jetVariables.py`. That file is not needed to run anything here. The N-subjettiness definition with $\beta = 1$ is also the one behind CMS NanoAOD's `FatJet_tauN`, apart from $R_0$, which cancels in $\tau_{21}$ and $\tau_{32}$. The header of `skim_jss_to_json.C` documents each convention in detail.

The particle selection and jet definition are those of `process_to_json.C` in the Lund-jet-plane code, [cesarecazzaniga/LJP](https://github.com/cesarecazzaniga/LJP), apart from the dark-sector drop in `visible`, so for Pythia samples the jets are identical. The soft-drop mass equals the $p_m$ of the first entry of that code's Lund JSON with $z > 0.1$.

## Running on HTCondor

1. List the jobs in `batch/samples.txt`: one line per Delphes file, with the input file and the output directory separated by a space. Either can be an XRootD URL (`root://host//path`) or a path the worker nodes can access; see `batch/samples.example.txt`. The file is not tracked by git.
2. In a shell with ROOT set up, export `DELPHES_DIR`. If `libDelphes.so` links `libpythia8.so`, also export `PYTHIA8`, the Pythia 8 installation directory; the job adds `$PYTHIA8/lib` to the library path.
3. Submit from `batch/`:
   ```bash
   cd batch
   condor_submit jss_skim.sub
   ```

Each job copies its input to the worker, runs the skim, and checks that the log ends with `# Completed JSS extraction`. It then checks that the JSON parses and that every row matches `fields`. It copies `<input name>.json` and `<input name>.log` to the output directory, reads the JSON back and compares it byte for byte. Any failure leaves the job on hold, with the reason in `batch/condor_logs/`. The particle stage is set by `stage` in `jss_skim.sub`.

A 100000-event file takes 2–5 minutes and about 70 MB of memory. The job needs disk space for a local copy of its input.

## Plotting

`plot_jss_1d.py` draws Herwig and Pythia distributions in the plotting style of the paper: Herwig as a red solid line, Pythia as a black dashed line, each with its statistical uncertainty as a shaded band.

```bash
python3 plot_jss_1d.py \
    --herwig herwig/model_a.json herwig/model_b.json \
    --pythia pythia/model_a.json pythia/model_b.json \
    --ratio --outdir plots --formats pdf png
```

- The k-th `--herwig` file and the k-th `--pythia` file are the same sample point. The script prints the pairing first, so check it when the two generators name their files differently. Either generator can be left out, and the lists can differ in length.
- `--ratio` adds a Herwig/Pythia pad, on a log scale from 0.2 to 2, below every panel whose point has both generators.
- The y axis, labelled "Density", is $1/N_\text{jets}\,dN/dx$: the fraction of a sample's jets in a bin divided by the bin width, so the area under each curve is 1, less the fraction of jets outside the plotted range. With `--norm events` it is $1/N_\text{events}\,dN/dx$ instead, and labelled so.
- The y axis is logarithmic; `--liny` makes it linear.
- The plotted variables default to `mass msd lha c2 tau21 tau32`. Choose others with `--variables`; any field of the JSON works.

The output, in `--outdir`:

| File | Content |
|---|---|
| `figures/<var1>_<var2>_…` | paper figures, one per `--figure` (default `lha,mass,msd` and `c2,tau21,tau32`): one row per variable, one column per sample point, point labels as column titles, one y range per row with y labels on the left column only, one legend at the bottom |
| `by_variable/<variable>` | one page per variable, one column per sample point, titled with its label: `--columns` (default 4) per row, `--per-page` (default 8) per page, further points on `<variable>_2`, … |
| `by_point/<point>/summary` | one page per sample point, one panel per variable (2 × 3 for the default six) |
| `by_point/<point>/<variable>` | each of those panels on its own |

`<point>` is the file name of the point's Pythia file, or of its Herwig file if it has none.

Sample-point labels come from `--labels`, one per point, in order; `\n` in a label starts a new line. Without `--labels`, a file name containing `LambdaNPHV_<L>_mpiLambda_<r>` or `LD<L>_MPI_OVER_LD<r>` gives "$\Lambda_D = L$ GeV, $m_{\pi_D}/\Lambda_D = r$", and any other file name is used as it is. `--herwig-label` and `--pythia-label` rename the generators (default "Herwig 7" and "Pythia 8").

`plot_jss_4variables.py` draws an alternative paper figure with the same code: one row each for LHA, the soft-drop mass, $C_2$ and $\tau_{32}$, and one column per sample point, so four points give a 4 × 4 figure. It takes every option of `plot_jss_1d.py`, and by default writes only this figure, as `figures/lha_msd_c2_tau32` in `--outdir`.

Useful options:

| Option | Effect |
|---|---|
| `--labels "model a" "model b"` | names of the sample points |
| `--figure lha,mass,msd` | variables of one paper figure, one row each; repeat for more figures |
| `--outputs figures` | make only some outputs: `figures`, `by_variable`, `by_point` (default: all) |
| `--ratio` | add the Herwig/Pythia ratio pads |
| `--norm jets` / `--norm events` | $1/N_\text{jets}\,dN/dx$ (shape, the default) or $1/N_\text{events}\,dN/dx$ |
| `--abseta-max 2.4` | keep jets with $\lvert\eta\rvert < 2.4$ |
| `--ptmin`, `--ptmax` | tighter $p_T$ window than the skim's |
| `--leading 2` | keep only the two hardest jets of each event |
| `--binning mass=0,250,50` | override one variable's binning; repeat for more |
| `--annotate`, `--title "text"` | write the jet selection, or a line of text, in every panel |
| `--liny`, `--ratio-range 0.5 1.5` | axis settings |
| `--line-scale 0.7` | multiply every line width (default 1) |

Uncertainties are statistical only: $\sqrt{N}$ for a bin with $N$ jets, scaled like the bin content. Ratio uncertainties add the two relative uncertainties in quadrature, which assumes independent samples. The skim stores no event weights, so the samples must be unweighted.

The script prints, for each file, how many jets it skipped because a value was invalid (−1) and how many fell outside the plotted range. It also warns if two files were skimmed with different settings.


