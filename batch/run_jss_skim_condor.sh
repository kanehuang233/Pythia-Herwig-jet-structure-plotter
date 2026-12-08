#!/usr/bin/env bash
# HTCondor job: run skim_jss_to_json.C on one Delphes ROOT file and publish the output.
#
# Usage: run_jss_skim_condor.sh INPUT OUTDIR [STAGE]
#   INPUT   Delphes ROOT file: an XRootD URL (root://host//path/file.root) or a
#           path the worker node can read
#   OUTDIR  output directory: an XRootD URL or a path the worker node can write
#   STAGE   particle stage for the skim: visible (default), darkHadron or smHadron
# Writes OUTDIR/<input name>.json and OUTDIR/<input name>.log.
#
# The job environment needs ROOT and DELPHES_DIR, the Delphes build directory
# (the one holding libDelphes.so). If PYTHIA8 is set, $PYTHIA8/lib is added to
# the library path too. skim_jss_to_json.C must be in the working directory
# (jss_skim.sub transfers it).
set -euo pipefail
cd -- "${_CONDOR_SCRATCH_DIR:-$PWD}"

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 INPUT OUTDIR [STAGE]" >&2
    exit 2
fi
input=$1
outdir=${2%/}
stage=${3:-visible}
stem=$(basename -- "$input" .root)
# The file name and the stage go into a ROOT C++ expression.
[[ "$stem" =~ ^[A-Za-z0-9_.-]+$ ]] || { printf 'Unexpected input file name: %s\n' "$input" >&2; exit 2; }
[[ "$stage" =~ ^(visible|darkHadron|smHadron)$ ]] || { printf 'Unknown stage: %s\n' "$stage" >&2; exit 2; }

: "${DELPHES_DIR:?Set DELPHES_DIR to the Delphes build directory}"
export LD_LIBRARY_PATH="${PYTHIA8:+$PYTHIA8/lib:}$DELPHES_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROOT_INCLUDE_PATH="$DELPHES_DIR:$DELPHES_DIR/external${ROOT_INCLUDE_PATH:+:$ROOT_INCLUDE_PATH}"

is_xrootd() { [[ $1 == root://* ]]; }

# Read from the local disk rather than streaming the input.
if is_xrootd "$input"; then
    xrdcp --nopbar --cksum adler32 "$input" "$stem.root"
else
    cp -- "$input" "$stem.root"
fi

root -l -b -q "skim_jss_to_json.C(\"$stem.root\", \"$stem.json\", \"$stage\")" > "$stem.log" 2>&1 || {
    tail -n 30 "$stem.log" >&2
    exit 1
}
if ! grep -qxF '# Completed JSS extraction' "$stem.log"; then
    tail -n 30 "$stem.log" >&2
    exit 1
fi

# The JSON must parse completely and every row must match the field list.
python3 - "$stem.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["n_jets"] == len(d["jets"]), "n_jets does not match the number of rows"
assert all(len(row) == len(d["fields"]) for row in d["jets"]), "a row does not match the field list"
print(f"{sys.argv[1]}: {d['n_jets']} jets from {d['n_events_read']} events")
EOF

# Storage systems (EOS among them) have accepted broken files while the copy
# reported success, so the published JSON is read back and compared byte for byte.
if is_xrootd "$outdir"; then
    server=${outdir#root://}
    server=${server%%/*}
    path=${outdir#"root://$server"}
    while [[ $path == //* ]]; do path=${path#/}; done
    xrdfs "root://$server" mkdir -p "$path"
    for file in "$stem.json" "$stem.log"; do
        xrdcp --nopbar --force --posc --rm-bad-cksum --cksum adler32 "$file" "$outdir/$file"
    done
    xrdcp --nopbar --force "$outdir/$stem.json" readback.json
else
    mkdir -p -- "$outdir"
    cp -- "$stem.json" "$stem.log" "$outdir/"
    cp -- "$outdir/$stem.json" readback.json
fi
if ! cmp -s "$stem.json" readback.json; then
    printf 'Published copy of %s differs from the local file\n' "$stem.json" >&2
    exit 1
fi
printf 'Published %s/%s.json\n' "$outdir" "$stem"
