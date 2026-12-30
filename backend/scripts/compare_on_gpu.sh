#!/usr/bin/env bash
# Compare separation models on a rented GPU machine, from your own computer.
#
#   scripts/compare_on_gpu.sh SONGS USER@HOST [options]
#
# SONGS is a folder with one subfolder per song, each with truth/<stem>.wav
# (vocals, drums, bass, other: these get scored) or mix.wav (only listened to).
#
# Options:
#   -p PORT, -i KEYFILE   passed to ssh
#   -o FOLDER             where results go (default ./gpu-compare-<date>-<time>)
#   -- ARGS               passed to compare_models.py, for example
#                         -- --models htdemucs_ft deformer_s:fp16 deformer_m:bf16
#
# It uploads this checkout's backend and the songs (named song-01, song-02...,
# not by their real names), installs everything, runs the comparison, downloads
# the results, and deletes the songs from the machine, also when it fails.
# It does NOT switch the machine off: do that yourself, it bills until you do.
#
# Needs bash, ssh and tar here (on Windows: WSL), and a Linux machine with an
# NVIDIA GPU, Python 3.10+ and 15 GB of free disk there. The ssh connection must
# allow plain commands: on RunPod use "SSH over exposed TCP", not the proxy.
#
# DeFormer is licensed for non-commercial use only (CC BY-NC 4.0).
set -euo pipefail

usage() { sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p}' "$0"; exit "${1:-2}"; }
die() { echo "error: $*" >&2; exit 1; }
say() { printf '\n--- %s\n' "$*"; }

ssh_opts=(-o ServerAliveInterval=15 -o ServerAliveCountMax=8)
positional=() ; compare_args=() ; out=""
while (($#)); do
    case $1 in
        -h|--help) usage 0 ;;
        -p|-i) (($# > 1)) || usage; ssh_opts+=("$1" "$2"); shift 2 ;;
        -o) (($# > 1)) || usage; out=$2; shift 2 ;;
        --) shift; compare_args=("$@"); break ;;
        -*) echo "unknown option: $1" >&2; usage ;;
        *) positional+=("$1"); shift ;;
    esac
done
((${#positional[@]} == 2)) || usage
songs=${positional[0]} ; host=${positional[1]}
[[ -d $songs ]] || die "no such folder: $songs"
backend=$(cd "$(dirname "$0")/.." && pwd)
out=${out:-gpu-compare-$(date +%Y%m%d-%H%M%S)}
[[ ! -e $out ]] || die "$out already exists"
compare_quoted=""
((${#compare_args[@]} == 0)) || compare_quoted=$(printf '%q ' "${compare_args[@]}")

remote() { ssh "${ssh_opts[@]}" "$host" "$@"; }

staging=$(mktemp -d)
box=""
started=0
finish() {
    local code=$?
    trap '' INT TERM HUP  # don't let a second Ctrl-C stop the cleanup
    trap - EXIT
    rm -rf "$staging"
    if [[ -n $box ]]; then
        # Also stops the comparison if it is still running (Ctrl-C, lost connection).
        # (bash, because plain sh on Debian and Ubuntu can't kill a group.)
        if remote "bash -s -- '$box'" <<'CLEAN'
[[ ! -f $1/pid ]] || { kill -TERM -- "-$(cat "$1/pid")" 2> /dev/null && sleep 2; }
rm -rf "$1"
CLEAN
        then
            echo "Deleted the songs from the machine."
        else
            echo "WARNING: could not delete $box on $host: your songs may still be there." >&2
        fi
    fi
    ((started == 0)) || printf '\n*** The machine is STILL RUNNING and billing. Shut it down now if you are done. ***\n'
    exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 129' HUP
trap 'exit 143' TERM

# ------------------------------------------------------------------ songs
# Links, not copies. The list of real names stays on this computer.
mkdir "$staging/songs"
n=0
for dir in "$songs"/*/; do
    dir=$(cd "$dir" && pwd)
    id=$(printf 'song-%02d' $((n + 1)))
    found=0
    mkdir -p "$staging/songs/$id"
    if [[ -d $dir/truth ]]; then
        for stem in vocals drums bass other; do
            [[ -f $dir/truth/$stem.wav ]] || continue
            mkdir -p "$staging/songs/$id/truth"
            ln -s "$dir/truth/$stem.wav" "$staging/songs/$id/truth/$stem.wav"
            found=1
        done
    fi
    if ((found == 0)); then
        for ext in wav flac aif aiff mp3 ogg; do
            if [[ -f $dir/mix.$ext ]]; then
                ln -s "$dir/mix.$ext" "$staging/songs/$id/mix.$ext"
                found=1
                break
            fi
        done
    fi
    if ((found == 0)); then
        echo "skipping ${dir##*/}: no truth/<stem>.wav or mix.wav" >&2
        rmdir "$staging/songs/$id"
        continue
    fi
    n=$((n + 1))
    printf '%s\t%s\n' "$id" "${dir##*/}" >> "$staging/names.tsv"
done
((n > 0)) || die "no songs in $songs"

# ------------------------------------------------------------------ upload
say "Connecting to $host"
box=$(remote 'umask 077; mktemp -d "$HOME/stemprompt-compare.XXXXXX"' < /dev/null | tail -n 1)
[[ $box == /*/stemprompt-compare.* ]] || { bad=$box; box=""; die "unexpected reply from the machine: $bad"; }
started=1

say "Uploading $n songs ($(du -shL "$staging/songs" | cut -f1)) and the backend"
tar -C "$backend" --exclude='.venv*' --exclude=__pycache__ --exclude='*.egg-info' \
    --exclude='*.log' --exclude='gpu-compare-*' -czf - pyproject.toml stemprompt scripts \
    | remote "mkdir '$box/backend' && tar -C '$box/backend' -xzf -"
tar -C "$staging" -chf - songs | remote "tar -C '$box' --no-same-owner -xf -"

# ------------------------------------------------------------------ install
say "Installing (a few minutes the first time)"
hint=$(sed -n '/^INSTALL_HINT/,/)$/p' "$backend/stemprompt/separators/deformer_sep.py" \
       | grep -o '"[^"]*"' | tr -d '"\n')
deformer=${hint#pip install --no-deps }
[[ $deformer == git+https://* ]] || die "couldn't read the DeFormer version from deformer_sep.py"
remote "bash -s -- '$box' '$deformer'" <<'REMOTE'
{   # read the whole script before running it: apt or pip could eat stdin
set -euo pipefail
box=$1 deformer=$2
py=python3
"$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || { echo "error: the machine needs Python 3.10 or newer" >&2; exit 1; }

# Fresh containers often lack git or the venv module.
missing=()
command -v git > /dev/null || missing+=(git)
"$py" -c 'import venv, ensurepip' 2> /dev/null || missing+=(python3-venv)
if ((${#missing[@]})); then
    sudo=""; [[ $(id -u) == 0 ]] || sudo="sudo -n"
    $sudo apt-get update -qq && $sudo apt-get install -y -qq "${missing[@]}" > /dev/null
fi

# GPU images usually ship a torch that matches their driver: use it if it works
# and is new enough for DeFormer. The environment is kept for the next run.
env=$HOME/.stemprompt-compare-env
flags=() ; constraint=$box/constraints.txt ; : > "$constraint"
if ver=$("$py" - 2> /dev/null <<'PY'
import torch
assert torch.cuda.is_available()
assert tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 6)
print(torch.__version__)
PY
); then
    echo "Using the machine's torch $ver"
    flags=(--system-site-packages)
    echo "torch==$ver" > "$constraint"
fi
[[ -x $env/bin/python ]] || "$py" -m venv ${flags[@]+"${flags[@]}"} "$env"
pip=("$env/bin/python" -m pip install -q --disable-pip-version-check)
"${pip[@]}" -c "$constraint" "$box/backend[demucs]"
"${pip[@]}" --no-deps "$deformer"
"$env/bin/python" - <<'PY'
import torch
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, {p.total_memory / 2**30:.0f} GB, torch {torch.__version__}")
else:
    print(f"torch {torch.__version__} sees no GPU")
PY
exit 0
}
REMOTE

# ------------------------------------------------------------------ run
say "Comparing"
status=0
# Fails early rather than spending paid hours on the CPU. An explicit
# "--device cpu" after it wins.
# It gets its own process group, so finish() can stop all of it after Ctrl-C.
remote "cat > '$box/run.sh'" <<RUN
echo \$\$ > '$box/pid'
cd '$box'
mkdir tmp
export PYTHONUNBUFFERED=1 TMPDIR='$box/tmp'  # mixes and stems get deleted too
exec "\$HOME/.stemprompt-compare-env/bin/python" backend/scripts/compare_models.py \
    songs results --device cuda $compare_quoted
RUN
remote "setsid -w bash '$box/run.sh'" < /dev/null || status=$?

say "Downloading results"
mkdir -p "$out"
cp "$staging/names.tsv" "$out/names.tsv"
if remote "test -d '$box/results' && tar -C '$box/results' -cf - ." < /dev/null | tar -C "$out" -xf -; then
    echo "Results: $out/summary.md"
    echo "Listen:  $out/listen/   (names.tsv says which song is which)"
else
    echo "No results to download." >&2
    ((status)) || status=1
fi
((status == 0)) || echo "Something failed: see the messages above and summary.md." >&2
exit "$status"
