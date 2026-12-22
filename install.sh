#!/usr/bin/env bash
# Sets up .venv in this folder, links `ave` into ~/.local/bin and adds a menu entry. Never uses sudo.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
here=$PWD

missing=()
command -v ffmpeg >/dev/null || missing+=(ffmpeg)
command -v glslc >/dev/null || missing+=(shaderc)
command -v python3 >/dev/null || missing+=(python)
if ! compgen -G '/usr/share/vulkan/icd.d/*.json' >/dev/null; then missing+=(vulkan-radeon); fi
if ((${#missing[@]})); then
    echo "Install these first:  sudo pacman -S --needed ${missing[*]}" >&2
    exit 1
fi

if command -v uv >/dev/null; then
    [[ -x .venv/bin/python ]] || uv venv --quiet .venv
    uv pip install --quiet --python .venv/bin/python -e .
else
    [[ -x .venv/bin/python ]] || python3 -m venv .venv
    .venv/bin/python -m pip install --quiet -e .
fi

bin=$HOME/.local/bin
menu=${XDG_DATA_HOME:-$HOME/.local/share}/applications
mkdir -p "$bin" "$menu"
if [[ -e $bin/ave && ! -L $bin/ave ]]; then
    echo "$bin/ave already exists and is not a link, so it was left alone. Use $here/.venv/bin/ave" >&2
else
    ln -sfn "$here/.venv/bin/ave" "$bin/ave"
fi
cat >"$menu/amd-visual-enhancer.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=AMD Visual Enhancer
Comment=Improve images and videos on the GPU
Exec="$here/.venv/bin/ave" gui
Icon=applications-multimedia
Categories=AudioVideo;Video;
Terminal=false
DESKTOP

echo "Installed. Next: ave doctor"
case ":$PATH:" in *":$bin:"*) ;; *) echo "Note: $bin is not in your PATH." ;; esac
