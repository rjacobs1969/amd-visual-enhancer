# AMD Visual Enhancer

Improves images and videos on AMD GPUs under Linux: upscaling, restoration, DLSS 5 neural rendering, sharpening and
colour, frame interpolation and hardware encoding. Made for the Radeon 8060S (Strix Halo) on CachyOS. It runs on plain
Vulkan (Mesa RADV); ROCm, CUDA and Wine are not needed.

## Install

```sh
sudo pacman -S --needed vulkan-radeon ffmpeg shaderc python
./install.sh
ave doctor
```

`install.sh` creates `.venv` in this folder, links `ave` into `~/.local/bin` and adds a menu entry. The upscaling and
interpolation models (65 MB) are downloaded and checked on first use, or all at once with `ave download`.

## Use

```sh
ave gui                                        # desktop app: queue, before/after view, all settings
ave enhance photo.jpg                          # 2x, saved as photo_enhanced.jpg
ave enhance clip.mp4 --target 2160p -p dlss5   # 4K with DLSS 5 neural rendering
ave enhance clip.mp4 --fps 60 --codec av1      # smoother, AV1 on the GPU
ave enhance folder/ -o results/ -p natural
ave enhance --help                             # every setting
ave benchmark                                  # speed of each step on this GPU
```

Presets: `natural`, `detail`, `neural-look`, `cinematic`, `old-video`, `cine-film`, `anime`, `dlss5` (upscaling plus neural
rendering), `dlss5-only` and `resize-only`. Save your own with `--save-preset NAME` or in the app.

Interlaced video (MiniDV, DVD, broadcasts) becomes smooth 50 or 60 fps video; `--deinterlace single` gives 25 or 30 fps
in half the time. For old tapes:

```sh
ave enhance tape.dv -p old-video --target 1080p
ave enhance film.dv -p cine-film --target 1080p     # 8 mm film recorded from a projection screen
```

`cine-film` finds the real film pictures in the recording, rebuilds each from its two cleanest half pictures and enhances
it once (`--deinterlace film`). It also evens out the pulsing light of the projector (`--projector-flicker`). The pictures
keep their own times, so a projector that changes speed stays in step with the sound. Add `--fps 50` for smooth motion,
interpolated between the real pictures.

Tapes that were re-encoded are often marked as progressive although they are interlaced; that is recognised
from the picture.

The order of work is: projector flicker, deinterlacing, noise filter, upscaling, neural rendering, frame interpolation, look, encoding. Sound, subtitles
and chapters are copied; sound is converted only when the output format cannot hold it. HDR input becomes SDR.

## Examples

![DLSS 5 neural rendering on a 3D character](amd_visual_enhancer/Example/compare-dlss5.jpg)

[![8 mm film, recording and result](amd_visual_enhancer/Example/film-before-after.jpg)](amd_visual_enhancer/Example/film-before-after.mp4)

An 8 mm film recorded from a projection screen, before and after `cine-film` (click for the video).

More comparisons, with the commands that made them, are in
[amd_visual_enhancer/Example](amd_visual_enhancer/Example/README.md).

## DLSS 5 neural rendering

This step is off unless `nvngx_dlssnr.dll`, from a game you own, is in this folder, in
`~/.local/share/amd-visual-enhancer/`, or at the path in `AVE_DLSSNR`. The program does not run the DLL. It reads the
network's weights from it and runs its own Vulkan version of the network.

- `--neural 0..1` sets the amount, `--neural-color 0` keeps the original colours, `--neural-style 0..2` picks a style.
- Above `--neural-size` lines (1080), the correction is computed on a smaller picture and enlarged. Lower is faster.
- Games also give DLSS motion vectors and the previous frame. A video has none, so each frame is handled on its own.
- Only the 310.8.0.0 file has been tried. A version with a different network is refused with an error.

**Do not publish the DLL or weights taken from it.** They belong to NVIDIA. `.gitignore` excludes them, and the program
never writes the weights to disk.

## Problems

- `ave doctor` checks the driver, ffmpeg, the encoders and each network.
- `--gpu` takes a number or part of a name from `ave gpus`. AMD is preferred by default.
- Out of memory: lower `--tile` or `--neural-size`.
- `--encoder cpu` when the video engine misbehaves with a certain size.
- `AVE_DEBUG=1` shows driver messages.

## Development

```sh
uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/python -m pytest
```

Tests that need a GPU or the DLL are skipped when it is missing. `tests/nr_reference.py` is the neural rendering network
in plain NumPy, which the Vulkan version is compared with.

## License

The code is under the [MIT license](LICENSE). The example pictures and video are not: see their
[credit](amd_visual_enhancer/Example/README.md#picture-credit). [THIRD-PARTY.md](THIRD-PARTY.md) lists the projects this
builds on.
