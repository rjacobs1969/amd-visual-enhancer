"""Command line."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from . import __version__
from .errors import EnhancerError
from .settings import (
    CODECS,
    DEINTERLACE,
    ENCODERS,
    MODELS,
    PRESETS,
    TARGETS,
    Settings,
    load_preset,
    preset_names,
    save_preset,
)

HELP = {
    "model": "neural model",
    "scale": "enlarge 1-4 times; 1 restores without enlarging",
    "target": f"exact size instead of --scale: {', '.join(TARGETS)} or WIDTHxHEIGHT",
    "strength": "0 = plain resize, 1 = full neural result",
    "denoise": "0-1; -1 = automatic",
    "tile": "tile edge in pixels; 0 = automatic",
    "neural": "0-1, DLSS 5 neural rendering (needs nvngx_dlssnr.dll from a game you own); 0 = off",
    "neural_color": "0-1, how much of its colour change to use",
    "neural_style": "0, 1 or 2",
    "neural_size": "lines up to which it works at full size, 256-2160; lower is faster",
    "sharpen": "0-1, contrast adaptive sharpening",
    "clarity": "-1 to 1, local contrast",
    "contrast": "-1 to 1",
    "vibrance": "-1 to 1",
    "warmth": "-1 to 1",
    "grain": "0-1, film grain",
    "deband": "smooth out colour banding",
    "lut": ".cube file",
    "deinterlace": "for interlaced video: auto = smooth 50/60 fps, single = 25/30 fps, "
    "film = rebuild the pictures of recorded cine film, off",
    "fps": "output frame rate, e.g. 60 or 59.94",
    "multiplier": "multiply the frame rate 1-8 times",
    "scene_cut": "0-1, lower finds more cuts; 0 turns it off",
    "deflicker": "0-1, calms shimmer between frames",
    "projector_flicker": "0-1, evens out pulsing brightness of cine film recorded from a screen",
    "codec": "video codec",
    "encoder": "gpu, cpu, or auto",
    "quality": "0-51 for video, lower is better",
    "ten_bit": "10-bit video (not for h264)",
    "image_quality": "1-100 for jpg, webp and avif",
}
CHOICES = {"model": MODELS, "codec": CODECS, "encoder": ENCODERS, "deinterlace": DEINTERLACE}


def _add_settings(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("settings (these win over --preset)")
    for f in dataclasses.fields(Settings):
        flag, kind = "--" + f.name.replace("_", "-"), type(f.default)
        text = f"{HELP[f.name]} (default: {f.default if f.default != '' else 'none'})"
        if kind is bool:
            group.add_argument(flag, action=argparse.BooleanOptionalAction, default=None, help=HELP[f.name])
        else:
            group.add_argument(flag, type=kind, choices=CHOICES.get(f.name), default=None, help=text,
                               metavar=None if f.name in CHOICES else kind.__name__.upper())  # fmt: skip


def settings_from(args: argparse.Namespace) -> Settings:
    values = load_preset(args.preset) if args.preset else {}
    for f in dataclasses.fields(Settings):
        if (given := getattr(args, f.name)) is not None:
            values[f.name] = given
    return Settings.from_dict(values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ave", description="Image and video enhancer for AMD GPUs on Linux.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run = commands.add_parser("enhance", help="enhance images, videos or folders")
    run.add_argument("inputs", nargs="+", type=Path, metavar="INPUT")
    run.add_argument("-o", "--output", type=Path, help="output file, or folder when there are several inputs")
    run.add_argument("-p", "--preset", help=f"one of {', '.join(PRESETS)}, a saved one, or a .json file")
    run.add_argument("--save-preset", metavar="NAME", help="also store these settings under a name")
    run.add_argument("-r", "--recursive", action="store_true", help="include subfolders")
    run.add_argument("--start", type=float, default=0.0, metavar="SECONDS", help="begin here (video)")
    run.add_argument("--length", type=float, default=0.0, metavar="SECONDS", help="only this much (video)")
    run.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    _add_settings(run)

    commands.add_parser("gui", help="open the desktop app")
    commands.add_parser("doctor", help="check the GPU, ffmpeg, encoders and models")
    commands.add_parser("benchmark", help="measure the speed of every model")
    commands.add_parser("gpus", help="list GPUs")
    commands.add_parser("presets", help="show the presets")
    commands.add_parser("download", help="fetch all models now, for offline use")
    commands.add_parser("worker", help="used by the desktop app")
    for name, sub in commands.choices.items():
        if name not in ("presets", "download", "gpus"):
            sub.add_argument("--gpu", default="auto", help="index or part of the name (default: AMD first)")
    return parser


def collect(inputs: list[Path], recursive: bool) -> list[Path]:
    from .pipeline import is_image, is_video

    files = []
    for item in inputs:
        if item.is_dir():
            found = item.rglob("*") if recursive else item.glob("*")
            files += sorted(p for p in found if p.is_file() and (is_image(p) or is_video(p)))
        elif not item.is_file():
            raise EnhancerError(f"{item} does not exist")
        elif not (is_image(item) or is_video(item)):
            raise EnhancerError(f"{item.name}: unsupported file type")
        else:
            files.append(item)
    if not files:
        raise EnhancerError("No images or videos found")
    return files


def _bar(done: int, total: int, unit: str) -> None:
    if sys.stderr.isatty():
        filled = 30 * done // max(total, 1)
        sys.stderr.write(f"\r  [{'#' * filled}{'.' * (30 - filled)}] {done}/{total} {unit} ")
        sys.stderr.flush()


def _download_bar(name: str, done: int, total: int) -> None:
    _bar(done >> 20, max(total >> 20, 1), f"MB {name}")
    if done == total and sys.stderr.isatty():
        sys.stderr.write("\n")


def enhance(args: argparse.Namespace) -> int:
    from .gpu import choose_gpu
    from .pipeline import Enhancer, default_output, is_image

    settings = settings_from(args)
    files = collect(args.inputs, args.recursive)
    to_folder = args.output and (len(files) > 1 or args.output.is_dir() or args.inputs[0].is_dir())
    if args.save_preset:
        print(f"Preset saved: {save_preset(args.save_preset, settings)}")
    gpu = choose_gpu(args.gpu)
    print(f"GPU: {gpu.name}")
    enhancer = Enhancer(gpu, _download_bar)
    failed = 0
    for source in files:
        output = args.output
        if to_folder or not output:
            output = default_output(source, settings, args.output if to_folder else None)
        try:
            if output.exists() and not args.overwrite:
                raise EnhancerError(f"{output} already exists (use --overwrite)")
            print(f"{source} -> {output}")
            if is_image(source):
                result = enhancer.image(source, output, settings, _bar)
            else:
                result = enhancer.video(source, output, settings, _bar, args.start, args.length)
        except EnhancerError as error:
            failed += 1
            print(f"\n  error: {error}", file=sys.stderr)
            continue
        if sys.stderr.isatty():
            sys.stderr.write("\r\033[K")
        speed = f", {result.frames} frames, {result.frames / result.seconds:.1f} fps" if result.encoder else ""
        with_encoder = f", {result.encoder}" if result.encoder else ""
        print(f"  done: {result.size[0]}x{result.size[1]} in {result.seconds:.1f} s{speed}{with_encoder}")
        for warning in result.warnings:
            print(f"  note: {warning}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "enhance":
            return enhance(args)
        if args.command == "gui":
            from .gui import main as gui

            return gui(args.gpu)
        if args.command == "worker":
            from .worker import serve

            return serve(args.gpu)
        if args.command in ("doctor", "benchmark"):
            from . import doctor

            return doctor.run(args.gpu) if args.command == "doctor" else doctor.benchmark(args.gpu)
        if args.command == "gpus":
            from .gpu import list_gpus

            for gpu in list_gpus():
                print(f"{gpu.index}: {gpu.name}")
        elif args.command == "presets":
            for name in preset_names():
                print(f"{name}: {json.dumps(load_preset(name))}")
        elif args.command == "download":
            from . import models

            for name in models.FILES:
                print(models.fetch(name, _download_bar))
        return 0
    except EnhancerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
