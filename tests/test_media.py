import json
import subprocess
import threading
from fractions import Fraction

import numpy as np
import pytest
from conftest import ffmpeg, frames, psnr
from PIL import Image

from amd_visual_enhancer import media, nr_weights
from amd_visual_enhancer.errors import EnhancerError
from amd_visual_enhancer.pipeline import Cancelled, Enhancer, default_output, load_image, save_image
from amd_visual_enhancer.settings import PRESETS, Settings

PLAIN = Settings(model="none", scale=1, codec="ffv1")
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
TO_709 = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"


@pytest.fixture(scope="module")
def enhancer(gpu):
    return Enhancer(gpu)


def probe(path, *what):
    command = ["ffprobe", "-v", "error", "-of", "json", "-show_streams", "-show_format", *what, path]
    return json.loads(subprocess.run(command, check=True, capture_output=True).stdout)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """Two seconds, 25 fps. At 1.0 s the picture turns white and a tone starts."""
    path = tmp_path_factory.mktemp("clip") / "clip.mkv"
    ffmpeg("-f", "lavfi", "-i", "color=0x204060:s=192x128:r=25:d=2", "-f", "lavfi", "-i", "sine=1000:r=48000:d=2",
           "-filter_complex", f"[0]drawbox=c=white:t=fill:enable='gte(t,1)',{TO_709}[v];[1]volume='gte(t,1)':eval=frame[a]",
           "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "8", *BT709, "-c:a", "flac", path)  # fmt: skip
    return path


def flash_and_beep(path, width, height):
    """When the picture turns white and when the tone starts, in seconds on the file's own clock."""
    found = probe(path, "-select_streams", "v", "-show_entries", "frame=pts_time")["frames"]
    times = [float(f["pts_time"]) for f in found]
    bright = frames(path, width, height).mean((1, 2, 3)) > 0.8
    flash = times[int(np.argmax(bright))]
    audio = next(s for s in probe(path)["streams"] if s["codec_type"] == "audio")
    sound = np.frombuffer(ffmpeg("-i", path, "-map", "0:a", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"), "<f4")
    return flash, float(audio["start_time"]) + int(np.argmax(np.abs(sound) > 0.02)) / 48000


def test_colours_do_not_change(enhancer, tmp_path):
    source, output = tmp_path / "bars.mkv", tmp_path / "out.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=256x144:r=10:d=1", "-vf", TO_709, "-c:v", "libx264", "-crf", "4", *BT709,
           source)  # fmt: skip
    enhancer.video(source, output, PLAIN)
    before, after = frames(source, 256, 144), frames(output, 256, 144)
    assert len(before) == len(after) == 10
    assert np.abs((after - before).mean((0, 2, 3))).max() < 0.5 / 255
    assert psnr(before, after) > 40


def test_look_filters_are_neutral_at_zero_and_work_otherwise(gpu, picture):
    size = (picture.shape[2], picture.shape[1])
    neutral = media.finish_image(picture, Settings(model="none", scale=1), size, gpu)
    assert psnr(neutral, picture) > 45
    look = lambda **values: media.finish_image(picture, Settings(model="none", scale=1, **values), size, gpu)
    detail = lambda x: np.abs(np.diff(x, axis=2)).mean()
    assert detail(look(sharpen=1.0)) > 1.05 * detail(picture)
    assert detail(look(grain=1.0)) > 1.05 * detail(picture)
    assert look(contrast=1.0).std() > picture.std()
    warm = look(warmth=1.0) - picture
    assert warm[0].mean() > warm[2].mean()
    grey = lambda x: np.abs(x - x.mean(0)).mean()
    assert grey(look(vibrance=1.0)) > grey(picture) > grey(look(vibrance=-1.0))


def test_debanding_smooths_steps_and_nothing_else(gpu, picture):
    ramp = np.linspace(60, 76, 512)
    steps = np.broadcast_to(np.floor(ramp) / 255, (3, 96, 512)).astype(np.float32)
    result = media.finish_image(steps, Settings(model="none", scale=1, deband=True), (512, 96), gpu)
    # Pixels are sampled at random, so look at whole columns: closer to the smooth ramp than the steps were.
    error = lambda x: (x.mean((0, 1)) * 255 - ramp)[32:-32].std()
    assert psnr(result, steps) > 45 and error(result) < 0.7 * error(steps)


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_keeps_the_picture(enhancer, clip, picture, tmp_path, name):
    """A preset changes the look, but the result is still clearly the same picture, for images and video."""
    settings = Settings.from_dict(PRESETS[name] | {"scale": 1, "codec": "ffv1"})
    if settings.neural and nr_weights.find_dll() is None:
        pytest.skip("no DLL")
    assert psnr(enhancer.frame(picture, settings), picture) > 20
    output = tmp_path / "out.mkv"
    enhancer.video(clip, output, settings, length=0.2)
    assert psnr(frames(output, 192, 128)[0], frames(clip, 192, 128)[0]) > 20


def test_a_shader_failure_is_an_error(gpu, picture, monkeypatch):
    monkeypatch.setattr(media, "build", lambda settings: "//!HOOK MAIN\n//!BIND HOOKED\nvec4 hook() { nonsense }\n")
    with pytest.raises(EnhancerError, match="GPU filters failed|filter failed"):
        media.finish_image(picture, Settings(sharpen=0.5), (240, 180), gpu)


BOX_X, BOX_STEP = 20, 4  # where the box of the interlaced clips starts, and pixels it moves per field


def interlaced(path, size, rate, aspect, order, pix_fmt, *codec):
    """A white box that moves with every field, with a tone. Made from full frames, so the truth is known."""
    ffmpeg("-f", "lavfi", "-i", f"color=0x305070:s={size}:r={rate}:d=1,format=yuv444p",
           "-f", "lavfi", "-i", f"color=white:s=60x200:r={rate}:d=1", "-f", "lavfi", "-i", "sine=1000:r=48000:d=1",
           "-filter_complex", f"[0][1]overlay=x={BOX_X}+{BOX_STEP}*n:y=150,"
           f"tinterlace=interleave_{'bottom' if order == 'bff' else 'top'},setfield={order},setsar={aspect},"
           f"format={pix_fmt}[v]", "-map", "[v]", "-map", "2:a", "-ac", "2", *codec, path)  # fmt: skip
    return path


PAL, NTSC = ("720x576", "50", "16/15", "bff", "yuv420p"), ("720x480", "60000/1001", "8/9", "bff", "yuv411p")
DV = ("-c:v", "dvvideo", "-c:a", "pcm_s16le")
DVD = ("-c:v", "mpeg2video", "-q:v", "2", "-flags", "+ilme+ildct", "-f", "vob")


@pytest.mark.parametrize("name, source, codec, width, rate", [
    ("pal.dv", PAL, DV, 768, "50/1"), ("pal.avi", PAL, DV, 768, "50/1"), ("ntsc.dv", NTSC, DV, 640, "60000/1001"),
    ("ac3.VOB", (*PAL[:3], "tff", "yuv420p"), (*DVD, "-c:a", "ac3"), 768, "50/1"),
    ("pcm.vob", (*PAL[:3], "tff", "yuv420p"), (*DVD, "-c:a", "pcm_dvd"), 768, "50/1"),
])  # fmt: skip
def test_interlaced_tape_and_disc(enhancer, tmp_path, name, source, codec, width, rate):
    clip, output = interlaced(tmp_path / name, *source, *codec), tmp_path / "out.mkv"
    height = int(source[0].split("x")[1])
    result = enhancer.video(clip, output, PLAIN)
    video, audio = probe(output)["streams"]
    # Matroska rounds its frame duration, so 60000/1001 comes back slightly different.
    assert float(Fraction(video["r_frame_rate"])) == pytest.approx(float(Fraction(rate)), abs=1e-3)
    assert result.size == (width, height) and audio["codec_type"] == "audio"
    assert abs(float(probe(output)["format"]["duration"]) - 1) < 0.06
    # The box moves on by the same step in every frame. With the wrong field order it would jump back and forth.
    rows = frames(output, width, height)[:, :, 200:300].mean((1, 2))
    left = np.array([np.argmax(row > 0.6) for row in rows])[2:-3] * 720 / width
    assert np.all(np.abs(np.diff(left) - BOX_STEP) <= 2), left
    assert abs(np.diff(left).mean() - BOX_STEP) < 0.15
    # No combing: neighbouring lines inside the box's edge agree.
    middle = frames(output, width, height)[10, 1, 200:300]
    assert np.abs(np.diff(middle, axis=0)).max() < 0.2


def textured(path, fields, order, *codec):
    """Stores the given 576-line grey pictures as the fields of an interlaced clip."""
    lines = (0, 1) if order == "tff" else (1, 0)
    raw = b""
    for a, b in zip(fields[::2], fields[1::2]):
        frame = np.empty((576, 720), np.uint8)
        frame[lines[0] :: 2], frame[lines[1] :: 2] = a[lines[0] :: 2], b[lines[1] :: 2]
        raw += frame.tobytes()
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "720x576", "-r", "25"]
    subprocess.run(
        [*command, "-i", "-", "-vf", "scale=out_range=tv,format=yuv420p", *codec, path], input=raw, check=True
    )
    return path


DV_LIKE = ("-c:v", "libx264", "-crf", "12")


def scene(seed, light, count, speed=3, pulse=0.15):
    """A soft random picture that slides along, seen in pulsing light. Gives one picture per field."""
    small = np.random.default_rng(seed).uniform(0.25, 0.75, (12, 40))
    big = np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((1600, 576), Image.Resampling.BICUBIC))
    pulse = 1 + pulse * np.sin(2 * np.pi * 6.7 / 50 * np.arange(count))
    return [
        (big[:, speed * n : speed * n + 720] * light * pulse[n]).clip(0, 255).astype(np.uint8) for n in range(count)
    ]


@pytest.mark.parametrize("order", ["tff", "bff"])
def test_wrongly_marked_interlacing_is_recognised(tmp_path, order):
    codec = ("-c:v", "libx264", "-crf", "12")
    clip = textured(tmp_path / "a.mp4", scene(1, 0.9, 200), order, *codec)
    info = media.probe(clip)
    assert not info.interlaced
    found = info.for_settings(PLAIN)
    assert (found.interlaced, found.order, found.deinterlace, found.fps) == (True, order, "send_field", 50)
    assert not info.for_settings(PLAIN.with_changes({"deinterlace": "off"})).deinterlace
    twice = [picture for picture in scene(1, 0.9, 100) for _ in range(2)]
    assert not media.probe(textured(tmp_path / "b.mp4", twice, order, *codec)).for_settings(PLAIN).interlaced


def test_field_order_from_uncertain_counts():
    assert media.field_order(157, 43, 0) == "tff"  # measured on a real tape: film pictures blend in some fields
    assert media.field_order(10, 300, 20) == "bff"
    assert media.field_order(40, 5, 155) == media.field_order(9, 0, 0) == media.field_order(0, 0, 0) == ""


@pytest.mark.parametrize("how, rate", [("single", 1), ("auto", 2)])
def test_projector_flicker(enhancer, tmp_path, how, rate):
    clip = textured(tmp_path / "a.mp4", scene(1, 1.0, 100) + scene(2, 0.5, 100), "tff", "-c:v", "libx264", "-crf", "12")
    light = {}
    for amount in (0, 1):
        output = tmp_path / f"{amount}.mkv"
        settings = PLAIN.with_changes({"deinterlace": how, "projector_flicker": amount})
        assert enhancer.video(clip, output, settings).frames == 100 * rate
        light[amount] = frames(output, 720, 576).mean((1, 2, 3))
    cut = 50 * rate
    for part in (slice(2, cut - 2), slice(cut + 2, -2)):
        before, after = (np.abs(np.diff(np.log(light[n][part]))).mean() for n in (0, 1))
        assert after < before / 5
    # The scene change stays a single step: the frames beside it have the light of their own scene.
    assert light[1][cut - 2] == pytest.approx(light[1][5 : cut - 5].mean(), rel=0.06)
    assert light[1][cut + 1] == pytest.approx(light[1][cut + 5 : -5].mean(), rel=0.06)


def test_projector_flicker_leaves_a_steady_clip_alone(enhancer, tmp_path):
    clip = interlaced(tmp_path / "a.dv", *PAL, *DV)
    made = []
    for amount in (0, 1):
        output = tmp_path / f"{amount}.mkv"
        enhancer.video(clip, output, PLAIN.with_changes({"projector_flicker": amount}))
        made.append(frames(output, 768, 576))
    assert made[0].shape == made[1].shape and np.abs(made[0] - made[1]).mean() < 0.004


FILM = np.cumsum(
    [0, *np.linspace(50 / 14, 50 / 19, 60)]
)  # when each film picture starts, in fields: 14 to 19 per second


def filmed(path, order, pulse=0.0):
    """Cine film, 6 pixels of movement per picture, recorded with 50 fields per second by a projector that speeds up."""
    shown = scene(3, 0.9, len(FILM), speed=6, pulse=0)
    # Fine lines, which only a complete frame can show.
    for n, shot in enumerate(shown):
        shown[n] = np.where(np.arange(576)[:, None] % 48 < 2, 235, shot).astype(np.uint8)
    count = int(FILM[-1]) // 2 * 2
    which = np.searchsorted(FILM, np.arange(count) + 0.5) - 1
    light = 1 + pulse * np.sin(2 * np.pi * 6.7 / 50 * np.arange(count))
    fields = [(shown[k] * light[n]).clip(0, 255).astype(np.uint8) for n, k in enumerate(which)]
    return textured(path, fields, order, "-c:v", "libx264", "-crf", "8"), shown, which


@pytest.mark.parametrize("order, pulse", [("tff", 0.12), ("bff", 0.0)])
def test_film_pictures_are_rebuilt(enhancer, tmp_path, order, pulse):
    clip, shown, which = filmed(tmp_path / "a.mp4", order, pulse)
    errors = {}
    for how in ("film", "auto"):
        output = tmp_path / f"{how}.mkv"
        settings = PLAIN.with_changes({"deinterlace": how, "projector_flicker": float(pulse > 0)})
        assert enhancer.video(clip, output, settings).frames == len(which)
        made = frames(output, 720, 576).mean(1)
        right = np.stack([shown[k] for k in which]) / 255
        made *= (right.mean((1, 2)) / made.mean((1, 2)))[:, None, None]  # this is about detail, not brightness
        errors[how] = np.abs(made - right)[8:-8, 20:-20, 20:-20].mean((1, 2))
        if how == "film":
            # Every frame shows the picture of its own moment, give or take one field at the changes.
            small = np.stack(shown)[:, 5::9, 5::9] / 255
            near = np.abs(made[:, None, 5::9, 5::9] - small[None]).mean((2, 3)).argmin(1)
            assert np.mean(near == which) > 0.9 and np.abs(near - which).max() <= 1
            assert len(set(near)) >= len(set(which)) - 2
    assert np.median(errors["film"]) < 0.8 * np.median(errors["auto"])


def test_film_motion_becomes_even(enhancer, tmp_path):
    clip, shown, which = filmed(tmp_path / "a.mp4", "tff")
    uneven = {}
    for fps in (0, 50):
        output = tmp_path / f"{fps}.mkv"
        assert enhancer.video(clip, output, PLAIN.with_changes({"deinterlace": "film", "fps": fps})).frames == len(
            which
        )
        rows = frames(output, 720, 576).mean(1)[:, 100:476].mean(1)
        rows -= rows.mean(1, keepdims=True)
        # Where the first frame is found again in each later one: the distance the picture has moved.
        moved = []
        for a, b in zip(rows[10:-10], rows[11:-9]):
            errors = [np.abs(a[s : 640 + s] - b[:640]).mean() for s in range(12)]
            moved.append(int(np.argmin(errors)))
        uneven[fps] = np.std(moved)
    assert uneven[50] < 0.4 * uneven[0]


def test_film_mode_with_ordinary_clips(enhancer, tmp_path):
    video = interlaced(tmp_path / "video.dv", *PAL, *DV)  # every field is another moment
    assert enhancer.video(video, tmp_path / "video.mkv", PLAIN.with_changes({"deinterlace": "film"})).frames == 50
    still = textured(tmp_path / "still.mp4", scene(1, 0.9, 1) * 60, "tff", *DV_LIKE)
    info = media.probe(still)
    settings = PLAIN.with_changes({"deinterlace": "film"})
    assert not info.for_settings(settings).deinterlace  # progressive: nothing to rebuild
    assert enhancer.video(still, tmp_path / "still.mkv", settings).frames == 30


def test_deinterlacing_can_be_halved_or_turned_off(enhancer, tmp_path):
    clip = interlaced(tmp_path / "a.dv", *PAL, *DV)
    made = {}
    for how in ("single", "off"):
        output = tmp_path / f"{how}.mkv"
        assert enhancer.video(clip, output, PLAIN.with_changes({"deinterlace": how})).frames == 25
        made[how] = np.abs(np.diff(frames(output, 768, 576)[10, 1, 200:300], axis=0)).max()
    assert made["single"] < 0.2 < made["off"]


@pytest.mark.parametrize("name, values", [
    ("same.mkv", {}), ("double.mkv", {"multiplier": 2}),
    ("sixty.mp4", {"fps": 59.94, "codec": "h264", "encoder": "cpu"}),
])  # fmt: skip
def test_sound_stays_in_sync(enhancer, clip, tmp_path, name, values):
    output = tmp_path / name
    settings = PLAIN.with_changes(values)
    result = enhancer.video(clip, output, settings)
    flash, beep = flash_and_beep(output, 192, 128)
    assert abs(flash - 1) < 0.021 and abs(beep - 1) < 0.03
    assert result.frames == {"same.mkv": 50, "double.mkv": 100, "sixty.mp4": 120}[name]


def test_sound_with_an_offset_and_a_cut_out_part(enhancer, clip, tmp_path):
    late, output, part = tmp_path / "late.mkv", tmp_path / "out.mkv", tmp_path / "part.mkv"
    ffmpeg("-i", clip, "-itsoffset", "0.5", "-i", clip, "-map", "0:v", "-map", "1:a", "-c", "copy", late)
    enhancer.video(late, output, PLAIN)
    flash, beep = flash_and_beep(output, 192, 128)
    assert abs(beep - flash - 0.5) < 0.03
    enhancer.video(clip, part, PLAIN, start=0.6, length=0.8)
    flash, beep = flash_and_beep(part, 192, 128)
    assert abs(beep - flash) < 0.05 and abs(flash - 0.4) < 0.05
    assert abs(float(probe(part)["format"]["duration"]) - 0.8) < 0.1


def test_hdr_becomes_sdr(enhancer, tmp_path):
    source, output = tmp_path / "hdr.mkv", tmp_path / "sdr.mkv"
    ffmpeg("-f", "lavfi", "-i", "gradients=s=192x128:r=10:d=0.5:c0=black:c1=white:x0=0:y0=0:x1=191:y1=0"
           ":speed=0.00001",
           "-vf", "format=yuv420p10le", "-c:v", "libx265", "-x265-params",
           "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:max-cll=1000,400", source)  # fmt: skip
    result = enhancer.video(source, output, PLAIN)
    stream = probe(output)["streams"][0]
    assert stream["color_transfer"] == "bt709" and any("HDR" in w for w in result.warnings)
    picture = frames(output, 192, 128)
    assert np.isfinite(picture).all() and picture.max() > 0.7 and picture.min() < 0.1


def test_cancel_and_errors_leave_nothing_behind(enhancer, clip, tmp_path):
    output = tmp_path / "out" / "x.mkv"

    def cancel(done, _total, _unit):
        if done == 5:
            enhancer.cancel.set()

    try:
        with pytest.raises(Cancelled):
            enhancer.video(clip, output, PLAIN, cancel)
    finally:
        enhancer.cancel.clear()
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"nonsense" * 100)
    for source, target, message in ((broken, output, "Cannot read"), (tmp_path / "none.mp4", output, "does not exist"),
                                    (clip, clip, "overwrite"), (clip, tmp_path / "x.avi", "Cannot write")):  # fmt: skip
        with pytest.raises(EnhancerError, match=message):
            enhancer.video(source, target, PLAIN)
    assert list(output.parent.iterdir()) == []
    assert threading.active_count() < 10


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".webp", ".avif", ".tif", ".bmp"])
def test_image_formats(picture, tmp_path, suffix):
    path = tmp_path / f"x{suffix}"
    save_image(picture, None, {}, path, 95)
    assert psnr(load_image(path)[0], picture) > 30


def test_image_keeps_transparency_and_rotation(enhancer, tmp_path):
    source = tmp_path / "in.png"
    pixels = np.zeros((40, 64, 4), np.uint8)
    pixels[..., 0], pixels[:, 32:, 3] = 200, 255
    exif = Image.Exif()
    exif[0x0112] = 6  # turned by 90 degrees
    Image.fromarray(pixels).save(source, exif=exif)
    output = default_output(source, Settings())
    result = enhancer.image(source, output, Settings(model="general", scale=2))
    with Image.open(output) as image:
        assert result.size == image.size == (80, 128) and image.mode == "RGBA"
        assert image.getexif().get(0x0112, 1) == 1
        alpha = np.asarray(image.getchannel("A"))
    assert alpha[:50].max() == 0 and alpha[80:].min() == 255
    assert default_output(source, Settings()).name == "in_enhanced_2.png"


def test_neural_rendering_in_a_clip(enhancer, dll, clip, tmp_path):
    output = tmp_path / "out.mkv"
    result = enhancer.video(clip, output, PLAIN.with_changes({"neural": 1.0}), length=0.2)
    assert result.frames == 5 and psnr(frames(output, 192, 128)[0], frames(clip, 192, 128)[0]) < 45


def test_every_encoder_on_offer_works(enhancer, clip, tmp_path):
    for codec in ("hevc", "av1", "h264"):
        output = tmp_path / f"{codec}.mp4"
        result = enhancer.video(clip, output, Settings(model="none", scale=1, codec=codec), length=0.4)
        assert probe(output)["streams"][0]["codec_name"] == codec
        assert psnr(frames(output, 192, 128)[0], frames(clip, 192, 128)[0]) > 30, result.encoder
