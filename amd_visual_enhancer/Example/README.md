# Examples

The pictures `original1.jpg` to `original3.jpg` are renders of a 3D character: the first is an 832x1080 part of a larger
preview, the others are 1920x1080. The full-size results are in `results/`; the comparisons below are made from them.

Run the commands in this folder. The DLSS 5 ones need `nvngx_dlssnr.dll`, see the [main README](../../README.md).

## DLSS 5 neural rendering, same size

![Face, original and with DLSS 5 in style 0 and 2](compare-dlss5.jpg)

Skin gets pores and more natural highlights. Style 2 is darker and has more contrast than style 0.

```sh
ave enhance original1.jpg -o results/1-dlss5.jpg -p dlss5-only
ave enhance original1.jpg -o results/1-dlss5-style2.jpg -p dlss5-only --neural-style 2
```

## Upscaling to 4K with DLSS 5

![Face, plain resize and dlss5 preset](compare-upscale-dlss5.jpg)

The blocks and blur of the JPEG file are gone, and the eyes and the outline of the face are sharper.

```sh
ave enhance original2.jpg -o results/2-dlss5-4k.jpg -p dlss5 --target 2160p
```

## Upscaling to 4K without the DLL

![Shoes, original, detail preset and dlss5 preset](compare-upscale-open.jpg)

The `detail` preset uses only the open Real-ESRGAN model and sharpening. `dlss5` is softer here.

```sh
ave enhance original3.jpg -o results/3-detail-4k.jpg -p detail --target 2160p
ave enhance original3.jpg -o results/3-dlss5-4k.jpg -p dlss5 --target 2160p
```

## Looks

![Close-up, original, cinematic and neural-look](compare-looks.jpg)

`cinematic` adds contrast, muted colours and film grain. `neural-look` is a stronger look that does not need the DLL.

```sh
ave enhance original1.jpg -o results/1-cinematic.jpg -p cinematic --scale 1
ave enhance original1.jpg -o results/1-neural-look.jpg -p neural-look --scale 1
```

## 8 mm film recorded from a projection screen

[![Original and result side by side](film-before-after.jpg)](film-before-after.mp4)

Click the picture for the video (10 seconds, no sound). Left is the recording: interlaced, pulsing light, uneven motion.
Right is the `cine-film` preset with smooth motion.

```sh
ave enhance film.mp4 -p cine-film --target 1080p --fps 50
```

## Picture credit

3D model copyright khaloui via RenderHub: [Female Korean](https://www.renderhub.com/khaloui/free-realistic-female-korean-naked), under the Extended Use License of the
[RenderHub 3D Content Licensing Agreement](https://www.renderhub.com/info/3d-content-licensing).

The pictures of the 3D character and everything made from them on this page fall under that agreement, not under the
license of this project's code. If you want to use the model yourself, get it from RenderHub.

The 8 mm film is a private family recording, shown here with permission. It is not covered by the license of this
project's code either; please do not reuse it.
