# Third-party work

Apart from the example pictures, no third-party files are included.

## Code and data layouts used in this repository

**lmxxf/dlss5-on-amd-9070xt-porting** (MIT). `nr_weights.py`, `neural_render.py`, `shaders_nr.py` and
`tests/nr_reference.py` are new code, but the structure of the DLSS 5 neural rendering network, its arithmetic and the
packing of its weights come from this project's research.
<https://github.com/lmxxf/dlss5-on-amd-9070xt-porting>

**AMD FidelityFX Contrast Adaptive Sharpening** (MIT). The sharpening shader in `shaders.py` follows its algorithm.
Copyright (c) 2017-2019 Advanced Micro Devices, Inc. <https://github.com/GPUOpen-Effects/FidelityFX-CAS>

Both are under the MIT license:

> Copyright (c) 2026 Kien
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Example pictures

The pictures in `amd_visual_enhancer/Example/` show a 3D model copyright khaloui via RenderHub, used under the Extended
Use License of the [RenderHub 3D Content Licensing Agreement](https://www.renderhub.com/info/3d-content-licensing).
Source: <https://www.renderhub.com/khaloui/free-realistic-female-korean-naked>

## Downloaded on first use

- **Real-ESRGAN** models, BSD 3-Clause, Copyright (c) 2021 Xintao Wang. <https://github.com/xinntao/Real-ESRGAN>
- **RIFE 4.6** model, MIT, from <https://github.com/nihui/rife-ncnn-vulkan>, originally
  <https://github.com/hzwer/ECCV2022-RIFE>.

## Supplied by you

- **nvngx_dlssnr.dll** is proprietary NVIDIA software. This project does not contain, download or redistribute it or
  its weights.

## Looked at, no code used

- <https://github.com/Merserk/dlss5-visual-enhancer> (proprietary licence)
- <https://github.com/3zwr1/AMD-NR---OptiScaler>
- <https://github.com/guentra/DLSS-NR-on-AMD-Linux>

NVIDIA and DLSS are trademarks of NVIDIA Corporation; AMD and Radeon of Advanced Micro Devices, Inc. This project is
not affiliated with either.
