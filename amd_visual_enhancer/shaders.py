"""Writes the finishing look as one GPU shader file for libplacebo (mpv user-shader format)."""

from __future__ import annotations

from .settings import Settings

_LUMA = "vec3(0.2126, 0.7152, 0.0722)"

# Two blur passes at a quarter of the size: the "surroundings" that clarity compares each pixel with.
_BLUR = """
//!HOOK MAIN
//!BIND HOOKED
//!SAVE AVE_BLURX
//!WIDTH HOOKED.w 4 /
//!HEIGHT HOOKED.h 4 /
//!COMPONENTS 1
//!DESC enhancer: local average (horizontal)
vec4 hook() {
    float sum = 0.0, total = 0.0;
    float spread = 0.02 * HOOKED_size.y / HOOKED_size.x;
    for (int i = -12; i <= 12; i++) {
        float x = float(i) / 12.0, w = exp(-3.0 * x * x);
        sum += w * dot(HOOKED_tex(HOOKED_pos + vec2(x * spread, 0.0)).rgb, {luma});
        total += w;
    }
    return vec4(sum / total, 0.0, 0.0, 1.0);
}

//!HOOK MAIN
//!BIND HOOKED
//!BIND AVE_BLURX
//!SAVE AVE_BLUR
//!WIDTH HOOKED.w 4 /
//!HEIGHT HOOKED.h 4 /
//!COMPONENTS 1
//!DESC enhancer: local average (vertical)
vec4 hook() {
    float sum = 0.0, total = 0.0;
    for (int i = -12; i <= 12; i++) {
        float y = float(i) / 12.0, w = exp(-3.0 * y * y);
        sum += w * AVE_BLURX_tex(AVE_BLURX_pos + vec2(0.0, y * 0.02)).r;
        total += w;
    }
    return vec4(sum / total, 0.0, 0.0, 1.0);
}
"""

_TONE = """
//!HOOK MAIN
//!BIND HOOKED
{bind}//!DESC enhancer: tone and colour
vec4 hook() {
    vec4 color = HOOKED_tex(HOOKED_pos);
    vec3 c = clamp(color.rgb, 0.0, 1.0);
    float y = dot(c, {luma});
    float target = y;
{clarity}
    // contrast: S-curve around middle grey that keeps black and white in place
    float curved = target * target * (3.0 - 2.0 * target);
    target = mix(target, curved, {contrast:.4f});
    // scale all channels together so that hue does not change
    c *= (target + 1e-4) / (y + 1e-4);
    // vibrance: mostly moves colours that are still dull
    float high = max(c.r, max(c.g, c.b)), low = min(c.r, min(c.g, c.b));
    float saturation = (high - low) / max(high, 1e-4);
    c = mix(vec3(dot(c, {luma})), c, 1.0 + {vibrance:.4f} * (1.0 - saturation));
    c *= vec3(1.0 + {warmth:.4f}, 1.0, 1.0 - {warmth:.4f});
    return vec4(clamp(c, 0.0, 1.0), color.a);
}
"""

# The large differences of hard edges are left alone, which is what prevents halos.
_CLARITY = """    float detail = y - AVE_BLUR_tex(AVE_BLUR_pos).r;
    float midtones = 4.0 * y * (1.0 - y);
    float edge = exp(-detail * detail / 0.045);
    target = clamp(y + {clarity:.4f} * detail * midtones * edge, 0.0, 1.0);
"""

# After AMD FidelityFX CAS (MIT, see THIRD-PARTY.md).
_CAS = """
//!HOOK MAIN
//!BIND HOOKED
//!DESC enhancer: contrast adaptive sharpening
vec4 hook() {
    vec4 color = HOOKED_tex(HOOKED_pos);
    vec3 e = color.rgb;
    vec3 a = HOOKED_texOff(vec2(-1, -1)).rgb, b = HOOKED_texOff(vec2(0, -1)).rgb, c = HOOKED_texOff(vec2(1, -1)).rgb;
    vec3 d = HOOKED_texOff(vec2(-1, 0)).rgb, f = HOOKED_texOff(vec2(1, 0)).rgb;
    vec3 g = HOOKED_texOff(vec2(-1, 1)).rgb, h = HOOKED_texOff(vec2(0, 1)).rgb, i = HOOKED_texOff(vec2(1, 1)).rgb;
    vec3 low = min(e, min(min(b, d), min(f, h)));
    vec3 high = max(e, max(max(b, d), max(f, h)));
    low += min(low, min(min(a, c), min(g, i)));
    high += max(high, max(max(a, c), max(g, i)));
    vec3 amount = sqrt(clamp(min(low, 2.0 - high) / max(high, 1e-4), 0.0, 1.0));
    vec3 w = -amount / mix(8.0, 5.0, {sharpen:.4f});
    vec3 sharp = ((b + d + f + h) * w + e) / (1.0 + 4.0 * w);
    return vec4(clamp(mix(e, sharp, min(1.0, 2.0 * {sharpen:.4f})), 0.0, 1.0), color.a);
}
"""

_GRAIN = """
//!HOOK MAIN
//!BIND HOOKED
//!DESC enhancer: film grain
float ave_hash(vec2 p, float seed) {
    vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973) + seed * 0.0719);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}
vec4 hook() {
    vec4 color = HOOKED_tex(HOOKED_pos);
    // grain size follows the picture height, so 1080p and 4K look alike
    float size = max(1.0, HOOKED_size.y / 1080.0);
    vec2 cell = floor(HOOKED_pos * HOOKED_size / size);
    float seed = float(frame % 1024);
    float noise = ave_hash(cell, seed) + ave_hash(cell + 71.0, seed + 17.0) - 1.0;
    float y = dot(color.rgb, {luma});
    float response = mix(0.35, 1.0, 4.0 * y * (1.0 - y));
    return vec4(clamp(color.rgb + noise * response * {grain:.4f} * 0.12, 0.0, 1.0), color.a);
}
"""


def _fill(template: str, **values) -> str:
    """str.format without having to double every GLSL brace."""
    for name, value in {"luma": _LUMA, **values}.items():
        template = template.replace("{" + name + "}", str(value))
        template = template.replace("{" + name + ":.4f}", f"{value:.4f}" if isinstance(value, float) else str(value))
    return template


def build(settings: Settings) -> str:
    """The shader text; empty when every look control is neutral."""
    parts = []
    if settings.clarity:
        parts.append(_fill(_BLUR))
    if settings.clarity or settings.contrast or settings.vibrance or settings.warmth:
        parts.append(_fill(
            _TONE,
            bind="//!BIND AVE_BLUR\n" if settings.clarity else "",
            clarity=_fill(_CLARITY, clarity=settings.clarity) if settings.clarity else "",
            contrast=settings.contrast,
            vibrance=settings.vibrance,
            warmth=0.1 * settings.warmth,
        ))  # fmt: skip
    if settings.sharpen:
        parts.append(_fill(_CAS, sharpen=settings.sharpen))
    if settings.grain:
        parts.append(_fill(_GRAIN, grain=settings.grain))
    return "\n".join(parts).lstrip()
