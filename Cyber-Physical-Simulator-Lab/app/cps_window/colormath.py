"""Color arithmetic for the appearance checks: contrast, simulated color vision, and perceived color difference.

Pure Python, no Qt, so the numbers can be checked anywhere.

- ``contrast(a, b)``: WCAG 2.x contrast ratio between two sRGB colors, (L_lighter + 0.05) / (L_darker + 0.05), from
  relative luminance of linearized sRGB. 21 for black on white.
- ``composite(fg, alpha, bg)``: what a translucent paint looks like over its background (straight alpha, sRGB values,
  which is how QPainter blends by default).
- ``simulate(color, kind)``: how a color appears with protanopia, deuteranopia or tritanopia, using the severity 1.0
  matrices of Machado, Oliveira and Fernandes (2009), applied to linear RGB and clipped to the display gamut.
- ``delta_e2000(a, b)``: CIEDE2000 difference between two sRGB colors (D65 white), after Sharma, Wu and Dalal (2005).

Colors are "#rrggbb" strings or (r, g, b) tuples of 0..255 integers.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple, Union

Color = Union[str, Tuple[int, int, int]]

MACHADO = {                                               # severity 1.0, linear RGB (Machado et al. 2009, Table 1)
    "protanopia": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
    "deuteranopia": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
    "tritanopia": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602), (0.004733, 0.691367, 0.303900)),
}
VISIONS = ("normal", "protanopia", "deuteranopia", "tritanopia")


def rgb(c: Color) -> Tuple[int, int, int]:
    if isinstance(c, str):
        s = c.lstrip("#")
        if len(s) != 6:
            raise ValueError(f"not a #rrggbb color: {c!r}")
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    r, g, b = c
    return int(r), int(g), int(b)


def hexcolor(c: Color) -> str:
    r, g, b = rgb(c)
    return f"#{r:02x}{g:02x}{b:02x}"


def _lin(v: float) -> float:                              # sRGB component 0..1 -> linear light
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _enc(v: float) -> float:                              # linear light -> sRGB component 0..1
    v = min(1.0, max(0.0, v))
    return 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def linear(c: Color) -> Tuple[float, float, float]:
    r, g, b = rgb(c)
    return _lin(r / 255), _lin(g / 255), _lin(b / 255)


def luminance(c: Color) -> float:
    r, g, b = linear(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: Color, b: Color) -> float:
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def composite(fg: Color, alpha: float, bg: Color) -> Tuple[int, int, int]:
    """Straight-alpha blend in sRGB, rounded like an 8-bit surface."""
    f, b = rgb(fg), rgb(bg)
    a = min(1.0, max(0.0, alpha))
    return tuple(int(round(a * f[i] + (1 - a) * b[i])) for i in range(3))   # type: ignore[return-value]


def simulate(c: Color, kind: str) -> Tuple[int, int, int]:
    if kind == "normal":
        return rgb(c)
    m = MACHADO[kind]
    v = linear(c)
    out = []
    for row in m:
        x = row[0] * v[0] + row[1] * v[1] + row[2] * v[2]
        out.append(int(round(_enc(x) * 255)))
    return tuple(out)                                     # type: ignore[return-value]


def lab(c: Color) -> Tuple[float, float, float]:
    """CIE L*a*b* (D65) of an sRGB color."""
    r, g, b = linear(c)
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    xn, yn, zn = 0.95047, 1.0, 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29

    fx, fy, fz = f(x / xn), f(y / yn), f(z / zn)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def delta_e2000_lab(lab1: Sequence[float], lab2: Sequence[float]) -> float:
    """CIEDE2000 with kL = kC = kH = 1 (Sharma, Wu and Dalal 2005)."""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cbar = (C1 + C2) / 2
    G = 0.5 * (1 - math.sqrt(Cbar ** 7 / (Cbar ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360 if C1p else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360 if C2p else 0.0
    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180:
        dhp = h2p - h1p
    elif h2p - h1p > 180:
        dhp = h2p - h1p - 360
    else:
        dhp = h2p - h1p + 360
    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2))
    Lbarp = (L1 + L2) / 2
    Cbarp = (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbarp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbarp = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        hbarp = (h1p + h2p + 360) / 2
    else:
        hbarp = (h1p + h2p - 360) / 2
    T = (1 - 0.17 * math.cos(math.radians(hbarp - 30)) + 0.24 * math.cos(math.radians(2 * hbarp))
         + 0.32 * math.cos(math.radians(3 * hbarp + 6)) - 0.20 * math.cos(math.radians(4 * hbarp - 63)))
    dtheta = 30 * math.exp(-(((hbarp - 275) / 25) ** 2))
    Rc = 2 * math.sqrt(Cbarp ** 7 / (Cbarp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbarp - 50) ** 2 / math.sqrt(20 + (Lbarp - 50) ** 2)
    Sc = 1 + 0.045 * Cbarp
    Sh = 1 + 0.015 * Cbarp * T
    Rt = -math.sin(math.radians(2 * dtheta)) * Rc
    return math.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def delta_e2000(a: Color, b: Color) -> float:
    return delta_e2000_lab(lab(a), lab(b))


def min_distance(colors: Sequence[Color], vision: str = "normal") -> Tuple[float, int, int]:
    """Smallest CIEDE2000 between any two of ``colors`` as seen with ``vision``: (distance, index i, index j)."""
    seen = [simulate(c, vision) for c in colors]
    best = (float("inf"), -1, -1)
    for i in range(len(seen)):
        for j in range(i + 1, len(seen)):
            d = delta_e2000(seen[i], seen[j])
            if d < best[0]:
                best = (d, i, j)
    return best


__all__ = ["MACHADO", "VISIONS", "rgb", "hexcolor", "linear", "luminance", "contrast", "composite", "simulate", "lab",
           "delta_e2000_lab", "delta_e2000", "min_distance"]
