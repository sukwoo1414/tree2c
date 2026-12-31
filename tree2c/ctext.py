"""C text: type names, numeric literals, array declarations."""
import math

import numpy as np

from . import ir as I

C_TYPE = {"f32": "float", "f64": "double"}
SIZE = {"f32": 4, "f64": 8}
UINT_SIZE = {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4}
FMAX = {t: float(np.finfo(T).max) for t, T in I.DT.items()}
WIDTH = 100                                           # target line length of generated C (C99 guarantees logical lines of 4095 characters)


def lit(v, t):
    """v as a C literal of type t ("f32"/"f64"): shortest decimal form that round-trips exactly in that type (f suffix for f32)."""
    v = float(v)
    if math.isinf(v):
        return "INFINITY" if v > 0 else "(-INFINITY)"
    s = str(np.float32(v)) if t == "f32" else repr(v)
    s = s if any(c in s for c in ".e") else s + ".0"
    return s + "f" if t == "f32" else s


def f64(v):
    """v as a C double literal."""
    return lit(v, "f64")


def uint(nmax):
    """Smallest unsigned C integer type holding 0..nmax."""
    return "uint8_t" if nmax <= 0xFF else "uint16_t" if nmax <= 0xFFFF else "uint32_t"


def wrap(items, indent="  "):
    """Joins initializer pieces (C expressions without commas) with commas into lines of about WIDTH characters (comma after each piece)."""
    lines, cur = [], ""
    for s in items:
        if cur and len(indent) + len(cur) + len(s) + 1 > WIDTH:
            lines.append(indent + cur)
            cur = ""
        cur += s + ","
    return lines + ([indent + cur] if cur else [])


def array(ty, name, vals):
    """Lines of a static const array declaration (one line if short)."""
    head = "static const %s %s[%d] = {" % (ty, name, len(vals))
    one = head + ",".join(vals) + "};"
    return [one] if len(one) <= WIDTH else [head] + wrap(vals) + ["};"]


def braced(groups):
    """[[a, b], [c]] -> pieces ["{{a", "b}", "{c}}"] (joined with commas: {{a,b},{c}}; for splitting a struct initializer with wrap)."""
    out = []
    for g in groups:
        g = list(g)
        g[0] = "{" + g[0]                             # one element: g[0] and g[-1] are the same item
        g[-1] += "}"
        out += g
    out[0] = "{" + out[0]
    out[-1] += "}"
    return out
