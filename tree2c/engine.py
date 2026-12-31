"""tree2c engine: IR (docs/IR.md) -> C header (C99 and C++). Implements the IR computation (docs/IR.md section 2) directly.

API (stateless, thread-safe, no allocation). T = input type of the functions (api_input, default dtype.input; float or double), A = accumulator type (dtype.acc):
  n_out == 1  :  A <name>_margin(const T *x)          otherwise:  void <name>_margin(const T *x, A *out)
  1 output    :  A <name>_predict(const T *x)         otherwise:  void <name>_predict(const T *x, A *out)
  void <name>_both(const T *x, A *margin, A *out)
margin is the value before mean and output transform (raw output of the original), bit-identical to ir.predict
(with a sub-model base, its libm link functions apply: docs/IR.md section 1).

Generated code and layouts (layouts.py): docs/DESIGN.md sections 2 and 3.
"""
import math
import re

import numpy as np

from . import ir as I
from . import layouts
from .ctext import C_TYPE, FMAX, array, f64, lit

FORMAT_VERSION = 2                                    # header format version (<NAME>_TREE2C_FORMAT)
LIBM_TRANSFORMS = {"sigmoid", "exp", "expm1", "softmax", "softplus", "isolation", "cum_softplus"}   # output transforms that call libm
# clang (not gcc) vectorizes unrolled code onto 32-bit ARM NEON, which flushes float subnormals: the header disables NEON there
ARM32_NEON = "#if defined(__clang__) && defined(__arm__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))"


# ------------------------------------------------------------------ boundaries
def boundary(op, t, ct):
    """Boundary b (value of type ct) that turns numeric node "left if x op t" into "left if x < b". x is a finite value of ct.
    b is kept >= -MAX, so missing handling (NaN -> -inf, sent left) stays correct."""
    T = I.DT[ct]
    t = float(t)
    with np.errstate(over="ignore"):
        b = T(t)
        if op == "<":                               # x < t <=> x < (smallest T >= t)
            if float(b) < t:
                b = np.nextafter(b, T(np.inf))
        else:                                       # x <= t <=> x < (next value after largest T <= t)
            if float(b) > t:
                b = np.nextafter(b, T(-np.inf))
            if not (np.isinf(b) and b > 0):
                b = np.nextafter(b, T(np.inf))
    return max(float(b), -FMAX[ct])


def inf_mode(op, nodes, ct):
    """How infinite inputs are sent the same way as in the original. op: test_op, nodes: (threshold t, boundary b) of numeric nodes.
    For +inf and -inf separately: "keep" (compare as is) or "clamp" (compare after mapping to +-MAX), whichever holds at every node (keep first).
    Neither holds only when thresholds hold both +-inf and a finite value of magnitude >= MAX on the same side: Unsupported."""
    big = FMAX[ct]
    res = []
    for x in (math.inf, -math.inf):
        for mode in ("keep", "clamp"):
            xv = x if mode == "keep" else math.copysign(big, x)
            if all((x < t if op == "<" else x <= t) == (not xv >= b) for t, b in nodes):
                res.append(mode)
                break
        else:
            raise I.Unsupported("thresholds hold both %s and a finite value of magnitude >= the largest %s" % (x, C_TYPE[ct]))
    return tuple(res)


# ------------------------------------------------------------------ C for one model (outer or sub-model)
class _Gen:
    """C for one IR model (outer model or sub-model): constant arrays and functions."""

    def __init__(self, m, fn, src_t, root, layout="auto", chains=8):
        """m: IR model, fn: function prefix (upper case: array prefix P), src_t: type of received values, root: outer model name (prefix of
        shared functions and macros)."""
        self.m, self.P, self.fn, self.src_t, self.root = m, fn.upper(), fn, src_t, root
        self.R = root.upper() + "_RESTRICT"
        self.RND = root.upper() + "_ROUNDED"                 # qualifier that rounds a product separately so it is not fused into an FMA (defined at the header top)
        self.in_t, self.acc_t = m["dtype"]["input"], m["dtype"]["acc"]   # in_t is also the comparison type (input after step 1)
        self.IN, self.A = C_TYPE[self.in_t], C_TYPE[self.acc_t]
        self.ns, self.ni, self.n, self.nt = len(m["slots"]), len(m["inputs"]), m["n_out"], len(m["trees"])   # slots, inputs, margins, trees
        self.nout = I.out_len(m)
        trees = m["trees"]
        cats = [x for t in trees for x in t["test"] if isinstance(x, list)]
        self.has_cat = bool(cats)
        self.has_lin = any("lin" in t for t in trees)
        self.has_sca = any("out" in t for t in trees)
        self.has_vec = any("out" not in t for t in trees)
        self.inf = inf_mode(m["test_op"], {(x, self.bound(x)) for t in trees for x in t["test"] if not isinstance(x, list)}, self.in_t)
        self.G = max(1, min(int(chains), self.nt))
        self.es = m.get("early_stop")                   # if present, all trees have scalar leaves (docs/IR.md section 6.6)
        self.one = self.n == 1 and not self.has_vec     # 1 output, scalar leaves: accumulator in scalar variable s (stays in a register)
        self.need_out = self.has_sca and not self.one   # output index array OUT for scalar leaves (unused with 1 output and scalar leaves: added to s)
        # whether a libm call follows margin (output transform; for a sub-model, the outer link). If so, margin passes through volatile (acc_func step 6)
        self.libm_after = (m.get("transform") or {}).get("name") in LIBM_TRANSFORMS
        self.layout = layouts.choose(self, layout)
        self.sub = None
        if isinstance(m["base"], dict):
            self.sub = _Gen(m["base"]["model"], fn + "_b", self.in_t, root, "auto", chains)
            self.sub.libm_after |= m["base"]["link"] != "identity"

    def bound(self, x):
        """Boundary of threshold x."""
        return boundary(self.m["test_op"], x, self.in_t)

    def arr(self, ty, nm, vals, f=str):
        """Lines of constant array <P>_<nm> (one element 0 if empty)."""
        return array(ty, "%s_%s" % (self.P, nm), [f(v) for v in vals] or ["0"])

    def arrays(self):
        """Constant arrays of this model (list of C lines): encode lists, weighted_median weights, then the arrays of the layout."""
        enc = [v for e in self.m.get("encode", ()) for v in e["values"]]
        ev = self.arr("double", "EV", enc, f64) if enc and (self.nt or self.sub) else []   # encode lists concatenated (only when the input is read)
        tr = self.m.get("transform") or {}
        wm = self.arr("double", "WM", tr["w"], f64) if tr.get("name") == "weighted_median" else []
        if not self.nt:                             # no trees: no tree arrays
            return ev + wm
        return ev + wm + self.layout.row_arrays() + self.layout.arrays()

    # -- functions
    def stop_check(self, tx):
        """Early stopping check after adding tree tx (C expression): list of C lines, empty without early stopping. With early stopping all trees
        have scalar leaves, so n_out 1 uses s."""
        if not self.es:
            return []
        cond = "2.0 * fabs((double)s) > %s" % f64(self.es["gap"]) if self.one else "%s_stop(acc)" % self.fn
        return ["if ((%s + 1) %% %d == 0 && %s) goto done;" % (tx, self.es["period"] * self.n, cond)]

    def funcs(self):
        """Functions of this model (list of C lines): functions of the layout, early stopping, accumulation, output."""
        return self.layout.funcs() + self.stop_func() + self.acc_func() + self.post_func()

    def stop_func(self):
        """Early stopping condition (n_out > 1): difference of the top two acc values > gap."""
        if not self.es or self.one or not self.nt:
            return []
        return ["static inline int %s_stop(const %s *acc) {   /* top two values, picked in libstdc++ std::partial_sort order */" % (self.fn, self.A),
                "  double h0 = (double)acc[0], h1 = (double)acc[1];",
                "  if (!(h1 > h0)) { h0 = h1; h1 = (double)acc[0]; }",
                "  for (int q = 2; q < %d; q++) { const double v = (double)acc[q]; if (v > h0) { if (h1 > v) h0 = v; else { h0 = h1; h1 = v; } } }" % self.n,
                "  return h1 - h0 > %s;" % f64(self.es["gap"]),
                "}"]

    def acc_func(self):
        """<fn>_acc: steps 1-6 -> margin."""
        m, IN, A, n = self.m, self.IN, self.A, self.n
        o = ["static inline void %s_acc(const %s *%s x, %s *%s margin) {" % (self.fn, C_TYPE[self.src_t], self.R, A, self.R)]
        # 1. input (not read with no trees and no sub-model: avoids unused variable warnings)
        if not self.nt and not self.sub:
            o.append("  (void)x;")
        elif self.src_t == self.in_t and "zero_band" not in m and "encode" not in m:
            o.append("  const %s *xs = x;" % IN)
        else:
            z = m.get("zero_band")
            o += ["  %s xs[%d];" % (IN, max(self.ni, 1)),
                  "  for (int i = 0; i < %d; i++) {" % self.ni,
                  "    %s v = (%s)x[i];" % (IN, IN)]
            if z is not None:
                o.append("    if (fabs((double)v) <= %s) v = 0;" % f64(z))
            o += ["    xs[i] = v;", "  }"]
            off = 0
            for e in m.get("encode", ()):              # category value -> position in the list (code). Codes are integers: zero_band affects them only when >= 1
                i, k = e["in"], len(e["values"])
                o.append("  xs[%d] = (%s)%s_code((double)x[%d], %s_EV + %d, %d);   /* category value -> code */"
                         % (i, IN, self.root, i, self.P, off, k))
                if z is not None and z >= 1:
                    o.append("  if (fabs((double)xs[%d]) <= %s) xs[%d] = 0;" % (i, f64(z), i))
                off += k
        # 2. slots (only with trees)
        if self.nt:
            o += self.layout.read()
        # 5. accumulator start: base. Sub-model values pass through <ROOT>_ROUNDED (volatile on targets with FMA), so products of the
        #    inlined sub-model (signed_square etc.) are not fused with the outer addition (-ffp-contract=fast fuses across statements and functions)
        o.append("  %s acc[%d];" % (A, n))
        if self.sub:
            sub = self.sub
            o += ["  {",
                  "    %s pm[%d], po[%d];" % (sub.A, sub.n, sub.nout),
                  "    %s_acc(xs, pm);" % sub.fn,
                  "    %s_post(pm, po);" % sub.fn,
                  "    double pd[%d], bd[%d];" % (sub.nout, n),
                  "    for (int k = 0; k < %d; k++) pd[k] = (double)po[k];" % sub.nout,
                  "    %s_link_%s(pd, %d, bd);" % (self.root, _link_key(m["base"]), sub.nout),
                  "    for (int k = 0; k < %d; k++) { %s %s c = (%s)bd[k]; acc[k] = c; }   /* no FMA across the boundary */"
                  % (n, self.RND, A, A),
                  "  }"]
        else:
            o += ["  acc[%d] = %s;" % (k, lit(v, self.acc_t)) for k, v in enumerate(m["base"])]
        # 3-5. trees
        o += self.trees()
        # 6. margin. Passed through volatile when a libm call follows: with small trees margin takes few values, so the compiler may split
        #    paths and evaluate the libm call per value at compile time (correctly rounded), which can differ in ulps from run-time libm.
        if self.libm_after:
            return o + ["  for (int q = 0; q < %d; q++) { volatile %s c = acc[q]; margin[q] = c; }   /* libm calls stay at run time */"
                        % (n, A), "}"]
        return o + ["  for (int q = 0; q < %d; q++) margin[q] = acc[q];" % n, "}"]

    def post_func(self):
        """<fn>_post: steps 7-8 (modifies acc)."""
        m, A = self.m, self.A
        o = ["static inline void %s_post(%s *%s acc, %s *%s out) {" % (self.fn, A, self.R, A, self.R)]
        if m["reduce"] == "mean":
            cnt = [I.n_trees(m, k) for k in range(self.n)]
            o += ["  acc[%d] = acc[%d] / %s;" % (k, k, lit(c, self.acc_t)) for k, c in enumerate(cnt)]
        return o + ["  " + s for s in self.transform()] + ["}"]

    def trees(self):
        """Steps 3-5: trees in blocks of G (G independent chains per block), summed in tree order."""
        if not self.nt:
            return []
        G, nfull = self.G, self.nt // self.G
        o = ["  %s s = acc[0];" % self.A] if self.one else []
        if nfull:
            o.append("  for (int t = 0; t < %d; t += %d) {" % (nfull * G, G))
            o += ["    " + s for s in self.layout.block(G, "t")]
            o.append("  }")
        if self.nt > nfull * G:
            o += ["  {"] + ["    " + s for s in self.layout.block(self.nt - nfull * G, str(nfull * G))] + ["  }"]
        if self.es:
            o.append("done:;")
        if self.one:
            o.append("  acc[0] = s;")
        return o

    def add_scalar(self, tx, v):
        """Adds value v (C expression) of tree tx to s or to the output of the tree."""
        o = "s" if self.one else "acc[%s_OUT[%s]]" % (self.P, tx)
        return "%s = %s + %s;" % (o, o, v)

    def transform(self):
        """C statements of the output transform (acc -> out)."""
        m, A, n = self.m, self.A, self.n
        f = "f" if self.acc_t == "f32" else ""
        tr = m.get("transform")
        L = lambda v: lit(v, self.acc_t)
        if tr is None:
            return ["for (int q = 0; q < %d; q++) out[q] = acc[q];" % n]
        nm = tr["name"]
        if nm == "sigmoid":
            o = ["for (int q = 0; q < %d; q++) {" % n,
                 "  %s z = %s * acc[q];" % (A, L(-tr["a"]))]
            if "cap" in tr:
                o.append("  if (%s < z) z = %s;" % (L(tr["cap"]), L(tr["cap"])))
            return o + ["  out[q] = (%s)1 / ((%s)1 + exp%s(z));" % (A, A, f), "}"]
        if nm == "exp":
            return ["for (int q = 0; q < %d; q++) out[q] = exp%s(acc[q]);" % (n, f)]
        if nm == "expm1":
            return ["for (int q = 0; q < %d; q++) out[q] = expm1%s(acc[q]);" % (n, f)]
        if nm == "softmax":
            o = ["for (int q = 0; q < %d; q++) acc[q] = acc[q] / %s;" % (n, L(d)) for d in tr.get("div", ())]   # divide first, in order
            o += ["%s mx = acc[0];" % A,
                 "for (int q = 1; q < %d; q++) if (acc[q] > mx) mx = acc[q];" % n]
            if tr.get("sum") == "pairwise":            # numpy pairwise sum order (docs/IR.md section 3.5)
                o += ["double e[%d];" % n,
                      "for (int q = 0; q < %d; q++) { out[q] = exp%s(acc[q] - mx); e[q] = (double)out[q]; }" % (n, f),
                      "const %s sa = (%s)%s_pairwise(e, %d);" % (A, A, self.root, n)]
            else:
                o += ["double s = 0.0;",
                      "for (int q = 0; q < %d; q++) { out[q] = exp%s(acc[q] - mx); s += (double)out[q]; }" % (n, f),
                      "const %s sa = (%s)s;" % (A, A)]
            return o + ["for (int q = 0; q < %d; q++) out[q] = out[q] / sa;" % n]
        if nm == "argmax":
            return ["int best = 0;",
                    "for (int q = 1; q < %d; q++) if (acc[q] > acc[best]) best = q;" % n,
                    "out[0] = (%s)best;" % A]
        if nm == "weighted_median":                    # value where weights summed in value order (NaN last, ties by index) reach half
            P = self.P
            lt = lambda a, b: "(%s < %s || (%s != %s && %s == %s))" % (a, b, b, b, a, a)   # a before b: a < b, or only b is NaN
            return ["/* weighted median: sort (value, weight) by value (stable: ties keep tree order; a NaN goes after any number),",
                    "   then the first value whose running weight sum reaches half the total */",
                    "%s va[%d], vb[%d];" % (A, n, n),
                    "double wa[%d], wb[%d];" % (n, n),
                    "for (int lo = 0; lo < %d; lo += 16) {   /* stable insertion sort in runs of 16 */" % n,
                    "  const int hi = lo + 16 < %d ? lo + 16 : %d;" % (n, n),
                    "  for (int q = lo; q < hi; q++) {",
                    "    const %s a = acc[q];" % A,
                    "    int j = q;",
                    "    for (; j > lo && %s; j--) { va[j] = va[j - 1]; wa[j] = wa[j - 1]; }" % lt("a", "va[j - 1]"),
                    "    va[j] = a;",
                    "    wa[j] = %s_WM[q];" % P,
                    "  }",
                    "}",
                    "%s *sv = va, *dv = vb;" % A,
                    "double *sw = wa, *dw = wb;",
                    "for (int w = 16; w < %d; w *= 2) {   /* stable merge of runs, buffers alternate */" % n,
                    "  for (int lo = 0; lo < %d; lo += 2 * w) {" % n,
                    "    const int mid = lo + w < %d ? lo + w : %d, hi = lo + 2 * w < %d ? lo + 2 * w : %d;" % (n, n, n, n),
                    "    int i = lo, j = mid, k = lo;",
                    "    while (i < mid && j < hi) {",
                    "      if %s { dv[k] = sv[j]; dw[k++] = sw[j++]; }" % lt("sv[j]", "sv[i]"),
                    "      else { dv[k] = sv[i]; dw[k++] = sw[i++]; }",
                    "    }",
                    "    for (; i < mid; i++, k++) { dv[k] = sv[i]; dw[k] = sw[i]; }",
                    "    for (; j < hi; j++, k++) { dv[k] = sv[j]; dw[k] = sw[j]; }",
                    "  }",
                    "  %s *pv = sv; sv = dv; dv = pv;" % A,
                    "  double *pw = sw; sw = dw; dw = pw;",
                    "}",
                    "double tot = 0.0;",
                    "for (int q = 0; q < %d; q++) tot += sw[q];" % n,
                    "const double half = 0.5 * tot;",
                    "double c = 0.0;",
                    "int r = 0;",
                    "for (; r < %d; r++) { c += sw[r]; if (c >= half) break; }   /* first cumulative weight >= half */" % (n - 1),
                    "out[0] = sv[r];"]
        if nm == "step":
            return ["for (int q = 0; q < %d; q++) out[q] = acc[q] > 0 ? (%s)1 : (%s)0;" % (n, A, A)]
        if nm == "signed_square":
            return ["for (int q = 0; q < %d; q++) { const %s v = acc[q]; out[q] = (%s)((v > 0) - (v < 0)) * v * v; }" % (n, A, A)]
        if nm == "softplus":
            return ["for (int q = 0; q < %d; q++) out[q] = log1p%s(exp%s(acc[q]));" % (n, f, f)]
        if nm == "sort":
            return ["for (int q = 0; q < %d; q++) out[q] = acc[q];" % n,
                    "for (int q = 1; q < %d; q++) {   /* insertion sort, as libstdc++ std::sort does for 16 or fewer */" % n,
                    "  const %s v = out[q];" % A,
                    "  int j = q;",
                    "  if (v < out[0]) { for (; j > 0; j--) out[j] = out[j - 1]; }",
                    "  else { for (; v < out[j - 1]; j--) out[j] = out[j - 1]; }",
                    "  out[j] = v;",
                    "}"]
        if nm == "isolation":                         # with a constant base 2, clang turns pow(2, x) into exp2(x) (different values)
            q = "acc[q] / %s" % L(tr["d"]) if tr["d"] != 0 else "(%s)1" % A
            return (["(void)acc;"] if tr["d"] == 0 else []) + ["volatile %s two = 2;" % A,
                    "for (int q = 0; q < %d; q++) out[q] = -pow%s(two, -(%s)) - (%s);" % (n, f, q, L(tr["offset"]))]
        if nm == "cum_softplus":
            return ["out[0] = acc[0];",
                    "for (int q = 1; q < %d; q++) {" % n,
                    "  const %s v = acc[q];" % A,
                    "  const %s sp = v > 0 ? v + log1p%s(exp%s(-v)) : log1p%s(exp%s(v));" % (A, f, f, f, f),
                    "  out[q] = out[q - 1] + (%s + sp);" % L(tr["eps"]),
                    "}"]
        raise ValueError(nm)

    def code(self):
        """C lines from the sub-models up to this model."""
        return (self.sub.code() if self.sub else []) + self.arrays() + self.funcs()

    def models(self):
        """This model and its sub-models (outer -> inner)."""
        g = self
        while g:
            yield g
            g = g.sub


# shared C helpers: sub-model link functions (<p>_link_<name>), clip, logit, pairwise sum (links and softmax), encode lookup (code)
HELPERS_C = {
    "clip": ["static inline double %%(p)s_clip(double v) { if (v < %r) v = %r; if (v > 1.0 - %r) v = 1.0 - %r; return v; }" % ((I.EPS,) * 4)],
    "logit_f": ["static inline double %(p)s_logit(double q) {",
                "  if (q < 0.3 || q > 0.65) return log(q / (1.0 - q));",
                "  const double s = 2.0 * (q - 0.5);",
                "  return log1p(s) - log1p(-s);",
                "}"],
    "identity": ["static inline void %(p)s_link_identity(const double *p, int n, double *b) { for (int k = 0; k < n; k++) b[k] = p[k]; }"],
    "logit": ["static inline void %(p)s_link_logit(const double *p, int n, double *b) { b[0] = %(p)s_logit(%(p)s_clip(p[n - 1])); }"],
    "half_logit": ["static inline void %(p)s_link_half_logit(const double *p, int n, double *b) { b[0] = %(p)s_logit(%(p)s_clip(p[n - 1])) * 0.5; }"],
    "pairwise": [
        "static inline double %(p)s_pairwise(const double *a, int n) {   /* numpy pairwise summation order */",
        "  if (n < 8) { double r = 0.0; for (int i = 0; i < n; i++) r += a[i]; return r; }",
        "  if (n <= 128) {",
        "    double r[8]; int i;",
        "    for (int j = 0; j < 8; j++) r[j] = a[j];",
        "    for (i = 8; i + 8 <= n; i += 8) for (int j = 0; j < 8; j++) r[j] += a[i + j];",
        "    double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));",
        "    for (; i < n; i++) s += a[i];",
        "    return s;",
        "  }",
        "  int h = n / 2; h -= h %% 8;",
        "  return %(p)s_pairwise(a, h) + %(p)s_pairwise(a + h, n - h);",
        "}"],
    "multi_logit": [
        "static inline void %(p)s_link_multi_logit(const double *p, int n, double *b) {",
        "  double q[%(nmax)d], L[%(nmax)d];",
        "  for (int k = 0; k < n; k++) { q[k] = %(p)s_clip(p[k]); L[k] = log(q[k]); }",
        "  const double g = exp(%(p)s_pairwise(L, n) / (double)n);",
        "  for (int k = 0; k < n; k++) b[k] = log(q[k] / g);",
        "}"],
    "multi_logit_seq": [
        "static inline void %(p)s_link_multi_logit_seq(const double *p, int n, double *b) {   /* log sum in order */",
        "  double q[%(nmax)d], s = 0.0;",
        "  for (int k = 0; k < n; k++) { q[k] = %(p)s_clip(p[k]); s += log(q[k]); }",
        "  const double g = exp(s / (double)n);",
        "  for (int k = 0; k < n; k++) b[k] = log(q[k] / g);",
        "}"],
    "code": [
        "static inline double %(p)s_code(double v, const double *s, int32_t n) {   /* position of v in sorted s, NaN if absent */",
        "  int32_t lo = 0, hi = n;",
        "  while (lo < hi) { const int32_t mid = lo + (hi - lo) / 2; if (s[mid] < v) lo = mid + 1; else hi = mid; }",
        "  return lo < n && s[lo] == v ? (double)lo : (double)NAN;",
        "}"],
}


def _link_key(base):
    """Name suffix of the C link function for sub-model base (HELPERS_C key): two for multi_logit, by log sum order."""
    return base["link"] + ("_seq" if base.get("sum") == "sequential" else "")


def pick_layout(m, layout="auto"):
    """Layout gen_header uses for outer model m (one of LAYOUTS). Unusable layout: ValueError."""
    I.verify(m)
    return _Gen(m, "x", m["dtype"]["input"], "x", layout).layout.name


def _cmt(s):
    """Text for a C comment: control characters -> space, non-ASCII -> \\uXXXX (header is ASCII only: C99 basic source character set),
    comment markers (*/, /*) and trigraphs (??x, replaced in C99) split, trailing spaces stripped (avoids backslash-space-newline warnings)."""
    s = "".join(" " if ord(c) < 32 else c if ord(c) < 128 else "\\u%04x" % ord(c) if ord(c) < 0x10000 else "\\U%08x" % ord(c)
                for c in str(s)).replace("*/", "* /").replace("/*", "/ *")
    return re.sub(r"\?(?=\?)", "? ", s).rstrip()


def gen_header(m, name, api_input=None, layout="auto", chains=8, model_id=None, about=()):
    """IR m -> C header string. name: C identifier (function prefix).
    api_input: input type of the functions ("f32"/"f64", default = dtype.input).
    layout: "auto" (rule: docs/DESIGN.md section 3) or one of LAYOUTS (ValueError where unusable); sub-models use auto.
    chains: chain count G (trees descending together).
    model_id: if given, emitted as string macro <NAME>_MODEL_ID (alphanumerics and . _ : + - only; otherwise ValueError).
    about: lines placed first in the top comment (original, version etc.)."""
    I.verify(m)
    if model_id is not None and not re.fullmatch(r"[0-9A-Za-z._:+-]*", str(model_id)):
        raise ValueError("model_id may contain only alphanumerics and . _ : + -: %r" % (model_id,))
    api_t = api_input or m["dtype"]["input"]
    P = name.upper()
    g = _Gen(m, name, api_t, name, layout, chains)
    API, A = C_TYPE[api_t], g.A
    n, nout, ni = g.n, g.nout, g.ni
    o = ["/* Generated by tree2c. Do not edit."] + [" * " + _cmt(s) for s in about] + [
         " * Input x[%d] (%s), in this order:" % (ni, API)]
    o += [" *   %3d  %s" % (i, _cmt(s)) for i, s in enumerate(m["inputs"])]
    o += [" * Missing value = NaN. +-inf inputs take the same branches as in the original model.",
          " * Layout: %s." % "; ".join("%s, %d chains" % (x.layout.describe(), x.G) for x in g.models()),
          " * Portable C99 or later / C++11 or later: no allocation, no global state, only <math.h>, <stdint.h>, <float.h>.",
          " * Needs IEEE 754 float/double evaluated in their own precision (on 32-bit x86: -msse2 -mfpmath=sse).",
          " * -ffast-math and -Ofast are rejected at compile time: they break NaN handling and summation order. Define",
          " * TREE2C_ALLOW_FAST_MATH to accept that the results may then differ from the original.",
          " */",
          "#ifndef %s_TREE2C_H" % P, "#define %s_TREE2C_H" % P,
          "#include <float.h>", "#include <math.h>", "#include <stdint.h>",
          "#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || DBL_MANT_DIG != 53 || (defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0)",
          '#error "tree2c: needs IEEE 754 float/double evaluated in their own precision (32-bit x86: -msse2 -mfpmath=sse)"',
          "#endif",
          "#if (defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)) && !defined(TREE2C_ALLOW_FAST_MATH)",
          '#error "tree2c: -ffast-math / -Ofast change NaN handling and summation order (define TREE2C_ALLOW_FAST_MATH to accept)"',
          "#endif",
          "#if !defined(__cplusplus)", "#define %s_RESTRICT restrict" % P,
          "#elif defined(__GNUC__) || defined(_MSC_VER)", "#define %s_RESTRICT __restrict" % P,
          "#else", "#define %s_RESTRICT" % P, "#endif",
          ARM32_NEON,
          "/* 32-bit ARM NEON flushes float subnormals to zero (not IEEE 754): keep clang from vectorizing onto it */",
          '#pragma clang attribute push (__attribute__((target("no-neon"))), apply_to = function)',
          "#endif",
          "#define %s_NF %d   /* number of inputs */" % (P, ni), "#define %s_NMARGIN %d" % (P, n), "#define %s_NOUT %d" % (P, nout),
          "#define %s_NTREES %d" % (P, sum(len(x.m["trees"]) for x in g.models())), "#define %s_TREE2C_FORMAT %d" % (P, FORMAT_VERSION)]
    if model_id is not None:
        o.append('#define %s_MODEL_ID "%s"' % (P, model_id))
    if any(x.has_lin or x.sub for x in g.models()):  # FMA barrier: on x86 without FMA instructions the compiler cannot fuse, so no volatile needed
        o += ["#if (defined(__x86_64__) || defined(__i386__)) && !defined(__FMA__) && !defined(__FMA4__)",
              "#define %s_ROUNDED   /* no FMA instruction: a product cannot be fused into an addition */" % P,
              "#else",
              "#define %s_ROUNDED volatile   /* keep a product rounded on its own if multiply-add gets fused */" % P,
              "#endif"]
    if any(x.layout.aligned for x in g.models()):
        o += ["#if defined(__cplusplus)", "#define %s_ALIGNED alignas(64)   /* start of a cache line */" % P,
              "#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L", "#define %s_ALIGNED _Alignas(64)" % P,
              "#else", "#define %s_ALIGNED   /* C99: compiler default */" % P, "#endif"]
    links = set(_link_key(x.m["base"]) for x in g.models() if isinstance(x.m["base"], dict))
    pw = "multi_logit" in links or any(x.m.get("transform", {}).get("sum") == "pairwise" for x in g.models())
    nmax = max(max(x.n, x.nout) for x in g.models())
    need = ((["clip"] if links - {"identity"} else []) + (["logit_f"] if links & {"logit", "half_logit"} else [])
            + (["pairwise"] if pw else []) + (["code"] if any("encode" in x.m for x in g.models()) else []))
    for k in need + sorted(links):
        o += [s % {"p": name, "nmax": nmax} for s in HELPERS_C[k]]
    o += g.code()
    R = g.R
    if n == 1:
        o.append("static inline %s %s_margin(const %s *%s x) { %s mg[1]; %s_acc(x, mg); return mg[0]; }" % (A, name, API, R, A, name))
    else:
        o.append("static inline void %s_margin(const %s *%s x, %s *%s out) { %s_acc(x, out); }" % (name, API, R, A, R, name))
    if nout == 1:
        o.append("static inline %s %s_predict(const %s *%s x) { %s mg[%d], po[1]; %s_acc(x, mg); %s_post(mg, po); return po[0]; }"
                 % (A, name, API, R, A, n, name, name))
    else:
        o.append("static inline void %s_predict(const %s *%s x, %s *%s out) { %s mg[%d]; %s_acc(x, mg); %s_post(mg, out); }"
                 % (name, API, R, A, R, A, n, name, name))
    o += ["static inline void %s_both(const %s *%s x, %s *%s margin, %s *%s out) {" % (name, API, R, A, R, A, R),
          "  %s mg[%d];" % (A, n),
          "  %s_acc(x, margin);" % name,
          "  for (int q = 0; q < %d; q++) mg[q] = margin[q];" % n,
          "  %s_post(mg, out);" % name,
          "}",
          ARM32_NEON, "#pragma clang attribute pop", "#endif",
          "#endif"]
    return "\n".join(o) + "\n"
