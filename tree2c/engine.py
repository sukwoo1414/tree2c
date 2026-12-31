"""tree2c engine: IR (docs/IR.md) -> C header (C99 and C++). Implements the IR computation (docs/IR.md section 2) directly.

API (stateless, thread-safe, no allocation). T = input type of the functions (api_input, default dtype.input; float or double), A = accumulator type (dtype.acc):
  n_out == 1  :  A <name>_margin(const T *x)          otherwise:  void <name>_margin(const T *x, A *out)
  1 output    :  A <name>_predict(const T *x)         otherwise:  void <name>_predict(const T *x, A *out)
  void <name>_both(const T *x, A *margin, A *out)
margin is the value before mean and output transform (raw output of the original), bit-identical to ir.predict
(with a sub-model base, its libm link functions apply: docs/IR.md section 1).

Generated code and layouts (cbt, packed, flat): docs/DESIGN.md sections 2 and 3.
"""
import math
import re

import numpy as np

from . import ir as I

C_TYPE = {"f32": "float", "f64": "double"}
SIZE = {"f32": 4, "f64": 8}
FMAX = {t: float(np.finfo(T).max) for t, T in I.DT.items()}
MAX_DEPTH_CBT = 12
FLAT_RATIO = 4                                        # layout auto: cbt and packed up to this multiple of the flat data size
PACKED_TREES = 1.5                                    # layout auto: packed from this many trees per threshold table (the tables are searched once per call)
PACKED_SET_BYTES = 1 << 22                            # packed: limit of the category table size
LAYOUTS = ("cbt", "packed", "flat")
FORMAT_VERSION = 2                                    # header format version (<NAME>_TREE2C_FORMAT)
LIBM_TRANSFORMS = {"sigmoid", "exp", "expm1", "softmax", "softplus", "isolation", "cum_softplus"}   # output transforms that call libm
WIDTH = 100                                           # target line length of generated C (C99 guarantees logical lines of 4095 characters)
# clang (not gcc) vectorizes unrolled code onto 32-bit ARM NEON, which flushes float subnormals: the header disables NEON there
ARM32_NEON = "#if defined(__clang__) && defined(__arm__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))"


# ------------------------------------------------------------------ numeric literals, boundaries, arrays
def lit(v, t):
    """v as a C literal of type t ("f32"/"f64"): shortest decimal form that round-trips exactly in that type (f suffix for f32)."""
    v = float(v)
    if math.isinf(v):
        return "INFINITY" if v > 0 else "(-INFINITY)"
    s = str(np.float32(v)) if t == "f32" else repr(v)
    s = s if any(c in s for c in ".e") else s + ".0"
    return s + "f" if t == "f32" else s


def _f64(v):
    """v as a C double literal."""
    return lit(v, "f64")


def _wrap(items, indent="  "):
    """Joins initializer pieces (C expressions without commas) with commas into lines of about WIDTH characters (comma after each piece)."""
    lines, cur = [], ""
    for s in items:
        if cur and len(indent) + len(cur) + len(s) + 1 > WIDTH:
            lines.append(indent + cur)
            cur = ""
        cur += s + ","
    return lines + ([indent + cur] if cur else [])


def _array(ty, name, vals):
    """Lines of a static const array declaration (one line if short)."""
    head = "static const %s %s[%d] = {" % (ty, name, len(vals))
    one = head + ",".join(vals) + "};"
    return [one] if len(one) <= WIDTH else [head] + _wrap(vals) + ["};"]


def _braced(groups):
    """[[a, b], [c]] -> pieces ["{{a", "b}", "{c}}"] (joined with commas: {{a,b},{c}}; for splitting a struct initializer with _wrap)."""
    out = []
    for g in groups:
        g = list(g)
        g[0] = "{" + g[0]                             # one element: g[0] and g[-1] are the same item
        g[-1] += "}"
        out += g
    out[0] = "{" + out[0]
    out[-1] += "}"
    return out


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


def tree_depth(t):
    """Maximum number of internal nodes on a root-to-leaf path."""
    if not t["slot"]:
        return 0
    d, st = 0, [(0, 1)]
    while st:
        j, k = st.pop()
        d = max(d, k)
        st += [(c, k + 1) for c in (t["left"][j], t["right"][j]) if c >= 0]
    return d


def _cat_set(x):
    """Category set x -> (CN, CW words). Sorted list (CN = -length, binary search) only for widely scattered sets whose
    bitset (CN = word count >= 0, one-step test) exceeds 4 * list length + 16 words; bitset otherwise."""
    nw = x[-1] // 32 + 1 if x else 0
    if nw > 4 * len(x) + 16:
        return -len(x), list(x)
    w = [0] * nw
    for c in x:
        w[c >> 5] |= 1 << (c & 31)
    return nw, w


def _uint(nmax):
    """Smallest unsigned C integer type holding 0..nmax."""
    return "uint8_t" if nmax <= 0xFF else "uint16_t" if nmax <= 0xFFFF else "uint32_t"


UINT_SIZE = {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4}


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
        self.cat_list = any(_cat_set(x)[0] < 0 for x in cats)      # any category set stored as a sorted list
        self.has_lin = any("lin" in t for t in trees)
        self.has_sca = any("out" in t for t in trees)
        self.has_vec = any("out" not in t for t in trees)
        self.leaf_in_th = not self.has_vec and not self.has_lin and self.in_t == self.acc_t   # flat: leaf value in TH at the leaf position
        self.D = max([1] + [tree_depth(t) for t in trees])
        self.inf = inf_mode(m["test_op"], {(x, self.bound(x)) for t in trees for x in t["test"] if not isinstance(x, list)}, self.in_t)
        self.layout = self.choose_layout(layout)
        # what the slot loop reads: the slots; packed: the slots of the threshold tables, then the categorical slots
        self.rows = m["slots"] if self.layout != "packed" else [m["slots"][x[0]] for x in self.tables + self.sets]
        self.slots_in_order = all(s["in"] == i for i, s in enumerate(self.rows))   # row i reads input i
        self.has_nan_if = any("nan_if" in s for s in self.rows)
        self.G = max(1, min(int(chains), self.nt))
        self.es = m.get("early_stop")                   # if present, all trees have scalar leaves (docs/IR.md section 6.6)
        self.one = self.n == 1 and not self.has_vec     # 1 output, scalar leaves: accumulator in scalar variable s (stays in a register)
        self.need_out = self.has_sca and not self.one   # output index array OUT for scalar leaves (unused with 1 output and scalar leaves: added to s)
        # whether a libm call follows margin (output transform; for a sub-model, the outer link). If so, margin passes through volatile (acc_func step 6)
        self.libm_after = (m.get("transform") or {}).get("name") in LIBM_TRANSFORMS
        self.sub = None
        if isinstance(m["base"], dict):
            self.sub = _Gen(m["base"]["model"], fn + "_b", self.in_t, root, "auto", chains)
            self.sub.libm_after |= m["base"]["link"] != "identity"

    def choose_layout(self, layout):
        """Layout for the argument "auto" or one of LAYOUTS (rule: docs/DESIGN.md section 3). ValueError if the requested layout is unusable."""
        if layout != "auto":
            if layout not in LAYOUTS:
                raise ValueError("layout must be auto, %s: %r" % (", ".join(LAYOUTS), layout))
            why = {"cbt": self.cbt_blocker, "packed": self.pack, "flat": lambda: None}[layout]()
            if why:
                raise ValueError("cannot use %s layout: %s" % (layout, why))
            return layout
        limit = FLAT_RATIO * self.flat_bytes()
        if not self.cbt_blocker() and self.cbt_bytes() <= limit:
            return "cbt"
        if not self.pack() and self.nt >= PACKED_TREES * len(self.tables) and self.packed_bytes() <= limit:
            return "packed"
        return "flat"

    def cbt_bytes(self):
        """Bytes of cbt data (one struct {th, lv, fe} per tree), alignment padding inside and between structs included."""
        NI, NL = 2 ** self.D - 1, 2 ** self.D
        w = self.n if self.has_vec else 1
        c, a = SIZE[self.in_t], SIZE[self.acc_t]
        up = lambda v, k: -(-v // k) * k                    # round v up to a multiple of k
        one = up(c * NI, a) + a * NL * w + UINT_SIZE[_uint(2 * self.ns)] * NI   # th, (padding), lv, fe
        return up(one, max(c, a)) * self.nt

    def leaf_bytes(self):
        """Bytes of LV."""
        return SIZE[self.acc_t] * sum(len(t["leaf"]) * self.leaf_width(t) for t in self.m["trees"])

    def flat_bytes(self):
        """Bytes of flat node data (TH, LC, FE, ROOT, LV, category sets), linear leaves not included."""
        ni = sum(len(t["slot"]) for t in self.m["trees"])   # internal nodes
        nn, nlv = 2 * ni + self.nt, 0 if self.leaf_in_th else self.leaf_bytes()
        lc = 2 if nn < 32768 and nlv <= 32768 * SIZE[self.acc_t] else 4
        sets = [_cat_set(x) for t in self.m["trees"] for x in t["test"] if isinstance(x, list)]
        cat = 4 * nn + sum(9 + 4 * len(w) for _, w in sets) if sets else 0
        return (SIZE[self.in_t] + lc + UINT_SIZE[_uint(2 * self.ns)]) * nn + 4 * self.nt + nlv + cat

    def packed_bytes(self):
        """Bytes of packed node data (N, ROOT, LV, TB, CT), small index tables and linear leaves not included. After pack()."""
        tb = sum(len(b) // 16 + 1 for _, b in self.tables) * 16 * SIZE[self.in_t]
        return 4 * len(self.words) + 4 * self.nt + self.leaf_bytes() + tb + self.set_bytes

    def cbt_blocker(self):
        """Reason the cbt layout is unusable (None if usable)."""
        if self.nt == 0:
            return "no trees"
        if self.has_cat:
            return "has categorical nodes"
        if self.has_lin:
            return "has linear leaves"
        if self.has_sca and self.has_vec:
            return "mixes scalar-leaf and vector-leaf trees"
        if self.D > MAX_DEPTH_CBT:
            return "depth %d > %d" % (self.D, MAX_DEPTH_CBT)
        return None

    # -- all layouts: boundary, slot (missing-direction copy), array
    def bound(self, x):
        """Boundary of threshold x."""
        return boundary(self.m["test_op"], x, self.in_t)

    def node_fe_th(self, t, j):
        """cbt, flat: numeric node j of tree t -> (FE slot index, boundary). Nodes sending missing right read the second slot copy (ns + slot)."""
        s = t["slot"][j]
        return (s if t["miss_left"][j] else self.ns + s), self.bound(t["test"][j])

    def arr(self, ty, nm, vals, f=str):
        """Lines of constant array <P>_<nm> (one element 0 if empty)."""
        return _array(ty, "%s_%s" % (self.P, nm), [f(v) for v in vals] or ["0"])

    # -- flat and packed: leaves
    def leaf_width(self, t):
        """Values per leaf of tree t."""
        return 1 if "out" in t else self.n

    def leaf_arrays(self, order=None):
        """OUT, VEC, LV and the linear leaves LIN* (list of C lines). order: leaf numbers per tree in output order (None = IR order).
        LIN* use LV positions (LINN = -1 for non-linear leaves)."""
        trees, o = self.m["trees"], []
        order = order or [range(len(t["leaf"])) for t in trees]
        if self.need_out:
            o += self.arr("int32_t", "OUT", [t.get("out", 0) for t in trees])
        if self.has_sca and self.has_vec:              # marks vector-leaf trees (OUT stays >= 0: avoids negative subscript warnings)
            o += self.arr("uint8_t", "VEC", [int("out" not in t) for t in trees])
        lv = [x for t, ls in zip(trees, order) for v in (t["leaf"][k] for k in ls) for x in (v if isinstance(v, list) else [v])]
        o += self.arr(self.A, "LV", lv, lambda v: lit(v, self.acc_t))
        if self.has_lin:
            c, s, n, ins, ws = [], [], [], [], []
            for t, ls in zip(trees, order):
                for lin in [t["lin"][k] for k in ls] if "lin" in t else [None] * (len(t["leaf"]) * self.leaf_width(t)):
                    c0, i0, w0 = lin or (0.0, [], [])
                    c.append(c0)
                    s.append(len(ins) if lin else 0)
                    n.append(len(i0) if lin else -1)
                    ins += i0
                    ws += w0
            o += (self.arr("double", "LINC", c, _f64) + self.arr("int32_t", "LINS", s) + self.arr("int32_t", "LINN", n)
                  + self.arr("uint32_t", "LINI", ins) + self.arr("double", "LINW", ws, _f64))
        return o

    # -- packed arrays
    def pack_tables(self):
        """Threshold tables and category sets of all trees. Sets
          tables = [(slot, up to 255 ascending boundaries)], ntop = block ends per table (TT), sets = [(slot, largest category, [(set, missing left)])],
          set_bytes = size of the category table, n_ranks = length of the rank array r.
        r holds the ranks (left copies, right copies), then one 0/1 entry per category set.
        Returns {(slot, boundary or set, missing left): (index in r, q)}; the node goes right if r[index] > q."""
        num, cat = {}, {}                               # slot -> boundaries; slot -> category sets (dict: in order of first use)
        for t in self.m["trees"]:
            for s, x, ml in zip(t["slot"], t["test"], t["miss_left"]):
                if isinstance(x, list):
                    cat.setdefault(s, {})[tuple(x), ml] = None
                else:
                    num.setdefault(s, set()).add(self.bound(x))
        self.tables = [(s, b[k:k + 255]) for s in sorted(num) for b in [sorted(num[s])] for k in range(0, len(b), 255)]
        self.ntop = -(-max([len(b) // 16 for _, b in self.tables] + [0]) // 4) * 4   # multiple of 4: gcc -O2 vectorizes only without a remainder loop
        self.sets = [(s, max([x[-1] for x, _ in cat[s] if x] + [0]), list(cat[s])) for s in sorted(cat)]
        self.set_bytes = sum((mx + 3) * len(keys) for _, mx, keys in self.sets)
        ntab, at = len(self.tables), {}
        for k, (s, b) in enumerate(self.tables):
            for q, v in enumerate(b):
                at[s, v, 1], at[s, v, 0] = (k, q), (ntab + k, q)
        n = 2 * ntab
        for s, _, keys in self.sets:
            at.update({(s, *key): (n + i, 0) for i, key in enumerate(keys)})
            n += len(keys)
        self.n_ranks = max(n, 256)                      # a leaf holds the low 8 bits of its number in the slot field: also a valid index
        return at

    def pack(self):
        """Plans the packed layout: tables (pack_tables), then the nodes. Returns the reason it is unusable (None if usable). Sets
          slot_bits = width of the slot field, words = node words of all trees, roots = first node per tree,
          leaves = IR leaf numbers per tree in node order, bases = leaves before each block of 256 nodes."""
        trees = self.m["trees"]
        if not any(t["slot"] for t in trees):
            return "no splits"
        if self.has_sca and self.has_vec:
            return "mixes scalar-leaf and vector-leaf trees"
        at = self.pack_tables()
        if self.set_bytes > PACKED_SET_BYTES:
            return "category tables above %d bytes" % PACKED_SET_BYTES
        self.slot_bits = (self.n_ranks - 1).bit_length()
        self.words, self.roots, self.leaves, self.bases, nl = [], [], [], [], 0   # nl: leaves so far
        for t in trees:
            pad = -len(self.words) % 16                 # start the tree on a cache line (64 bytes) if this adds at most 1/8 to it
            pad = pad if 8 * pad <= 2 * len(t["slot"]) + 1 else 0
            self.roots.append(len(self.words) + pad)
            self.leaves.append([])
            order = [None] * pad + [0 if t["slot"] else -1]   # breadth-first, siblings adjacent (as in flat)
            for p, j in enumerate(order):               # (also visits items appended to order in the loop)
                if len(self.words) % 256 == 0:
                    self.bases.append(nl)
                if j is None:
                    self.words.append(255)              # unused
                    continue
                if j < 0:
                    self.words.append((nl & 255) << 8 | 255)
                    self.leaves[-1].append(-1 - j)
                    nl += 1
                    continue
                x, step = t["test"][j], len(order) - p
                slot, q = at[t["slot"][j], tuple(x) if isinstance(x, list) else self.bound(x), t["miss_left"][j]]
                if step >> (24 - self.slot_bits):
                    return "a tree is too large for 32-bit nodes"
                self.words.append(step << (8 + self.slot_bits) | slot << 8 | q)
                order += [t["left"][j], t["right"][j]]
        return None

    def packed_arrays(self):
        """Constant arrays of the packed layout (list of C lines): threshold tables, category tables, nodes, leaves."""
        o, off, tb, top = [], [], [], []
        for _, b in self.tables:                        # blocks of 16, padded with +inf; top: last of each full block
            off.append(len(tb))
            tb += b + [math.inf] * (16 - len(b) % 16)
            top += b[15::16] + [math.inf] * (self.ntop - len(b) // 16)
        num = lambda v: lit(v, self.in_t)
        if self.tables:
            o += self.arr(self.IN, "TB", tb, num) + self.arr("uint32_t", "TO", off) + self.arr("uint8_t", "TN", [len(b) for _, b in self.tables])
            if self.ntop:
                o += self.arr(self.IN, "TT", top, num)
        if self.sets:
            ct, co = [], []
            for _, mx, keys in self.sets:               # one line of 0/1 (1 = right) per category 0..mx, for other values, for missing
                co.append(len(ct))
                ks = [(frozenset(x), ml) for x, ml in keys]
                ct += [int(c not in x) for c in range(mx + 2) for x, _ in ks] + [int(not ml) for _, ml in ks]
            o += (self.arr("uint8_t", "CT", ct) + self.arr("uint32_t", "CO", co) + self.arr("uint32_t", "CM", [mx + 1 for _, mx, _ in self.sets])
                  + self.arr("uint32_t", "CN", [len(k) for _, _, k in self.sets]))
        o += ["%s_ALIGNED" % self.root.upper()]         # applies to N
        return (o + self.arr("uint32_t", "N", self.words, lambda v: "%du" % v) + self.arr("uint32_t", "ROOT", self.roots)
                + self.arr("uint32_t", "LB", self.bases) + self.leaf_arrays(self.leaves))

    # -- flat arrays
    def flat_arrays(self):
        """Constant arrays of the flat layout (list of C lines): nodes, leaves, linear leaves and category sets of all trees, concatenated."""
        m = self.m
        th, lc, fe, kd, roots = [], [], [], [], []
        cat_off, cat_n, cat_ml, cat_w = [], [], [], []   # category set k: bitset (CN = word count >= 0) or sorted list (CN = -length) in CW[CO[k]...]
        first = 0                                     # position in LV of the first leaf of the tree
        for t in m["trees"]:
            base = len(th)
            roots.append(base)
            order = [0 if t["slot"] else -1]          # renumber breadth-first: siblings adjacent. internal node j (>=0), leaf ~l (<0)
            for j in order:                           # (also visits items appended to order in the loop)
                if j >= 0:
                    order += [t["left"][j], t["right"][j]]
            pos = {j: p for p, j in enumerate(order, base)}
            th += [0.0] * len(order)
            lc += [0] * len(order)
            fe += [0] * len(order)
            kd += [-1] * len(order)
            for p, j in enumerate(order, base):
                if j < 0:
                    li = -1 - j
                    if self.leaf_in_th:               # leaf: TH = leaf value, LC = -1 (no LV: one read less at the leaf)
                        th[p], lc[p] = t["leaf"][li], -1
                    else:                             # leaf: LC = -1 - (position in LV)
                        lc[p] = -1 - (first + li * self.leaf_width(t))
                    continue
                lc[p] = pos[t["left"][j]]
                x = t["test"][j]
                if isinstance(x, list):
                    kd[p] = len(cat_off)
                    cn, w = _cat_set(x)
                    cat_off.append(len(cat_w))
                    cat_n.append(cn)
                    cat_ml.append(t["miss_left"][j])
                    cat_w += w
                    fe[p] = t["slot"][j]
                else:
                    fe[p], th[p] = self.node_fe_th(t, j)
            first += len(t["leaf"]) * self.leaf_width(t)
        o = self.arr(self.IN, "TH", th, lambda v: lit(v, self.in_t))
        o += self.arr("int16_t" if -32768 <= min(lc + [0]) and max(lc + [0]) < 32768 else "int32_t", "LC", lc)
        o += self.arr(_uint(2 * self.ns), "FE", fe) + self.arr("int32_t", "ROOT", roots)
        if self.has_cat:
            o += (self.arr("int32_t", "KD", kd) + self.arr("uint32_t", "CO", cat_off) + self.arr("int32_t", "CN", cat_n)
                  + self.arr("uint8_t", "CML", cat_ml) + self.arr("uint32_t", "CW", cat_w))
        if not self.leaf_in_th:
            o += self.leaf_arrays()
        elif self.need_out:
            o += self.arr("int32_t", "OUT", [t["out"] for t in m["trees"]])
        return o

    # -- cbt arrays: one block per tree
    def cbt_arrays(self):
        """Constant arrays of the cbt layout (list of C lines): one full depth-D tree block (struct) per tree."""
        m, P, D = self.m, self.P, self.D
        NI, NL = 2 ** D - 1, 2 ** D
        w = self.n if self.has_vec else 1
        pad = 2 * self.ns                             # slot that is always 0
        o = ["typedef struct { %s th[%d]; %s lv[%d]; %s fe[%d]; } %s_TB;" % (self.IN, NI, self.A, NL * w, _uint(pad), NI, P),
             "static const %s_TB %s_M[%d] = {" % (P, P, self.nt)]
        for t in m["trees"]:
            th, lv, fe = [math.inf] * NI, [0.0] * (NL * w), [pad] * NI

            def fill(node, j, d):
                if node < 0:                          # leaf: fill down to depth D with the same value (dummy nodes always go left)
                    if d == D:
                        v = t["leaf"][-1 - node]
                        lv[(j - NI) * w:(j - NI + 1) * w] = v if isinstance(v, list) else [v]
                    else:
                        fill(node, 2 * j + 1, d + 1)
                        fill(node, 2 * j + 2, d + 1)
                    return
                fe[j], th[j] = self.node_fe_th(t, node)
                fill(t["left"][node], 2 * j + 1, d + 1)
                fill(t["right"][node], 2 * j + 2, d + 1)
            fill(0 if t["slot"] else -1, 0, 0)
            o += _wrap(_braced([[lit(v, self.in_t) for v in th], [lit(v, self.acc_t) for v in lv], map(str, fe)]))
        o.append("};")
        if self.need_out:
            o += self.arr(_uint(self.n), "OUT", [t["out"] for t in m["trees"]])
        return o

    def arrays(self):
        """Constant arrays of this model (list of C lines): encode lists, weighted_median weights, slot tables, then tree arrays of the layout."""
        enc = [v for e in self.m.get("encode", ()) for v in e["values"]]
        ev = self.arr("double", "EV", enc, _f64) if enc and (self.nt or self.sub) else []   # encode lists concatenated (only when the input is read)
        tr = self.m.get("transform") or {}
        wm = self.arr("double", "WM", tr["w"], _f64) if tr.get("name") == "weighted_median" else []
        if not self.nt:                             # no trees: no tree arrays
            return ev + wm
        sl, st = self.rows, []                      # slot tables (step 2 loop): input of each row, nan_if bounds
        if not self.slots_in_order:
            st += self.arr(_uint(max(x["in"] for x in sl)), "SI", [x["in"] for x in sl])
        if self.has_nan_if:                         # row without nan_if: [inf, -inf], holds no value
            lo, hi = zip(*(x.get("nan_if", (math.inf, -math.inf)) for x in sl))
            st += self.arr("double", "NL", lo, _f64) + self.arr("double", "NH", hi, _f64)
        return ev + wm + st + {"cbt": self.cbt_arrays, "packed": self.packed_arrays, "flat": self.flat_arrays}[self.layout]()

    # -- functions
    def stop_line(self, k1):
        """Early stopping check after adding k1 trees (k1 = C expression). With early stopping all trees have scalar leaves, so n_out 1 uses s."""
        es = self.es
        cond = ("2.0 * fabs((double)s) > %s" % lit(es["gap"], "f64")) if self.one else "%s_stop(acc)" % self.fn
        return "if ((%s) %% %d == 0 && %s) goto done;" % (k1, es["period"] * self.n, cond)

    def funcs(self):
        """Functions of this model (list of C lines): category test, leaf number, cbt step, early stopping, accumulation, output."""
        return self.cat_funcs() + self.leaf_func() + self.step_macro() + self.stop_func() + self.acc_func() + self.post_func()

    def cat_funcs(self):
        """flat categorical nodes: v (not NaN) -> category c (cat_int, docs/IR.md section 2 step 3) -> whether c is in set k; whether node i goes right."""
        if not self.has_cat or self.layout != "flat":
            return []
        P, fn, IN = self.P, self.fn, self.IN
        ci = self.m.get("cat_int")
        o = ["static inline int %s_cat_left(uint32_t k, %s v) {" % (fn, IN),
             "  if (!(v %s) || !(v < 4294967296.0)) return 0;" % ("> -1" if ci == "trunc" else ">= 0"),
             "  const uint32_t c = (uint32_t)v;%s" % ("   /* toward zero: -1 < v < 0 gives 0 */" if ci == "trunc" else
                                                    "   /* drop the fraction */" if ci == "floor" else "")]
        if ci is None:
            o.append("  if ((%s)c != v) return 0;   /* integers only */" % IN)
        o += ["  const uint32_t *s = %s_CW + %s_CO[k];" % (P, P),
              "  const int32_t n = %s_CN[k];" % P,
              "  if (n >= 0) return (c >> 5) < (uint32_t)n && ((s[c >> 5] >> (c & 31u)) & 1u);   /* bitset */"]
        if self.cat_list:
            o += ["  uint32_t lo = 0, hi = (uint32_t)-n;   /* sorted list */",
                  "  while (lo < hi) { const uint32_t mid = (lo + hi) / 2u; if (s[mid] < c) lo = mid + 1u; else hi = mid; }",
                  "  return lo < (uint32_t)-n && s[lo] == c;"]
        else:
            o.append("  return 0;")
        return o + ["}",
                    "static inline int %s_right(int32_t i, const %s *xx, const %s *sv) {   /* does flat node i send the row right? */" % (fn, IN, IN),
                    "  const int32_t k = %s_KD[i];" % P,
                    "  if (k < 0) return xx[%s_FE[i]] >= %s_TH[i];" % (P, P),
                    "  const %s v = sv[%s_FE[i]];" % (IN, P),
                    "  if (v != v) return !%s_CML[k];" % P,
                    "  return !%s_cat_left((uint32_t)k, v);" % fn,
                    "}"]

    def leaf_func(self):
        """packed: node i (a leaf) -> leaf number. LB = leaves before each block of 256 nodes; at most 255 more precede i in its block."""
        if self.layout != "packed":
            return []
        P = self.P
        return ["static inline int32_t %s_leaf(uint32_t i) {   /* number of leaf node i */" % self.fn,
                "  const uint32_t b = %s_LB[i >> 8];" % P,
                "  return (int32_t)(b + (uint8_t)((%s_N[i] >> 8) - b));" % P,
                "}"]

    def step_macro(self):
        """cbt: node j of tree t -> child, 2j + 1 (left) or 2j + 2 (right if value >= boundary). Same value in both forms."""
        if self.layout != "cbt":
            return []
        return ["/* one level down, in the form each compiler turns into the shorter branch-free code */",
                "#if defined(__clang__)",
                "#define %s_STEP(j, t) j = 2u * j + 2u - (unsigned)!(xx[t->fe[j]] >= t->th[j])" % self.P,
                "#else",
                "#define %s_STEP(j, t) j = 2u * j + 1u + (xx[t->fe[j]] >= t->th[j])" % self.P,
                "#endif"]

    def stop_func(self):
        """Early stopping condition (n_out > 1): difference of the top two acc values > gap."""
        if not self.es or self.one or not self.nt:
            return []
        return ["static inline int %s_stop(const %s *acc) {   /* top two values, picked in libstdc++ std::partial_sort order */" % (self.fn, self.A),
                "  double h0 = (double)acc[0], h1 = (double)acc[1];",
                "  if (!(h1 > h0)) { h0 = h1; h1 = (double)acc[0]; }",
                "  for (int q = 2; q < %d; q++) { const double v = (double)acc[q]; if (v > h0) { if (h1 > v) h0 = v; else { h0 = h1; h1 = v; } } }" % self.n,
                "  return h1 - h0 > %s;" % lit(self.es["gap"], "f64"),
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
                o.append("    if (fabs((double)v) <= %s) v = 0;" % lit(z, "f64"))
            o += ["    xs[i] = v;", "  }"]
            off = 0
            for e in m.get("encode", ()):              # category value -> position in the list (code). Codes are integers: zero_band affects them only when >= 1
                i, k = e["in"], len(e["values"])
                o.append("  xs[%d] = (%s)%s_code((double)x[%d], %s_EV + %d, %d);   /* category value -> code */"
                         % (i, IN, self.root, i, self.P, off, k))
                if z is not None and z >= 1:
                    o.append("  if (fabs((double)xs[%d]) <= %s) xs[%d] = 0;" % (i, lit(z, "f64"), i))
                off += k
        # 2. slots (only with trees)
        if self.nt:
            o += self.ranks() if self.layout == "packed" else self.slots()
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

    def slot_note(self):
        """Comment on the loop over self.rows."""
        note = ([] if self.slots_in_order else ["row i reads input SI[i]"]) + (["missing if in [NL[i], NH[i]]"] if self.has_nan_if else [])
        return "   /* %s */" % "; ".join(note) if note else ""

    def slot_value(self, i="i"):
        """C lines: value v of row i, isn = missing."""
        v = "xs[%s]" % i if self.slots_in_order else "xs[%s_SI[%s]]" % (self.P, i)
        if self.has_nan_if:
            v = "((double)%s >= %s_NL[%s] && (double)%s <= %s_NH[%s]) ? (%s)NAN : %s" % (v, self.P, i, v, self.P, i, self.IN, v)
        return ["    const %s v = %s;" % (self.IN, v), "    const int isn = v != v;"]

    def clamped(self):
        """(C lines, name) of the value to compare: v, or w = v with infinite values mapped to +-MAX if the thresholds of this model need it (inf_mode)."""
        if "clamp" not in self.inf:
            return [], "v"
        mx, w = lit(FMAX[self.in_t], self.in_t), "v"
        if self.inf[1] == "clamp":
            w = "(v < -%s ? -%s : %s)" % (mx, mx, w)
        if self.inf[0] == "clamp":
            w = "(v > %s ? %s : %s)" % (mx, mx, w)
        return ["    const %s w = %s;" % (self.IN, w)], "w"

    def ranks(self):
        """Step 2 for packed: r[k] = number of boundaries of table k that are <= the value (missing: r[k] = 0, r[tables + k] = all), then one 0/1 entry
        per category set (1 = right). Table search: count in the block ends TT, then in the block of 16 (its last element adds 0 unless the value is
        +inf: 16 comparisons vectorize without a remainder)."""
        P, ntab = self.P, len(self.tables)
        o = ["  uint8_t r[%d] = {0};" % self.n_ranks]
        if ntab:
            clamp, w = self.clamped()
            o += ["  for (int i = 0; i < %d; i++) {%s" % (ntab, self.slot_note())] + self.slot_value() + clamp + ["    const uint32_t m = %s_TN[i];" % P, "    uint32_t h = 0, k = 0;"]
            if self.ntop:
                o += ["    const %s *e = %s_TT + i * %d;" % (self.IN, P, self.ntop),
                      "    for (int j = 0; j < %d; j++) h += (uint32_t)(%s >= e[j]);" % (self.ntop, w),
                      "    if (h > m / 16u) h = m / 16u;   /* value +inf: padding counted */"]
            o += ["    const %s *b = %s_TB + %s_TO[i] + 16u * h;" % (self.IN, P, P),
                  "    for (int j = 0; j < 16; j++) k += (uint32_t)(%s >= b[j]);" % w,
                  "    k += 16u * h;",
                  "    if (k > m) k = m;",
                  "    r[i] = (uint8_t)(isn ? 0u : k); r[%d + i] = (uint8_t)(isn ? m : k);" % ntab,
                  "  }"]
        if self.sets:
            ci = self.m.get("cat_int")
            val = self.slot_value("%d + i" % ntab if ntab else "i")
            o += ["  uint8_t *rc = r + %d;" % (2 * ntab),
                  "  for (int i = 0; i < %d; i++) {   /* line c of the category table: category, or CM[i] = other, CM[i] + 1 = missing */" % len(self.sets)] + val + [
                  "    uint32_t c = %s_CM[i];" % P,
                  "    if (isn) c++;",
                  "    else if (v %s && v < (%s)c) {" % ("> -1" if ci == "trunc" else ">= 0", self.IN)]
            if ci is None:                              # integers only
                o += ["      const uint32_t u = (uint32_t)v;", "      if ((%s)u == v) c = u;" % self.IN]
            else:
                o.append("      c = (uint32_t)v;")
            o += ["    }",
                  "    const uint8_t *s = %s_CT + %s_CO[i] + c * %s_CN[i];" % (P, P, P),
                  "    for (uint32_t j = 0; j < %s_CN[i]; j++) *rc++ = s[j];" % P,
                  "  }"]
        return o

    def slots(self):
        """Step 2 slots: two missing copies (xx[s] = left if missing, xx[ns + s] = right if missing), original value sv for categories.
        Always-0 slot xx[2ns] is read by cbt dummy nodes (flat has it only without slots: avoids an empty array)."""
        IN, ns = self.IN, self.ns
        zero = int(self.layout == "cbt" or not ns)
        o = ["  %s xx[%d];" % (IN, 2 * ns + zero)]
        if self.has_cat:
            o.append("  %s sv[%d];" % (IN, ns))
        clamp, w = self.clamped()
        o += (["  for (int i = 0; i < %d; i++) {%s" % (ns, self.slot_note())] + self.slot_value() + clamp
              + ["    xx[i] = isn ? -INFINITY : %s; xx[%d + i] = isn ? INFINITY : %s;%s" % (w, ns, w, " sv[i] = v;" if self.has_cat else ""),
                 "  }"])
        return o + (["  xx[%d] = 0;" % (2 * ns)] if zero else [])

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
        block, k = {"cbt": (self.cbt_block, "k"), "packed": (self.packed_block, "t"), "flat": (self.flat_block, "t")}[self.layout]
        G, nfull = self.G, self.nt // self.G
        o = ["  %s s = acc[0];" % self.A] if self.one else []
        if nfull:
            o.append("  for (int %s = 0; %s < %d; %s += %d) {" % (k, k, nfull * G, k, G))
            o += ["    " + s for s in block(G, k)]
            o.append("  }")
        if self.nt > nfull * G:
            o += ["  {"] + ["    " + s for s in block(self.nt - nfull * G, str(nfull * G))] + ["  }"]
        if self.es:
            o.append("done:;")
        if self.one:
            o.append("  acc[0] = s;")
        return o

    def add_scalar(self, tx, v):
        """Adds value v (C expression) of tree tx to s or to the output of the tree."""
        o = "s" if self.one else "acc[%s_OUT[%s]]" % (self.P, tx)
        return "%s = %s + %s;" % (o, o, v)

    def add_leaf(self, tx, l, scalar=None):
        """Adds the leaf of tree tx at LV position l (C expressions). scalar: C expression of the value, if not LV[l]."""
        P, A = self.P, self.A
        if self.has_lin:
            sca = ["{",
                   "  const int32_t l = %s;" % l,
                   "  %s v = %s_LV[l];" % (A, P),
                   "  if (%s_LINN[l] >= 0) {" % P,
                   "    double ls = %s_LINC[l];" % P,
                   "    const int32_t b0 = %s_LINS[l];" % P,
                   "    int j = 0;",
                   "    for (; j < %s_LINN[l]; j++) {" % P,
                   "      const double xv = (double)xs[%s_LINI[b0 + j]];" % P,
                   "      if (xv != xv) break;",
                   "      %s double p = %s_LINW[b0 + j] * xv;   /* rounded product: no FMA contraction */" % (self.RND, P),
                   "      ls = ls + p;",
                   "    }",
                   "    if (j == %s_LINN[l]) v = (%s)ls;" % (P, A),
                   "  }",
                   "  " + self.add_scalar(tx, "v"),
                   "}"]
        else:
            sca = [self.add_scalar(tx, scalar or "%s_LV[%s]" % (P, l))]
        vec = "for (int q = 0; q < %d; q++) acc[q] = acc[q] + %s_LV[%s + q];" % (self.n, P, l)
        if self.has_sca and self.has_vec:
            b = ["if (!%s_VEC[%s]) {" % (P, tx)] + ["  " + x for x in sca] + ["} else " + vec]
        elif self.has_sca:
            b = sca
        else:
            b = [vec]
        if self.es:
            b.append(self.stop_line("%s + 1" % tx))
        return b

    def packed_block(self, g, base):
        """packed: trees base ... base + g - 1 descend one level at a time in turn. A node word holds, from the top bits: distance to the left child,
        rank slot, rank; right if r[slot] > rank. A leaf has distance 0 and rank 255 (stays), slot field = low 8 bits of its number (leaf_func)."""
        P, S = self.P, 8 + self.slot_bits
        slot = "(uint8_t)(n >> 8)" if self.slot_bits == 8 else "(n >> 8) & %du" % ((1 << self.slot_bits) - 1)   # uint8_t casts: gcc then uses byte instructions

        def level(test):
            return ["n = %s_N[i%d];%s i%d += (n >> %d) + (uint32_t)((uint8_t)n < r[%s]);" % (P, k, " a &= n;" if test else "", k, S, slot)
                    for k in range(g)]
        b = ["uint32_t n, a, %s;" % ", ".join("i%d = %s_ROOT[%s + %d]" % (k, P, base, k) for k in range(g))]
        b += 2 * level(False) + ["do {"] + ["  " + s for s in level(False) + ["a = 255u;"] + level(True)]
        b.append("} while ((uint8_t)a != 255u);   /* until every tree is at a leaf */")
        for k in range(g):
            b += self.add_leaf("%s + %d" % (base, k), "%s_leaf(i%d)" % (self.fn, k) + (" * %d" % self.n if self.has_vec else ""))
        return b

    def flat_block(self, g, base):
        """flat: trees base ... base + g - 1 descend one level at a time in turn, a tree at a leaf stays there; then leaf values are summed in tree order."""
        P, fn = self.P, self.fn
        if self.has_cat:
            right = lambda i: "%s_right(%s, xx, sv)" % (fn, i)
        else:
            right = lambda i: "(xx[%s_FE[%s]] >= %s_TH[%s])" % (P, i, P, i)

        ii, cc = ["i%d" % k for k in range(g)], ["c%d" % k for k in range(g)]
        b = ["int32_t %s;" % ", ".join("%s = %s_ROOT[%s + %d]" % (ii[k], P, base, k) for k in range(g)),
             "int32_t %s;" % ", ".join(cc),
             "for (;;) {"]
        b += ["  %s = %s_LC[%s];" % (cc[k], P, ii[k]) for k in range(g)]
        b.append("  if ((%s) < 0) break;   /* every tree is at a leaf */" % " & ".join(cc))
        b += ["  %s = %s < 0 ? %s : %s + %s;" % (ii[k], cc[k], ii[k], cc[k], right(ii[k])) for k in range(g)]
        b.append("}")
        for k in range(g):
            b += self.add_leaf("%s + %d" % (base, k), "(-1 - %s)" % cc[k], "%s_TH[%s]" % (P, ii[k]) if self.leaf_in_th else None)
        return b

    def cbt_block(self, g, base):
        """cbt: trees base ... base + g - 1, unrolled, descend D times together; leaf values summed in tree order."""
        P, n, D = self.P, self.n, self.D
        NI = 2 ** D - 1
        b = ["const %s_TB %s;" % (P, ", ".join("*t%d = %s_M + %s + %d" % (i, P, base, i) for i in range(g))),
             "unsigned %s;" % ", ".join("j%d = 0" % i for i in range(g))]
        for _ in range(D):                            # also the first step (j = 0): gcc turns the simplified j = 1u + (...) into a branch
            b += ["%s_STEP(j%d, t%d);" % (P, i, i) for i in range(g)]
        for i in range(g):
            li = "j%d - %du" % (i, NI)
            if self.has_vec:
                b.append("for (int q = 0; q < %d; q++) acc[q] = acc[q] + t%d->lv[(%s) * %du + (unsigned)q];" % (n, i, li, n))
            else:
                b.append(self.add_scalar("%s + %d" % (base, i), "t%d->lv[%s]" % (i, li)))
            if self.es:
                b.append(self.stop_line("%s + %d" % (base, i + 1)))
        return b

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
    """Layout gen_header uses for outer model m (one of LAYOUTS). layout "cbt" or "packed" where unusable: ValueError."""
    I.verify(m)
    return _Gen(m, "x", m["dtype"]["input"], "x", layout).layout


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
          " * Layout: %s." % "; ".join("%s%s, %d chains" % (x.layout, " depth %d" % x.D if x.layout == "cbt" else "", x.G)
                                     for x in g.models()),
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
    if any(x.layout == "packed" for x in g.models()):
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
