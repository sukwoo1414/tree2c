"""Tree layouts: how the trees of a model are stored and walked (docs/DESIGN.md section 3).

One class per layout (LAYOUTS), used by the engine through the members of Layout. A layout supplies the constant arrays, the code that reads the
slots (docs/IR.md section 2 step 2) and the code that walks trees and adds their leaves (steps 3 to 5). Input conversion, accumulator, margin and
output are the same for all layouts (engine._Gen).
New layout: subclass Layout, add it to LAYOUTS.
"""
import math

from . import ir as I
from .ctext import FMAX, SIZE, UINT_SIZE, braced, f64, lit, uint, wrap

SIZE_RATIO = 4                                        # layout auto: cbt and packed up to this multiple of the flat data size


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


class Layout:
    """Base class: interface and the code for reading slots. g: engine._Gen."""
    name = None                                       # value of the layout argument
    aligned = False                                   # uses the <NAME>_ALIGNED macro
    zero_slot = False                                 # needs a slot that is always 0 after the slot copies

    def __init__(self, g):
        self.g, self.m, self.P, self.fn, self.IN, self.A = g, g.m, g.P, g.fn, g.IN, g.A
        self.rows = self.m["slots"]                   # slots in the order the slot loop reads them
        self.blocked = self.plan()                    # reason the layout is unusable for this model, None if usable

    def plan(self):
        """Computes what size() and the code need. Returns the reason the layout is unusable (None if usable)."""

    def size(self):
        """Bytes of node data (auto rule)."""
        raise NotImplementedError

    def preferred(self, flat_size):
        """Auto rule: whether to use this layout (usable) for a model with flat_size bytes of flat data."""
        return self.size() <= SIZE_RATIO * flat_size

    def describe(self):
        """Text for the header comment."""
        return self.name

    def arrays(self):
        """Constant arrays of the trees (list of C lines)."""
        raise NotImplementedError

    def funcs(self):
        """C functions and macros used by read() and block() (list of C lines)."""
        return []

    def block(self, G, base):
        """C statements that walk trees base ... base + G - 1 (base: C expression) together and add their leaves in tree order."""
        raise NotImplementedError

    # -- slots
    @property
    def in_order(self):
        """Whether row i reads input i."""
        return all(s["in"] == i for i, s in enumerate(self.rows))

    @property
    def has_nan_if(self):
        """Whether any row has a nan_if range."""
        return any("nan_if" in s for s in self.rows)

    def row_arrays(self):
        """Constant arrays of the slot loop: input of each row, nan_if bounds."""
        o = []
        if not self.in_order:
            o += self.g.arr(uint(max(x["in"] for x in self.rows)), "SI", [x["in"] for x in self.rows])
        if self.has_nan_if:                           # row without nan_if: [inf, -inf], holds no value
            lo, hi = zip(*(x.get("nan_if", (math.inf, -math.inf)) for x in self.rows))
            o += self.g.arr("double", "NL", lo, f64) + self.g.arr("double", "NH", hi, f64)
        return o

    def row_note(self):
        """Comment on the loop over the rows."""
        note = ([] if self.in_order else ["row i reads input SI[i]"]) + (["missing if in [NL[i], NH[i]]"] if self.has_nan_if else [])
        return "   /* %s */" % "; ".join(note) if note else ""

    def row_value(self, i="i"):
        """C lines: value v of row i, isn = missing."""
        P, v = self.P, "xs[%s]" % i if self.in_order else "xs[%s_SI[%s]]" % (self.P, i)
        if self.has_nan_if:
            v = "((double)%s >= %s_NL[%s] && (double)%s <= %s_NH[%s]) ? (%s)NAN : %s" % (v, P, i, v, P, i, self.IN, v)
        return ["    const %s v = %s;" % (self.IN, v), "    const int isn = v != v;"]

    def clamped(self):
        """(C lines, name) of the value to compare: v, or w = v with infinite values mapped to +-MAX if the thresholds of this model need it
        (engine.inf_mode)."""
        if "clamp" not in self.g.inf:
            return [], "v"
        mx, w = lit(FMAX[self.g.in_t], self.g.in_t), "v"
        if self.g.inf[1] == "clamp":
            w = "(v < -%s ? -%s : %s)" % (mx, mx, w)
        if self.g.inf[0] == "clamp":
            w = "(v > %s ? %s : %s)" % (mx, mx, w)
        return ["    const %s w = %s;" % (self.IN, w)], "w"

    def read(self):
        """C statements for step 2: two missing copies per slot (xx[s] = left if missing, xx[ns + s] = right if missing), original value sv for
        categories."""
        IN, ns, has_cat = self.IN, self.g.ns, self.g.has_cat
        zero = int(self.zero_slot or not ns)          # no slots: avoids an empty array
        clamp, w = self.clamped()
        return (["  %s xx[%d];" % (IN, 2 * ns + zero)] + (["  %s sv[%d];" % (IN, ns)] if has_cat else [])
                + ["  for (int i = 0; i < %d; i++) {%s" % (ns, self.row_note())] + self.row_value() + clamp
                + ["    xx[i] = isn ? -INFINITY : %s; xx[%d + i] = isn ? INFINITY : %s;%s" % (w, ns, w, " sv[i] = v;" if has_cat else ""),
                   "  }"]
                + (["  xx[%d] = 0;" % (2 * ns)] if zero else []))

    def node(self, t, j):
        """Numeric node j of tree t -> (index in xx, boundary). Nodes sending missing right read the second slot copy."""
        s = t["slot"][j]
        return (s if t["miss_left"][j] else self.g.ns + s), self.g.bound(t["test"][j])


class Cbt(Layout):
    """Complete binary trees: every tree padded to the same depth, one struct per tree."""
    name = "cbt"
    zero_slot = True                                  # read by padding nodes
    MAX_DEPTH = 12

    def plan(self):
        """Depth D and leaf values per leaf w."""
        g = self.g
        if g.nt == 0:
            return "no trees"
        if g.has_cat:
            return "has categorical nodes"
        if g.has_lin:
            return "has linear leaves"
        if g.has_sca and g.has_vec:
            return "mixes scalar-leaf and vector-leaf trees"
        self.D = max([1] + [I.tree_depth(t) for t in self.m["trees"]])
        if self.D > self.MAX_DEPTH:
            return "depth %d > %d" % (self.D, self.MAX_DEPTH)
        self.w = g.n if g.has_vec else 1

    def describe(self):
        """Name and depth."""
        return "cbt depth %d" % self.D

    def size(self):
        """Bytes of the tree structs, alignment padding inside and between structs included."""
        NI, NL = 2 ** self.D - 1, 2 ** self.D
        c, a = SIZE[self.g.in_t], SIZE[self.g.acc_t]
        up = lambda v, k: -(-v // k) * k              # round v up to a multiple of k
        one = up(c * NI, a) + a * NL * self.w + UINT_SIZE[uint(2 * self.g.ns)] * NI   # th, (padding), lv, fe
        return up(one, max(c, a)) * self.g.nt

    def arrays(self):
        """One struct {th, lv, fe} per tree."""
        g, P, D, w = self.g, self.P, self.D, self.w
        NI, NL = 2 ** D - 1, 2 ** D
        pad = 2 * g.ns                                # slot that is always 0
        o = ["typedef struct { %s th[%d]; %s lv[%d]; %s fe[%d]; } %s_TB;" % (self.IN, NI, self.A, NL * w, uint(pad), NI, P),
             "static const %s_TB %s_M[%d] = {" % (P, P, g.nt)]
        for t in self.m["trees"]:
            th, lv, fe = [math.inf] * NI, [0.0] * (NL * w), [pad] * NI

            def fill(node, j, d):
                if node < 0:                          # leaf: fill down to depth D with the same value (padding nodes always go left)
                    if d == D:
                        v = t["leaf"][-1 - node]
                        lv[(j - NI) * w:(j - NI + 1) * w] = v if isinstance(v, list) else [v]
                    else:
                        fill(node, 2 * j + 1, d + 1)
                        fill(node, 2 * j + 2, d + 1)
                    return
                fe[j], th[j] = self.node(t, node)
                fill(t["left"][node], 2 * j + 1, d + 1)
                fill(t["right"][node], 2 * j + 2, d + 1)
            fill(0 if t["slot"] else -1, 0, 0)
            o += wrap(braced([[lit(v, g.in_t) for v in th], [lit(v, g.acc_t) for v in lv], map(str, fe)]))
        o.append("};")
        if g.need_out:
            o += g.arr(uint(g.n), "OUT", [t["out"] for t in self.m["trees"]])
        return o

    def funcs(self):
        """Step macro: node j of tree t -> child, 2j + 1 (left) or 2j + 2 (right if value >= boundary). Same value in both forms."""
        return ["/* one level down, in the form each compiler turns into the shorter branch-free code */",
                "#if defined(__clang__)",
                "#define %s_STEP(j, t) j = 2u * j + 2u - (unsigned)!(xx[t->fe[j]] >= t->th[j])" % self.P,
                "#else",
                "#define %s_STEP(j, t) j = 2u * j + 1u + (xx[t->fe[j]] >= t->th[j])" % self.P,
                "#endif"]

    def block(self, G, base):
        """Trees descend D times together, unrolled."""
        P, n, D = self.P, self.g.n, self.D
        b = ["const %s_TB %s;" % (P, ", ".join("*t%d = %s_M + %s + %d" % (i, P, base, i) for i in range(G))),
             "unsigned %s;" % ", ".join("j%d = 0" % i for i in range(G))]
        for _ in range(D):                            # also the first step (j = 0): gcc turns the simplified j = 1u + (...) into a branch
            b += ["%s_STEP(j%d, t%d);" % (P, i, i) for i in range(G)]
        for i in range(G):
            li, tx = "j%d - %du" % (i, 2 ** D - 1), "%s + %d" % (base, i)
            if self.g.has_vec:
                b.append("for (int q = 0; q < %d; q++) acc[q] = acc[q] + t%d->lv[(%s) * %du + (unsigned)q];" % (n, i, li, n))
            else:
                b.append(self.g.add_scalar(tx, "t%d->lv[%s]" % (i, li)))
            b += self.g.stop_check(tx)
        return b


class LeafArray(Layout):
    """Base of the layouts that store the leaves of all trees one after the other in LV."""

    def width(self, t):
        """Values per leaf of tree t."""
        return 1 if "out" in t else self.g.n

    def leaf_bytes(self):
        """Bytes of LV."""
        return SIZE[self.g.acc_t] * sum(len(t["leaf"]) * self.width(t) for t in self.m["trees"])

    def leaf_arrays(self, order=None):
        """OUT, VEC, LV and the linear leaves LIN* (list of C lines). order: leaf numbers per tree in output order (None = IR order).
        LIN* use LV positions (LINN = -1 for non-linear leaves)."""
        g, trees, o = self.g, self.m["trees"], []
        order = order or [range(len(t["leaf"])) for t in trees]
        if g.need_out:
            o += g.arr("int32_t", "OUT", [t.get("out", 0) for t in trees])
        if g.has_sca and g.has_vec:                   # marks vector-leaf trees (OUT stays >= 0: avoids negative subscript warnings)
            o += g.arr("uint8_t", "VEC", [int("out" not in t) for t in trees])
        lv = [x for t, ls in zip(trees, order) for v in (t["leaf"][k] for k in ls) for x in (v if isinstance(v, list) else [v])]
        o += g.arr(self.A, "LV", lv, lambda v: lit(v, g.acc_t))
        if g.has_lin:
            c, s, n, ins, ws = [], [], [], [], []
            for t, ls in zip(trees, order):
                for lin in [t["lin"][k] for k in ls] if "lin" in t else [None] * (len(t["leaf"]) * self.width(t)):
                    c0, i0, w0 = lin or (0.0, [], [])
                    c.append(c0)
                    s.append(len(ins) if lin else 0)
                    n.append(len(i0) if lin else -1)
                    ins += i0
                    ws += w0
            o += (g.arr("double", "LINC", c, f64) + g.arr("int32_t", "LINS", s) + g.arr("int32_t", "LINN", n)
                  + g.arr("uint32_t", "LINI", ins) + g.arr("double", "LINW", ws, f64))
        return o

    def add_leaf(self, tx, l, scalar=None):
        """C statements adding the leaf of tree tx at LV position l (C expressions). scalar: C expression of the value, if not LV[l]."""
        g, P, A = self.g, self.P, self.A
        if g.has_lin:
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
                   "      %s double p = %s_LINW[b0 + j] * xv;   /* rounded product: no FMA contraction */" % (g.RND, P),
                   "      ls = ls + p;",
                   "    }",
                   "    if (j == %s_LINN[l]) v = (%s)ls;" % (P, A),
                   "  }",
                   "  " + g.add_scalar(tx, "v"),
                   "}"]
        else:
            sca = [g.add_scalar(tx, scalar or "%s_LV[%s]" % (P, l))]
        vec = "for (int q = 0; q < %d; q++) acc[q] = acc[q] + %s_LV[%s + q];" % (g.n, P, l)
        if g.has_sca and g.has_vec:
            b = ["if (!%s_VEC[%s]) {" % (P, tx)] + ["  " + x for x in sca] + ["} else " + vec]
        elif g.has_sca:
            b = sca
        else:
            b = [vec]
        return b + g.stop_check(tx)


class Packed(LeafArray):
    """32-bit nodes that compare the rank of a slot value among the boundaries of that slot."""
    name = "packed"
    aligned = True
    MIN_TREES = 1.5                                   # auto: trees per threshold table (the tables are searched once per call)
    MAX_SET_BYTES = 1 << 22                           # limit of the category table size

    def plan(self):
        """Tables (plan_tables), then the nodes. Sets
          slot_bits = width of the slot field, words = node words of all trees, roots = first node per tree,
          leaves = IR leaf numbers per tree in node order, bases = leaves before each block of 256 nodes."""
        trees = self.m["trees"]
        if not any(t["slot"] for t in trees):
            return "no splits"
        if self.g.has_sca and self.g.has_vec:
            return "mixes scalar-leaf and vector-leaf trees"
        at = self.plan_tables()
        if self.set_bytes > self.MAX_SET_BYTES:
            return "category tables above %d bytes" % self.MAX_SET_BYTES
        self.slot_bits = (self.n_ranks - 1).bit_length()
        self.words, self.roots, self.leaves, self.bases, nl = [], [], [], [], 0   # nl: leaves so far
        for t in trees:
            pad = -len(self.words) % 16               # start the tree on a cache line (64 bytes) if this adds at most 1/8 to it
            pad = pad if 8 * pad <= 2 * len(t["slot"]) + 1 else 0
            self.roots.append(len(self.words) + pad)
            self.leaves.append([])
            order = [None] * pad + [0 if t["slot"] else -1]   # breadth-first, siblings adjacent (as in flat)
            for p, j in enumerate(order):             # (also visits items appended to order in the loop)
                if len(self.words) % 256 == 0:
                    self.bases.append(nl)
                if j is None:
                    self.words.append(255)            # unused
                    continue
                if j < 0:
                    self.words.append((nl & 255) << 8 | 255)
                    self.leaves[-1].append(-1 - j)
                    nl += 1
                    continue
                x, step = t["test"][j], len(order) - p
                slot, q = at[t["slot"][j], tuple(x) if isinstance(x, list) else self.g.bound(x), t["miss_left"][j]]
                if step >> (24 - self.slot_bits):
                    return "a tree is too large for 32-bit nodes"
                self.words.append(step << (8 + self.slot_bits) | slot << 8 | q)
                order += [t["left"][j], t["right"][j]]

    def plan_tables(self):
        """Threshold tables and category sets of all trees. Sets
          tables = [(slot, up to 255 ascending boundaries)], ntop = block ends per table (TT), sets = [(slot, largest category, [(set, missing left)])],
          rows = slots of the tables, then of the sets, set_bytes = size of the category table, n_ranks = length of the rank array r.
        r holds the ranks (left copies, right copies), then one 0/1 entry per category set.
        Returns {(slot, boundary or set, missing left): (index in r, q)}; the node goes right if r[index] > q."""
        num, cat = {}, {}                             # slot -> boundaries; slot -> category sets (dict: in order of first use)
        for t in self.m["trees"]:
            for s, x, ml in zip(t["slot"], t["test"], t["miss_left"]):
                if isinstance(x, list):
                    cat.setdefault(s, {})[tuple(x), ml] = None
                else:
                    num.setdefault(s, set()).add(self.g.bound(x))
        self.tables = [(s, b[k:k + 255]) for s in sorted(num) for b in [sorted(num[s])] for k in range(0, len(b), 255)]
        self.ntop = -(-max([len(b) // 16 for _, b in self.tables] + [0]) // 4) * 4   # multiple of 4: gcc -O2 vectorizes only without a remainder loop
        self.sets = [(s, max([x[-1] for x, _ in cat[s] if x] + [0]), list(cat[s])) for s in sorted(cat)]
        self.rows = [self.m["slots"][x[0]] for x in self.tables + self.sets]
        self.set_bytes = sum((mx + 3) * len(keys) for _, mx, keys in self.sets)
        ntab, at = len(self.tables), {}
        for k, (s, b) in enumerate(self.tables):
            for q, v in enumerate(b):
                at[s, v, 1], at[s, v, 0] = (k, q), (ntab + k, q)
        n = 2 * ntab
        for s, _, keys in self.sets:
            at.update({(s, *key): (n + i, 0) for i, key in enumerate(keys)})
            n += len(keys)
        self.n_ranks = max(n, 256)                    # a leaf holds the low 8 bits of its number in the slot field: also a valid index
        return at

    def size(self):
        """Bytes of nodes, roots, leaves and tables; small index tables and linear leaves not included."""
        tb = sum(len(b) // 16 + 1 for _, b in self.tables) * 16 * SIZE[self.g.in_t]
        return 4 * len(self.words) + 4 * self.g.nt + self.leaf_bytes() + tb + self.set_bytes

    def preferred(self, flat_size):
        """Auto rule: enough trees per table, then size."""
        return self.g.nt >= self.MIN_TREES * len(self.tables) and super().preferred(flat_size)

    def arrays(self):
        """Threshold tables, category tables, nodes, leaves."""
        arr, o, off, tb, top = self.g.arr, [], [], [], []
        for _, b in self.tables:                      # blocks of 16, padded with +inf; top: last of each full block
            off.append(len(tb))
            tb += b + [math.inf] * (16 - len(b) % 16)
            top += b[15::16] + [math.inf] * (self.ntop - len(b) // 16)
        num = lambda v: lit(v, self.g.in_t)
        if self.tables:
            o += arr(self.IN, "TB", tb, num) + arr("uint32_t", "TO", off) + arr("uint8_t", "TN", [len(b) for _, b in self.tables])
            if self.ntop:
                o += arr(self.IN, "TT", top, num)
        if self.sets:
            ct, co = [], []
            for _, mx, keys in self.sets:             # one line of 0/1 (1 = right) per category 0..mx, for other values, for missing
                co.append(len(ct))
                ks = [(frozenset(x), ml) for x, ml in keys]
                ct += [int(c not in x) for c in range(mx + 2) for x, _ in ks] + [int(not ml) for _, ml in ks]
            o += (arr("uint8_t", "CT", ct) + arr("uint32_t", "CO", co) + arr("uint32_t", "CM", [mx + 1 for _, mx, _ in self.sets])
                  + arr("uint32_t", "CN", [len(k) for _, _, k in self.sets]))
        o += ["%s_ALIGNED" % self.g.root.upper()]     # applies to N
        return (o + arr("uint32_t", "N", self.words, lambda v: "%du" % v) + arr("uint32_t", "ROOT", self.roots)
                + arr("uint32_t", "LB", self.bases) + self.leaf_arrays(self.leaves))

    def funcs(self):
        """Node i (a leaf) -> leaf number. LB = leaves before each block of 256 nodes; at most 255 more precede i in its block."""
        P = self.P
        return ["static inline int32_t %s_leaf(uint32_t i) {   /* number of leaf node i */" % self.fn,
                "  const uint32_t b = %s_LB[i >> 8];" % P,
                "  return (int32_t)(b + (uint8_t)((%s_N[i] >> 8) - b));" % P,
                "}"]

    def read(self):
        """C statements for step 2: r[k] = number of boundaries of table k that are <= the value (missing: r[k] = 0, r[tables + k] = all), then one
        0/1 entry per category set (1 = right). Table search: count in the block ends TT, then in the block of 16 (its last element adds 0 unless
        the value is +inf: 16 comparisons vectorize without a remainder)."""
        P, ntab = self.P, len(self.tables)
        o = ["  uint8_t r[%d] = {0};" % self.n_ranks]
        if ntab:
            clamp, w = self.clamped()
            o += (["  for (int i = 0; i < %d; i++) {%s" % (ntab, self.row_note())] + self.row_value() + clamp
                  + ["    const uint32_t m = %s_TN[i];" % P, "    uint32_t h = 0, k = 0;"])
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
            o += ["  uint8_t *rc = r + %d;" % (2 * ntab),
                  "  for (int i = 0; i < %d; i++) {   /* line c of the category table: category, or CM[i] = other, CM[i] + 1 = missing */" % len(self.sets)]
            o += self.row_value("%d + i" % ntab if ntab else "i")
            o += ["    uint32_t c = %s_CM[i];" % P,
                  "    if (isn) c++;",
                  "    else if (v %s && v < (%s)c) {" % ("> -1" if ci == "trunc" else ">= 0", self.IN)]
            if ci is None:                            # integers only
                o += ["      const uint32_t u = (uint32_t)v;", "      if ((%s)u == v) c = u;" % self.IN]
            else:
                o.append("      c = (uint32_t)v;")
            o += ["    }",
                  "    const uint8_t *s = %s_CT + %s_CO[i] + c * %s_CN[i];" % (P, P, P),
                  "    for (uint32_t j = 0; j < %s_CN[i]; j++) *rc++ = s[j];" % P,
                  "  }"]
        return o

    def block(self, G, base):
        """Trees descend one level at a time in turn. A node word holds, from the top bits: distance to the left child, rank slot, rank; right if
        r[slot] > rank. A leaf has distance 0 and rank 255 (stays), slot field = low 8 bits of its number (funcs)."""
        P, S = self.P, 8 + self.slot_bits
        slot = "(uint8_t)(n >> 8)" if self.slot_bits == 8 else "(n >> 8) & %du" % ((1 << self.slot_bits) - 1)   # uint8_t casts: gcc then uses byte instructions

        def level(test):
            return ["n = %s_N[i%d];%s i%d += (n >> %d) + (uint32_t)((uint8_t)n < r[%s]);" % (P, k, " a &= n;" if test else "", k, S, slot)
                    for k in range(G)]
        b = ["uint32_t n, a, %s;" % ", ".join("i%d = %s_ROOT[%s + %d]" % (k, P, base, k) for k in range(G))]
        b += 2 * level(False) + ["do {"] + ["  " + s for s in level(False) + ["a = 255u;"] + level(True)]
        b.append("} while ((uint8_t)a != 255u);   /* until every tree is at a leaf */")
        for k in range(G):
            b += self.add_leaf("%s + %d" % (base, k), "%s_leaf(i%d)" % (self.fn, k) + (" * %d" % self.g.n if self.g.has_vec else ""))
        return b


class Flat(LeafArray):
    """Compact node arrays without padding. Accepts every IR."""
    name = "flat"

    def plan(self):
        """Category sets, and whether leaf values are stored in TH at the leaf position."""
        g = self.g
        self.leaf_in_th = not g.has_vec and not g.has_lin and g.in_t == g.acc_t
        self.sets = [_cat_set(x) for t in self.m["trees"] for x in t["test"] if isinstance(x, list)]   # (CN, CW words)

    def size(self):
        """Bytes of nodes, roots, leaves and category sets; linear leaves not included."""
        ni = sum(len(t["slot"]) for t in self.m["trees"])   # internal nodes
        nn, nlv = 2 * ni + self.g.nt, 0 if self.leaf_in_th else self.leaf_bytes()
        lc = 2 if nn < 32768 and nlv <= 32768 * SIZE[self.g.acc_t] else 4
        cat = 4 * nn + sum(9 + 4 * len(w) for _, w in self.sets) if self.sets else 0
        return (SIZE[self.g.in_t] + lc + UINT_SIZE[uint(2 * self.g.ns)]) * nn + 4 * self.g.nt + nlv + cat

    def arrays(self):
        """Nodes, leaves, linear leaves and category sets of all trees, concatenated."""
        g, arr = self.g, self.g.arr
        th, lc, fe, kd, roots = [], [], [], [], []
        cat_off, cat_n, cat_ml, cat_w = [], [], [], []   # category set k: bitset (CN = word count >= 0) or sorted list (CN = -length) in CW[CO[k]...]
        first = 0                                     # position in LV of the first leaf of the tree
        for t in self.m["trees"]:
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
                        lc[p] = -1 - (first + li * self.width(t))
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
                    fe[p], th[p] = self.node(t, j)
            first += len(t["leaf"]) * self.width(t)
        o = arr(self.IN, "TH", th, lambda v: lit(v, g.in_t))
        o += arr("int16_t" if -32768 <= min(lc + [0]) and max(lc + [0]) < 32768 else "int32_t", "LC", lc)
        o += arr(uint(2 * g.ns), "FE", fe) + arr("int32_t", "ROOT", roots)
        if g.has_cat:
            o += (arr("int32_t", "KD", kd) + arr("uint32_t", "CO", cat_off) + arr("int32_t", "CN", cat_n)
                  + arr("uint8_t", "CML", cat_ml) + arr("uint32_t", "CW", cat_w))
        if not self.leaf_in_th:
            o += self.leaf_arrays()
        elif g.need_out:
            o += arr("int32_t", "OUT", [t["out"] for t in self.m["trees"]])
        return o

    def funcs(self):
        """Categorical models: v (not NaN) -> category c (cat_int, docs/IR.md section 2 step 3) -> whether c is in set k; whether node i goes right."""
        if not self.g.has_cat:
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
        if any(cn < 0 for cn, _ in self.sets):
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

    def block(self, G, base):
        """Trees descend one level at a time in turn, a tree at a leaf stays there."""
        P, fn = self.P, self.fn
        if self.g.has_cat:
            right = lambda i: "%s_right(%s, xx, sv)" % (fn, i)
        else:
            right = lambda i: "(xx[%s_FE[%s]] >= %s_TH[%s])" % (P, i, P, i)

        ii, cc = ["i%d" % k for k in range(G)], ["c%d" % k for k in range(G)]
        b = ["int32_t %s;" % ", ".join("%s = %s_ROOT[%s + %d]" % (ii[k], P, base, k) for k in range(G)),
             "int32_t %s;" % ", ".join(cc),
             "for (;;) {"]
        b += ["  %s = %s_LC[%s];" % (cc[k], P, ii[k]) for k in range(G)]
        b.append("  if ((%s) < 0) break;   /* every tree is at a leaf */" % " & ".join(cc))
        b += ["  %s = %s < 0 ? %s : %s + %s;" % (ii[k], cc[k], ii[k], cc[k], right(ii[k])) for k in range(G)]
        b.append("}")
        for k in range(G):
            b += self.add_leaf("%s + %d" % (base, k), "(-1 - %s)" % cc[k], "%s_TH[%s]" % (P, ii[k]) if self.leaf_in_th else None)
        return b


LAYOUTS = {c.name: c for c in (Cbt, Packed, Flat)}    # auto: first usable and preferred one, Flat if none


def choose(g, name="auto"):
    """Layout object for model g and the layout argument ("auto" or a key of LAYOUTS). ValueError if the requested layout is unusable."""
    if name != "auto":
        if name not in LAYOUTS:
            raise ValueError("layout must be auto, %s: %r" % (", ".join(LAYOUTS), name))
        lay = LAYOUTS[name](g)
        if lay.blocked:
            raise ValueError("cannot use %s layout: %s" % (name, lay.blocked))
        return lay
    flat = Flat(g)
    size = flat.size()
    for cls in LAYOUTS.values():
        if cls is not Flat:
            lay = cls(g)
            if not lay.blocked and lay.preferred(size):
                return lay
    return flat
