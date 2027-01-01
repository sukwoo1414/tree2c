"""Tree layouts: how the trees of a model are stored and walked (docs/DESIGN.md section 3).

One class per layout (LAYOUTS), used by the engine through the members of Layout. A layout supplies the constant arrays, the code that reads the
slots (docs/IR.md section 2 step 2) and the code that walks trees and adds their leaves (steps 3 to 5). Input conversion, accumulator, margin and
output are the same for all layouts (engine._Gen).
New layout: subclass Layout, add it to LAYOUTS.
"""
import functools
import heapq
import math

import numpy as np

from . import ir as I
from .ctext import KEY_TYPE, SIZE, UINT_SIZE, bits, braced, f64, key, lit, uint, unsigned, wrap


@functools.lru_cache(maxsize=1 << 16)
def _boundary(op, t, ct):
    """Threshold t of a numeric node as a value of type ct with the same result for every x of ct: for x < t the smallest value >= t, for x <= t the
    largest value <= t (t itself if ct holds it)."""
    with np.errstate(over="ignore"):
        b = I.DT[ct](t)
    if float(b) < t if op == "<" else float(b) > t:
        b = np.nextafter(b, I.DT[ct](math.inf if op == "<" else -math.inf))
    return float(b) + 0.0                             # no -0.0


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


def _node_order(t, start, line):
    """Nodes of tree t in memory order (internal j, leaf ~l): the root, then pairs of siblings after their parent. A cache line of `line` nodes is
    filled with pairs from one subtree, children with more leaves first; the next line continues below its node with most leaves. A path crosses
    few lines, often neighbors. start: position of the root."""
    kids = lambda j: (t["left"][j], t["right"][j])
    root = 0 if t["slot"] else -1
    todo, leaves = [root], {}                         # leaves below each node
    for j in todo:                                    # (also visits items appended in the loop)
        if j >= 0:
            todo += kids(j)
    for j in reversed(todo):
        leaves[j] = 1 if j < 0 else sum(leaves[k] for k in kids(j))
    order, waiting = [root], [root] if root >= 0 else []   # waiting: nodes whose children are not placed yet
    while waiting:
        heap = [(0, waiting.pop())]
        while heap:
            order += kids(heapq.heappop(heap)[1])
            for k in order[-2:]:
                if k >= 0:
                    heapq.heappush(heap, (-leaves[k], k))
            if (start + len(order)) % line < 2:       # line full
                waiting += [k for _, k in sorted(heap, reverse=True)]
                break
    return order


class Layout:
    """Base class: interface and the code for reading slots. g: engine._Gen."""
    name = None                                       # value of the layout argument
    aligned = prefetch = False                        # uses the <NAME>_ALIGNED, <NAME>_PREFETCH macro

    def __init__(self, g):
        self.g, self.m, self.P, self.fn, self.IN, self.A, self.K = g, g.m, g.P, g.fn, g.IN, g.A, KEY_TYPE[g.in_t]
        self.rows = self.m["slots"]                   # slots in the order the slot loop reads them
        self.blocked = self.plan()                    # reason the layout is unusable for this model, None if usable

    def plan(self):
        """Computes what size() and the code need. Returns the reason the layout is unusable (None if usable)."""

    def size(self):
        """Bytes of node data (auto rule)."""
        raise NotImplementedError

    def preferred(self, flat_size):
        """Auto rule: whether this layout (usable) is a candidate for a model with flat_size bytes of flat data."""
        raise NotImplementedError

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
        """C statements that walk trees base ... base + G - 1 (base: C expression) together, then per tree in order: add its leaf (scalar:
        _Gen.add_scalar; vector: to acc[0 ... n - 1]) and append _Gen.stop_check."""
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
        """C line (in a list): value v of row i (missing: NaN)."""
        P, v = self.P, "xs[%s]" % i if self.in_order else "xs[%s_SI[%s]]" % (self.P, i)
        if self.has_nan_if:
            v = "((double)%s >= %s_NL[%s] && (double)%s <= %s_NH[%s]) ? (%s)NAN : %s" % (v, P, i, v, P, i, self.IN, v)
        return ["    const %s v = %s;" % (self.IN, v)]

    def key_func(self):
        """Function <fn>_key: ctext.key in C. The comparison of keys gives the same result as the comparison of the values."""
        K, t = self.K, self.g.in_t
        return ["static inline %s %s_key(%s v) {   /* a < b <=> key(a) < key(b) */" % (K, self.fn, self.IN),
                "  %s b;" % K,
                "  v += 0;   /* -0 -> +0 */",
                "  memcpy(&b, &v, sizeof b);",
                "  return b ^ ((0u - (b >> %d)) | %s);" % (8 * SIZE[t] - 1, unsigned(1 << (8 * SIZE[t] - 1), t)),
                "}"]

    def read(self):
        """C statements for step 2: two keys per slot, xk[s] (0 if missing: left at every node) and xk[ns + s] (all ones if missing: right at
        every node), xk[2 ns] = 0 (always left), original value sv for categories
        (2 ns + 1 entries: every slot index is in bounds)."""
        K, ns, has_cat = self.K, self.g.ns, self.g.has_cat
        return (["  %s xk[%d];" % (K, 2 * ns + 1)] + (["  %s sv[%d] = {0};" % (self.IN, 2 * ns + 1)] if has_cat else [])
                + ["  for (int i = 0; i < %d; i++) {%s" % (ns, self.row_note())] + self.row_value()
                + ["    const %s k = %s_key(v), miss = (%s)0 - (%s)(v != v);   /* missing: all ones */" % (K, self.fn, K, K),
                   "    xk[i] = k & ~miss; xk[%d + i] = k | miss;%s" % (ns, " sv[i] = v;" if has_cat else ""),
                   "  }",
                   "  xk[%d] = 0;" % (2 * ns)])

    def bound(self, x):
        """Boundary of threshold x in the comparison type."""
        return _boundary(self.m["test_op"], x, self.g.in_t)

    def node(self, t, j):
        """Numeric node j of tree t -> (index in xk, TH = largest key that goes left). Nodes sending missing right read the second copy."""
        s = t["slot"][j]
        return (s if t["miss_left"][j] else self.g.ns + s), key(self.bound(t["test"][j]), self.g.in_t) - (self.m["test_op"] == "<")


class Cbt(Layout):
    """Complete binary trees: every tree padded to the same depth, one struct per tree, nodes numbered from 1."""
    name = "cbt"
    aligned = prefetch = True
    MAX_RATIO = 2                                     # auto: largest size as a multiple of the flat data
    MAX_DEPTH = 12
    L1_WAY = 4096                                     # addresses this far apart share an L1 cache set; structs from this size on get one more cache line

    def plan(self):
        """Depth D, leaf values per leaf w, type and length of the slot array fe, tree_bytes = size of one struct."""
        g = self.g
        if g.nt == 0:
            return "no trees"
        if g.has_cat:
            return "has categorical nodes"
        if g.has_lin:
            return "has linear leaves"
        if g.has_sca and g.has_vec:
            return "mixes scalar-leaf and vector-leaf trees"
        self.D = max(I.tree_depth(t) for t in self.m["trees"])
        if self.D > self.MAX_DEPTH:
            return "depth %d > %d" % (self.D, self.MAX_DEPTH)
        self.w = g.n if g.has_vec else 1
        N, c, a, self.fe_t = 2 ** self.D, SIZE[g.in_t], SIZE[g.acc_t], uint(2 * g.ns)
        up = lambda v, k: -(-v // k) * k              # round v up to a multiple of k
        size = lambda: up(up(c * N, a) + a * N * self.w + UINT_SIZE[self.fe_t] * self.fe_n, max(c, a))   # th, (padding), lv, fe, (padding)
        self.fe_n = N
        if size() >= self.L1_WAY:                     # sizes are close to multiples of 4096 at high depth: the same node of all trees would share one cache set
            self.fe_n += 64 // UINT_SIZE[self.fe_t]
        self.tree_bytes = size()

    def describe(self):
        """Name and depth."""
        return "cbt depth %d" % self.D

    def size(self):
        """Bytes of the tree structs."""
        return self.tree_bytes * self.g.nt

    def preferred(self, flat_size):
        """Auto rule: little padding."""
        return self.size() <= self.MAX_RATIO * flat_size

    def arrays(self):
        """One struct {th, lv, fe} per tree. Children of node j: 2j, 2j + 1. Leaf k: node 2^D + k."""
        g, P, D, w, N = self.g, self.P, self.D, self.w, 2 ** self.D
        o = ["typedef struct { %s th[%d]; %s lv[%d]; %s fe[%d]; } %s_TB;" % (self.K, N, self.A, N * w, self.fe_t, self.fe_n, P),
             "%s_ALIGNED" % g.root.upper(),
             "static const %s_TB %s_M[%d] = {" % (P, P, g.nt)]
        for t in self.m["trees"]:
            th, lv, fe = [0] * N, [0.0] * (N * w), [2 * g.ns] * N   # padding nodes: always left

            def fill(node, j, d):                     # node: IR number; padding below a leaf goes left: only the leftmost position gets the value
                if d == D:
                    v = t["leaf"][-1 - node]
                    lv[(j - N) * w:(j - N + 1) * w] = v if isinstance(v, list) else [v]
                elif node < 0:
                    fill(node, 2 * j, d + 1)
                else:
                    fe[j], th[j] = self.node(t, node)
                    fill(t["left"][node], 2 * j, d + 1)
                    fill(t["right"][node], 2 * j + 1, d + 1)
            fill(0 if t["slot"] else -1, 1, 0)
            o += wrap(braced([[unsigned(v, g.in_t) for v in th], [lit(v, g.acc_t) for v in lv], map(str, fe)]))
        return o + ["};"]

    def funcs(self):
        """Key function; step macro: node j of tree t -> child, 2j (left) or 2j + 1 (right). Same value in both forms."""
        return self.key_func() + [
            "/* one level down, in the form each compiler turns into the shorter branch-free code */",
            "#if defined(__clang__)",
            "#define %s_STEP(j, t) j = 2u * j + ((t)->th[j] < xk[(t)->fe[j]])" % self.P,
            "#else",
            "#define %s_STEP(j, t) j = 2u * j + 1u - !((t)->th[j] < xk[(t)->fe[j]])" % self.P,
            "#endif"]

    def block(self, G, base):
        """Trees descend D times together, unrolled. Prefetch: k levels below node j its 2^k descendants fill one cache line of th or lv, and the
        tree will read one of them. From the second level on: the line of the root is the same in every call."""
        P, n, D, N = self.P, self.g.n, self.D, 2 ** self.D
        kt, kl = ((64 // SIZE[t]).bit_length() - 1 for t in (self.g.in_t, self.g.acc_t))
        b = ["const %s_TB *b = %s_M + %s;" % (P, P, base),
             "unsigned %s;" % ", ".join("j%d = 1" % i for i in range(G))]
        lv = -(-SIZE[self.g.in_t] * N // SIZE[self.g.acc_t]) * SIZE[self.g.acc_t]   # offset of lv in the struct (th: 0)
        for d in range(D):                            # (byte addresses in these forms: gcc then needs no extra base register per tree)
            ahead = ["(const char *)(b + {0}) + 64u * j{0}"] if 1 <= d < D - kt else []
            if 1 <= d == D - kl and not self.g.has_vec:
                ahead.append("(const void *)((uintptr_t)(b + {0}) + 64u * j{0} + (uintptr_t)%d - %du)" % (lv, 64 * 2 ** d))
            for i in range(G):
                b += ["%s_PREFETCH(%s);" % (self.g.root.upper(), x.format(i)) for x in ahead] + ["%s_STEP(j%d, b + %d);" % (P, i, i)]
        if not D:
            b.append("(void)xk;")
        for i in range(G):
            tx = "%s + %d" % (base, i)
            if self.g.has_vec:
                b.append("for (int q = 0; q < %d; q++) acc[q] = acc[q] + b[%d].lv[(j%d - %du) * %du + (unsigned)q];" % (n, i, i, N, n))
            else:
                b.append(self.g.add_scalar(tx, "b[%d].lv[j%d - %du]" % (i, i, N)))
            b += self.g.stop_check(tx)
        return b


class LeafArray(Layout):
    """Base of the layouts with one array of nodes for all trees; leaves one after the other in LV."""

    def place(self, line):
        """Nodes of all trees in memory order, `line` nodes per cache line: yields (tree, j, d) with j = IR node (leaf ~l), d = distance to the left
        child (0 at a leaf). Sets roots = first node per tree, leaves = IR leaf numbers per tree in node order."""
        self.roots, self.leaves, n = [], [], 0        # n: nodes so far
        for t in self.m["trees"]:
            order = _node_order(t, n, line)
            pos = {j: p for p, j in enumerate(order)}
            self.roots.append(n)
            self.leaves.append([-1 - j for j in order if j < 0])
            n += len(order)
            for j in order:
                yield t, j, pos[t["left"][j]] - pos[j] if j >= 0 else 0

    def width(self, t):
        """Values per leaf of tree t."""
        return 1 if "out" in t else self.g.n

    def leaf_bytes(self):
        """Bytes of LV."""
        return SIZE[self.g.acc_t] * sum(len(t["leaf"]) * self.width(t) for t in self.m["trees"])

    def leaf_arrays(self):
        """VEC, LV and the linear leaves LIN* (list of C lines), leaves in node order.
        LIN* use LV positions (LINN = -1 for non-linear leaves)."""
        g, trees, o = self.g, self.m["trees"], []
        if g.has_sca and g.has_vec:                   # marks vector-leaf trees
            o += g.arr("uint8_t", "VEC", [int("out" not in t) for t in trees])
        lv = [x for t, ls in zip(trees, self.leaves) for v in (t["leaf"][k] for k in ls) for x in (v if isinstance(v, list) else [v])]
        o += g.arr(self.A, "LV", lv, lambda v: lit(v, g.acc_t))
        if g.has_lin:
            c, s, n, ins, ws = [], [], [], [], []
            for t, ls in zip(trees, self.leaves):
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
                   "  const uint32_t l = %s;" % l,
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
        vec = "for (int q = 0; q < %d; q++) acc[q] = acc[q] + %s_LV[%s + (uint32_t)q];" % (g.n, P, l)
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
    MAX_RATIO = 4                                     # auto, categorical models: largest size as a multiple of the flat data
    L2 = 512 << 10                                    # auto, other models: typical size of the L2 cache in bytes
    MIN_TREES = 1.5                                   # auto, other models: trees per threshold table (the tables are searched once per call)
    MAX_SET_BYTES = 1 << 22                           # limit of the category table size
    MAX_RANKS = 1 << 16                               # limit of the rank array (on the stack)

    def plan(self):
        """Tables (plan_tables), then the nodes. Sets
          slot_bits = width of the slot field, words = node words of all trees, bases = leaves before each block of 256 nodes."""
        if not any(t["slot"] for t in self.m["trees"]):
            return "no splits"
        if self.g.has_sca and self.g.has_vec:
            return "mixes scalar-leaf and vector-leaf trees"
        at = self.plan_tables()
        if self.set_bytes > self.MAX_SET_BYTES:
            return "category tables above %d bytes" % self.MAX_SET_BYTES
        if self.n_ranks > self.MAX_RANKS:
            return "more than %d ranks" % self.MAX_RANKS
        self.slot_bits = (self.n_ranks - 1).bit_length()
        self.words, self.bases, nl = [], [], 0        # nl: leaves so far
        for t, j, d in self.place(16):
            if len(self.words) % 256 == 0:
                self.bases.append(nl)
            if j < 0:
                self.words.append((nl & 255) << 8 | 255)
                nl += 1
            else:
                if d >> (24 - self.slot_bits):
                    return "a tree is too large for 32-bit nodes"
                x = t["test"][j]
                slot, q = at[t["slot"][j], tuple(x) if isinstance(x, list) else self.bound(x), t["miss_left"][j]]
                self.words.append(d << (8 + self.slot_bits) | slot << 8 | q)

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
                    num.setdefault(s, set()).add(self.bound(x))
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
        """Auto rule: categorical nodes (one table lookup instead of set tests), or flat data above the L2 cache and enough trees per table."""
        if self.g.has_cat:
            return self.size() <= self.MAX_RATIO * flat_size
        return flat_size > self.L2 and self.g.nt >= self.MIN_TREES * len(self.tables)

    def arrays(self):
        """Threshold tables, category tables, nodes, leaves."""
        arr, o, off, tb, top = self.g.arr, [], [], [], []
        for _, b in self.tables:                      # blocks of 16, padded with +inf; top: last of each full block
            off.append(len(tb))
            tb += b + [math.inf] * (16 - len(b) % 16)
            top += b[15::16] + [math.inf] * (self.ntop - len(b) // 16)
        num = lambda v: lit(v, self.g.in_t)
        if self.tables:
            o += arr(self.IN, "TB", tb, num) + arr("uint32_t", "TO", off)
            if self.m["test_op"] == "<":
                o += arr("uint8_t", "TN", [len(b) for _, b in self.tables])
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
        return (o + arr("uint32_t", "N", self.words, lambda v: "%du" % v) + arr("uint32_t", "ROOT", self.roots)
                + arr("uint32_t", "LB", self.bases) + self.leaf_arrays())

    def funcs(self):
        """Node i (a leaf) -> leaf number. LB = leaves before each block of 256 nodes; at most 255 more precede i in its block."""
        P = self.P
        return ["static inline uint32_t %s_leaf(uint32_t i) {   /* number of leaf node i */" % self.fn,
                "  const uint32_t b = %s_LB[i >> 8];" % P,
                "  return b + (uint8_t)((%s_N[i] >> 8) - b);" % P,
                "}"]

    def read(self):
        """C statements for step 2: r[k] = number of boundaries of table k with the value on their right side (missing: r[k] = 0, r[tables + k] = 255),
        then one 0/1 entry per category set (1 = right). Table search in two loops: count in the block ends TT, then in the block of 16 (its last
        element adds 0 unless the value is +inf: 16 comparisons vectorize without a remainder)."""
        P, ntab = self.P, len(self.tables)
        o = ["  uint8_t r[%d] = {0};" % self.n_ranks]
        if ntab:
            lt = self.m["test_op"] == "<"
            op = ">=" if lt else ">"
            head = ["  for (int i = 0; i < %d; i++) {%s" % (ntab, self.row_note())] + self.row_value() + (["    const uint32_t m = %s_TN[i];" % P] if lt else [])
            if self.ntop:
                o += ["  uint32_t h[%d];   /* 16 x block number, in a loop of its own: the searches of several tables then overlap in the CPU */" % ntab] + head + [
                      "    const %s *e = %s_TT + i * %d;" % (self.IN, P, self.ntop),
                      "    uint32_t k = 0;",
                      "    for (int j = 0; j < %d; j++) k += (uint32_t)(v %s e[j]);" % (self.ntop, op)] + (
                      ["    if (k > m / 16u) k = m / 16u;   /* value +inf: padding counted */"] if lt else []) + ["    h[i] = 16u * k;", "  }"]
            o += head + [
                  "    const %s *b = %s_TB + %s_TO[i]%s;" % (self.IN, P, P, " + h[i]" if self.ntop else ""),
                  "    uint32_t k = %s;" % ("h[i]" if self.ntop else "0"),
                  "    for (int j = 0; j < 16; j++) k += (uint32_t)(v %s b[j]);" % op] + (["    if (k > m) k = m;"] if lt else []) + [
                  "    r[i] = (uint8_t)k; r[%d + i] = (uint8_t)(v != v ? 255u : k);   /* missing: no comparison holds, k = 0 */" % ntab,
                  "  }"]
        if self.sets:
            ci = self.m.get("cat_int")
            o += ["  uint8_t *rc = r + %d;" % (2 * ntab),
                  "  for (int i = 0; i < %d; i++) {   /* line c of the category table: category, or CM[i] = other, CM[i] + 1 = missing */" % len(self.sets)]
            o += self.row_value("%d + i" % ntab if ntab else "i")
            o += ["    uint32_t c = %s_CM[i];" % P,
                  "    if (v != v) c++;",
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

        def level(test):                              # two additions, sum of the distances: as in Flat.block
            return ["n = %s_N[i%d]; d = n >> %d;%s i%d += d; i%d += (uint32_t)((uint8_t)n < r[%s]);" % (P, k, S, " a += d;" if test else "", k, k, slot)
                    for k in range(G)]
        b = ["uint32_t n, d, a, %s;" % ", ".join("i%d = %s_ROOT[%s + %d]" % (k, P, base, k) for k in range(G))]
        b += 2 * level(False) + ["do {"] + ["  " + s for s in level(False) + ["a = 0;"] + level(True)] + ["} while (a);   /* until every tree is at a leaf */"]
        for k in range(G):
            b += self.add_leaf("%s + %d" % (base, k), "%s_leaf(i%d)" % (self.fn, k) + (" * %d" % self.g.n if self.g.has_vec else ""))
        return b


class Flat(LeafArray):
    """Compact node arrays without padding. Accepts every IR."""
    name = "flat"

    def plan(self):
        """Sets
          leaf_in_th = leaf values are stored in TH,
          nodes = [(distance to the left child, slot index, TH)] (leaf: distance 0, the always-left slot, so a tree at a leaf stays there),
          cats = {node: (categories, missing left)}, slot_bits = width of the slot field, words = node words, N_t = their type."""
        g = self.g
        self.leaf_in_th = not g.has_vec and not g.has_lin and g.in_t == g.acc_t
        self.nodes, self.cats, nl = [], {}, 0         # nl: LV values so far
        for t, j, d in self.place(64 // SIZE[g.in_t]):
            if j < 0:                                 # leaf: bits of the value, or position in LV
                slot, th = 2 * g.ns, bits(t["leaf"][-1 - j], g.in_t) if self.leaf_in_th else nl
                nl += self.width(t)
            elif isinstance(t["test"][j], list):
                slot, th = t["slot"][j], 0
                self.cats[len(self.nodes)] = t["test"][j], t["miss_left"][j]
            else:
                slot, th = self.node(t, j)
            self.nodes.append((d, slot, th))
        self.slot_bits = (2 * g.ns).bit_length()
        self.words = [d << self.slot_bits | s for d, s, _ in self.nodes]
        self.N_t = uint(max(self.words, default=0))
        self.sets = [_cat_set(x) for x, _ in self.cats.values()]   # (CN, CW words)

    def size(self):
        """Bytes of nodes, roots, leaves and category sets; linear leaves not included."""
        cat = 4 * len(self.nodes) + sum(9 + 4 * len(w) for _, w in self.sets) if self.sets else 0
        return ((SIZE[self.g.in_t] + UINT_SIZE[self.N_t]) * len(self.nodes) + 4 * self.g.nt
                + (0 if self.leaf_in_th else self.leaf_bytes()) + cat)

    def arrays(self):
        """Nodes, leaves, linear leaves and category sets of all trees, concatenated."""
        g, arr = self.g, self.g.arr
        o = arr(self.K, "TH", [n[2] for n in self.nodes], lambda v: unsigned(v, g.in_t))
        o += arr(self.N_t, "N", self.words, lambda v: "%dull" % v if self.N_t == "uint64_t" else "%du" % v)
        o += arr("uint32_t", "ROOT", self.roots)
        if self.cats:                                 # category set k: bitset (CN = word count >= 0) or sorted list (CN = -length) in CW[CO[k]...]
            kd, off = [0] * len(self.nodes), [0, 0]   # KD: set of each node, 0 = numeric node or leaf (set 0 is empty)
            for k, (p, (_, w)) in enumerate(zip(self.cats, self.sets), 1):
                kd[p] = k
                off.append(off[-1] + len(w))
            o += (arr("uint32_t", "KD", kd) + arr("uint32_t", "CO", off[:-1]) + arr("int32_t", "CN", [0] + [n for n, _ in self.sets])
                  + arr("uint8_t", "CML", [0] + [ml for _, ml in self.cats.values()]) + arr("uint32_t", "CW", [x for _, w in self.sets for x in w]))
        return o if self.leaf_in_th else o + self.leaf_arrays()

    def funcs(self):
        """Key function; bits of a leaf -> value; categorical models: v (not NaN) -> category c (cat_int, docs/IR.md section 2 step 3) -> whether c
        is in set k, and whether node i goes right."""
        P, fn, IN, K = self.P, self.fn, self.IN, self.K
        o = self.key_func()
        if self.leaf_in_th:
            o += ["static inline %s %s_leaf(%s b) { %s v; memcpy(&v, &b, sizeof v); return v; }   /* leaf value from its bits */" % (self.A, fn, K, self.A)]
        if not self.g.has_cat:
            return o
        ci = self.m.get("cat_int")
        o += ["static inline int %s_cat_left(uint32_t k, %s v) {" % (fn, IN),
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
                    "static inline uint32_t %s_right(uint32_t i, uint32_t slot, const %s *xk, const %s *sv) {   /* does node i send the row right? */" % (fn, K, IN),
                    "  const uint32_t k = %s_KD[i];" % P,
                    "  if (k == 0u) return %s_TH[i] < xk[slot];" % P,
                    "  const %s v = sv[slot];" % IN,
                    "  if (v != v) return !%s_CML[k];" % P,
                    "  return !%s_cat_left(k, v);" % fn,
                    "}"]

    def block(self, G, base):
        """Trees descend one level at a time in turn until all are at a leaf. A node word holds, from the top bits: distance to the left child (0 at
        a leaf), slot index. a = sum of the distances: 0 only if every tree is at a leaf (at most the number of nodes, so it does not wrap)."""
        P, S = self.P, self.slot_bits
        slot = "n & %du" % ((1 << S) - 1)
        if self.g.has_cat:
            step = "f = {2}; n >>= {3}; {0} += (uint32_t)n + %s_right({0}, (uint32_t)f, xk, sv);" % self.fn
        else:                                         # two additions: gcc then adds the comparison as a carry
            step = "th = {1}_TH[{0}]; f = {2}; n >>= {3}; {0} += (uint32_t)n; {0} += (uint32_t)(th < xk[f]);"

        def level(test):                              # (an OR of the words instead of the sum: gcc postpones it and keeps every n in a register)
            return ["n = %s_N[i%d]; %s%s" % (P, k, step.format("i%d" % k, P, slot, S), " a += n;" if test else "") for k in range(G)]
        b = ["%s n, f, a;" % ("uint64_t" if self.N_t == "uint64_t" else "uint32_t")] + ([] if self.g.has_cat else ["%s th;" % self.K]) + [
             "uint32_t %s;" % ", ".join("i%d = %s_ROOT[%s + %d]" % (k, P, base, k) for k in range(G))]
        b += 2 * level(False) + ["do {", "  a = 0;"] + ["  " + s for s in level(True)] + ["} while (a);   /* until every tree is at a leaf */"]
        for k in range(G):
            th = "%s_TH[i%d]" % (P, k)
            b += self.add_leaf("%s + %d" % (base, k), "(uint32_t)" + th, "%s_leaf(%s)" % (self.fn, th) if self.leaf_in_th else None)
        return b


LAYOUTS = {c.name: c for c in (Cbt, Packed, Flat)}


def choose(g, name):
    """Layout object for model g and the layout argument: a key of LAYOUTS (ValueError if unusable), or "auto": among the usable and preferred
    layouts the one with the smallest data, Flat if there is none."""
    if name != "auto":
        if name not in LAYOUTS:
            raise ValueError("layout must be auto, %s: %r" % (", ".join(LAYOUTS), name))
        lay = LAYOUTS[name](g)
        if lay.blocked:
            raise ValueError("cannot use %s layout: %s" % (name, lay.blocked))
        return lay
    flat = Flat(g)
    fit = [lay for lay in (cls(g) for cls in LAYOUTS.values() if cls is not Flat) if not lay.blocked and lay.preferred(flat.size())]
    return min(fit, key=lambda lay: lay.size(), default=flat)
