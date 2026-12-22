"""UBJSON (Universal Binary JSON) reader for XGBoost .ubj model files.

Integers and floats are big-endian. Type markers: Z null, T/F, i int8, U uint8, I int16, l int32, L int64, d float32, D float64,
S string, [ ] array, { } object; containers with $ type and # count. Not read (XGBoost does not write them): N no-op, C char, H high-precision number.
"""
import struct

_NUM = {"i": ">b", "U": ">B", "I": ">h", "l": ">i", "L": ">q", "d": ">f", "D": ">d"}


class UBJSONError(ValueError):
    """Bytes that cannot be read as UBJSON."""


class _Reader:
    """Sequential UBJSON reader (p = read position)."""

    def __init__(self, b):
        self.b, self.p = memoryview(b), 0

    def take(self, n):
        """Read n bytes."""
        if self.p + n > len(self.b):
            raise UBJSONError("unexpected end of file (position %d)" % self.p)
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def marker(self):
        """Next type marker."""
        return chr(self.take(1)[0])

    def length(self, c=None):
        """Read a length (non-negative integer). c: type marker already read."""
        c = c or self.marker()
        if c not in "iUIlL":
            raise UBJSONError("non-integer length marker %r (position %d)" % (c, self.p - 1))
        n = self.value(c)
        if n < 0:
            raise UBJSONError("negative length (position %d)" % self.p)
        return n

    def string(self, c=None):
        """Read a string (length + UTF-8 bytes)."""
        return bytes(self.take(self.length(c))).decode("utf-8")

    def value(self, c=None):
        """Read one value. c: type marker already read."""
        c = c or self.marker()
        if c in _NUM:
            return struct.unpack(_NUM[c], self.take(struct.calcsize(_NUM[c])))[0]
        if c == "S":
            return self.string()
        if c == "Z":
            return None
        if c == "T":
            return True
        if c == "F":
            return False
        if c == "[":
            return self.container(True)
        if c == "{":
            return self.container(False)
        raise UBJSONError("unknown type marker %r (position %d)" % (c, self.p - 1))

    def container(self, is_array):
        """Read one array (is_array) or object. Handles optimized containers ($ type, # count)."""
        typ = cnt = None
        c = self.marker()
        if c == "$":
            typ = self.marker()
            c = self.marker()
            if c != "#":
                raise UBJSONError("$ not followed by # (position %d)" % self.p)
        if c == "#":
            cnt = self.length()
        if cnt is not None:
            if is_array:
                if typ in _NUM:                       # typed numeric array: unpacked in one call
                    fmt = _NUM[typ]
                    return list(struct.unpack(">%d%s" % (cnt, fmt[1]), self.take(cnt * struct.calcsize(fmt))))
                return [self.value(typ) for _ in range(cnt)]
            return {self.string(): self.value(typ) for _ in range(cnt)}
        out = [] if is_array else {}
        while True:
            if c == ("]" if is_array else "}"):
                return out
            if is_array:
                out.append(self.value(c))
            else:
                k = self.string(c)                    # key has no type marker, starts with its length: c is the length marker
                out[k] = self.value()                 # key in its own statement: out[self.string(c)] = ... would read the value first
            c = self.marker()


def loads(b):
    """UBJSON bytes -> Python value."""
    r = _Reader(b)
    try:
        v = r.value()
    except UBJSONError:
        raise
    except ValueError as e:                           # non-UTF-8 string
        raise UBJSONError("%s (position %d)" % (e, r.p)) from None
    if r.p != len(r.b):
        raise UBJSONError("trailing bytes after value (%d B)" % (len(r.b) - r.p))
    return v
