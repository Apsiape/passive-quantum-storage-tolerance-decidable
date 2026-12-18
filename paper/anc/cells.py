"""Finite checks A. Sparse cellular algebra and exhaustive tables, standard library."""
from itertools import product, combinations
from collections import Counter


def add(*sets):
    answer = set()
    for items in sets:
        answer ^= items
    return answer


class Cubes:
    def __init__(self, dim, side):
        self.d = dim
        self.L = side
        self.last = (1 << dim) - 1
        self.vertices = list(product(range(side), repeat=dim))

    def move(self, v, m, sign=1):
        return tuple((x + sign * ((m >> i) & 1)) % self.L for i, x in enumerate(v))

    def derivative(self, a):
        out = set()
        for x, I in a:
            for k in range(self.d):
                e = 1 << k
                if not (e & I):
                    out ^= {(x, I | e), (self.move(x, e, -1), I | e)}
        return out

    def boundary(self, c):
        out = set()
        for x, I in c:
            for k in range(self.d):
                e = 1 << k
                if e & I:
                    out ^= {(x, I ^ e), (self.move(x, e), I ^ e)}
        return out

    def multiply(self, a, b):
        rights = {}
        for x, I in b:
            rights.setdefault(x, []).append(I)
        out = set()
        for x, I in a:
            for J in rights.get(self.move(x, I), ()):
                if not I & J:
                    out ^= {(x, I | J)}
        return out

    def word(self, items):
        out = {(x, 0) for x in self.vertices}
        for item in items:
            out = self.multiply(out, item)
        return out

    def dual(self, a):
        return {(self.move(x, m), self.last ^ m) for x, m in a}

    def tag(self, v):
        return sum((j + 1) * (z + 2) ** 2 for j, z in enumerate(v))

    def u(self, i):
        return {(x, 1 << k) for x in self.vertices for k in range(self.d)
                if (self.tag(x) * (i + k + 2) + 7 * x[(k + i) % self.d] + i) % 11 < 5}

    def seam(self, k):
        return {(x, 1 << k) for x in self.vertices if x[k] == self.L - 1}


def fingerprints(items):
    vals = []
    for x, I in items:
        code = 1
        for c in x:
            code = code * 7 + c
        vals.append(code * 256 + I)
    return (len(vals), sum(vals) % 1000000007, sum(t*t for t in vals) % 1000000007)


def run(d):
    g = Cubes(d, 3)
    fs = [g.u(i) for i in range(d - 1)]
    f = {(x, 0) for x in g.vertices if g.tag(x) % 7 in (0, 1, 4)}
    dx = g.derivative
    W = g.word
    print("dimension", d, "side", g.L)
    base = W(fs)
    print("current", *fingerprints(g.dual(base)))
    assert g.boundary(g.dual(base)) == g.dual(dx(base))
    for j in range(len(fs)):
        def repl(slot):
            return fs[:j] + [slot] + fs[j+1:]
        trans = W(repl(f))
        difference = add(base, W(repl(add(fs[j], dx(f)))))
        extra = set()
        for k in range(d-1):
            if k != j:
                row = repl(f)
                row[k] = dx(fs[k])
                extra ^= W(row)
        assert difference == add(dx(trans), extra)
        assert g.dual(dx(trans)) == g.boundary(g.dual(trans))
        print("insertion", j, *fingerprints(g.dual(trans)), *fingerprints(g.dual(extra)))
    # Walk around a full cycle with a non-flat representative of each potential.
    chosen = []
    for j in range(d-2):
        potential = {(x, 0) for x in g.vertices if (g.tag(x)+x[j]*3+j) % 5 < 2}
        chosen.append(add(g.seam(j), dx(potential)))
    assert all(not dx(w) for w in chosen)
    cycle = set()
    for x in g.vertices:
        cycle ^= g.dual(W(chosen + [{(x, 0)}]))
    assert not g.boundary(cycle)
    signature = 0
    for bit, (i, j) in enumerate(combinations(range(d), 2)):
        parity = len(cycle & W([g.seam(i), g.seam(j)])) % 2
        signature |= parity << bit
        assert parity == int((i, j) == (d-2, d-1))
    print("sweep", *fingerprints(cycle), signature)


def wedge(x, y, m):
    bits = []
    for i, j in combinations(range(m), 2):
        bits.append(((x >> i) & (y >> j) ^ (x >> j) & (y >> i)) & 1)
    return sum(b << k for k, b in enumerate(bits))


def periods():
    hist = Counter()
    mixes = Counter()
    for l, r, guard in product(range(8), repeat=3):
        if wedge(l,guard,3) or wedge(r,guard,3):
            continue
        hist[wedge(l,r,3)] += 1
        for a,b,c in product((0,1), repeat=3):
            x,y,z = l+8*a, r+8*b, guard+8*c
            if wedge(x,z,4) or wedge(y,z,4):
                continue
            delta = (r if a else 0) ^ (l if b else 0)
            extended = wedge(x,y,4)
            assert bool(extended) == bool(delta or wedge(l,r,3))
            if extended:
                assert guard == 0 and (l or r)
            mixes[(bool(wedge(l,r,3)),bool(delta))] += 1
    print("guard", *[hist[x] for x in range(8)])
    print("extended", *[mixes[x] for x in product((False,True),repeat=2)])


def chains():
    # One row with linked ports. Count closing sweeps with a single marker.
    values = []
    for m in range(1,6):
        # Number of choices of static r_t and swept l_t at each tile.
        # The other pair member and its swept partner are zero.
        tab = Counter()
        for rseq in product(range(8),repeat=m):
            for lam in product((0,1),repeat=m):
                signal = [r*t for r,t in zip(rseq,lam)]
                if len(set(signal)) == 1:
                    tab[bool(signal[0])] += 1
        values += [tab[False],tab[True]]
    print("port sweeps", *values)



def two_sites():
    """Two matched ports with curled partners and two masked square boundaries."""
    g = Cubes(3,5)
    special = {x for x in g.vertices if max(x)<=2 or min(x)>=2}
    batches = [special]+[{v} for v in g.vertices if v not in special]
    squares = {((t,t,t),3) for t in (1,3)}
    mask = g.boundary(squares)
    forest = mask - {((t,t+1,t),1) for t in (1,3)}
    def normalize(w):
        labels = {}
        for root in [(1,1,1),(3,3,3)]:
            labels[root] = 0
        for _ in range(4):
            for x,axis in forest:
                y = g.move(x,axis)
                if x in labels:
                    labels[y] = labels[x] ^ int((x,axis) in w)
                if y in labels:
                    labels[x] = labels[y] ^ int((x,axis) in w)
        normalized = w ^ g.derivative({(v,0) for v,b in labels.items() if b})
        assert not normalized & mask
        return normalized
    r = []
    core = []
    for j,t in enumerate((1,3)):
        grad = g.derivative({(x,0) for x in g.vertices if (g.tag(x)+j*x[2])%7<3})
        core.append({((t,t,t),1)})
        r.append(grad ^ g.seam(2) ^ core[-1])
    L = [set(),set()]
    aux = set()
    data = set()
    changes = []
    for j in [0,1]:
        for vs in batches:
            raw = g.multiply({(x,0) for x in vs},r[j])
            if (1,1,1) in vs:
                raw ^= core[j]
            fix = normalize(raw)
            L[j] ^= g.derivative({(x,0) for x in vs})
            aux ^= fix
            changes.append(len(fix))
            assert g.derivative(aux) == g.multiply(L[0],r[0]) ^ g.multiply(L[1],r[1])
            if j==0:
                data ^= g.dual(raw)
            assert g.boundary(data) == g.dual(g.multiply(L[0],r[0]))
        assert not L[j]
        print("matched",j,*fingerprints(aux),*fingerprints(data))
    assert not g.derivative(aux)
    for i in range(3):
        path = {((tuple(t if k==i else 0 for k in range(3))),1<<i) for t in range(5)}
        assert len(aux & path)%2 == 0
    assert len(data & g.multiply(g.seam(0),g.seam(1)))%2 == 1
    print("batches, total and maximum auxiliary flips",len(changes),sum(changes),max(changes))
    print("COUPLED PASS")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    from contextlib import redirect_stdout
    from hashlib import sha256
    from io import StringIO
    report = StringIO()
    with redirect_stdout(report):
        for dim in (3,5):
            run(dim)
        periods()
        chains()
        print("PASS")
        two_sites()
    text = report.getvalue()
    # Common SHA-256 of the two reports, with LF line endings.
    assert sha256(text.encode("ascii")).hexdigest() == (
        "615ac74d7eae062beb375090c5ad5f52635fe29ddf3659a12c4e9a6edfd61e76")
    print(text, end="")

