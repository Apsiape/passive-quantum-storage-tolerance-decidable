# Closed-path counting on adjacent letters.
# Per stack: deterministic automaton whose state is (first letter, current letter, global
# parity, R) where R is the LINEAR RELATION {(lam(0), lam(t), accumulated target)} reachable
# by guessing loop constants lam letter by letter (determinization of the lam-guessing NFA).
# Window w = 1 (monomials read positions i and i+1 only).  Validated against brute force,
# then stacks are combined exactly (convolution over global parity in F_2^4 and over the
# sum of the attainable subspaces in H_2(T^4) = F_2^6).
import sys, itertools
from fractions import Fraction

def bit(v, k):
    return (v >> k) & 1

def wedge(u, v):
    u0, u1, u2 = bit(u, 0), bit(u, 1), bit(u, 2)
    v0, v1, v2 = bit(v, 0), bit(v, 1), bit(v, 2)
    return (((u1 & v2) ^ (u2 & v1)) | (((u2 & v0) ^ (u0 & v2)) << 1)
            | (((u0 & v1) ^ (u1 & v0)) << 2))

WEDGE = [[wedge(u, v) for v in range(8)] for u in range(8)]

class Stack:
    """m primaries; P = list of equations, each a list of monomials (s1,o1,s2,o2), o in {0,1};
    Q = list of monomials.  omit = omitted axis of T^4 (slice axes = the other three)."""
    def __init__(self, m, P, Q, omit):
        self.m, self.P, self.Q, self.omit = m, P, Q, omit
        self.axes = [a for a in range(4) if a != omit]
        self.nlet = 8 ** m

    def comp(self, x, s):
        return (x >> (3 * s)) & 7

    def anchor(self, x, y):
        """letters at offsets 0 (x) and 1 (y). Returns validity and the local
        contribution of Q to the global wedge sum. See mixed for the loop equations."""
        h = (x, y)
        for eq in self.P:
            s = 0
            for (s1, o1, s2, o2) in eq:
                s ^= WEDGE[self.comp(h[o1], s1)][self.comp(h[o2], s2)]
            if s:
                return False, 0
        g = 0
        for (s1, o1, s2, o2) in self.Q:
            g ^= WEDGE[self.comp(h[o1], s1)][self.comp(h[o2], s2)]
        return True, g

    def mixed(self, monos, x, y, lam, mu):
        h = (x, y)
        L = (lam, mu)
        t = 0
        for (s1, o1, s2, o2) in monos:
            if (L[o1] >> s1) & 1:
                t ^= self.comp(h[o2], s2)
            if (L[o2] >> s2) & 1:
                t ^= self.comp(h[o1], s1)
        return t

    def lam_ok(self, x, y, lam, mu):
        for eq in self.P:
            if self.mixed(eq, x, y, lam, mu):
                return False
        return True

    def target(self, x, y, lam, mu):
        return self.mixed(self.Q, x, y, lam, mu)

def canon_subspace3(vals):
    return frozenset(vals)

def counts_dfa(st, L, *, omit_second=False):
    """dict (W as frozenset of F_2^3 vectors, g in F_2^3) -> number of valid cyclic words."""
    m = st.m
    M = 1 << m
    out = {}
    # precompute anchor validity and lam transition tables for all letter pairs
    nlet = st.nlet
    valid = {}
    for x in range(nlet):
        for y in range(nlet):
            ok, g = st.anchor(x, y)
            if ok:
                trans = []
                for lam in range(M):
                    for mu in range(M):
                        if st.lam_ok(x, y, lam, mu):
                            value = st.target(x, y, lam, mu)
                            if omit_second:
                                # Drop the second insertion in each target monomial only.
                                for u, i, v, j in st.Q:
                                    if (lam, mu)[j] >> v & 1:
                                        value ^= st.comp((x, y)[i], u)
                            trans.append((lam, mu, value))
                valid[(x, y)] = (g, trans)
    succ = {}
    for (x, y) in valid:
        succ.setdefault(x, []).append(y)
    # element encoding of R: lam0 | lamt << m | s << 2m
    def step(R, x, y):
        g, trans = valid[(x, y)]
        byl = {}
        for (lam, mu, t) in trans:
            byl.setdefault(lam, []).append((mu, t))
        new = set()
        for e in R:
            l0 = e & (M - 1)
            lt = (e >> m) & (M - 1)
            s = e >> (2 * m)
            for (mu, t) in byl.get(lt, ()):
                new.add(l0 | (mu << m) | ((s ^ t) << (2 * m)))
        return frozenset(new)
    for x0 in range(nlet):
        R0 = frozenset(l | (l << m) for l in range(M))
        states = {(x0, 0, R0): 1}
        for t in range(1, L):
            nxt = {}
            for (xt, g, R), c in states.items():
                for y in succ.get(xt, ()):
                    gg = g ^ valid[(xt, y)][0]
                    R2 = step(R, xt, y)
                    key = (y, gg, R2)
                    nxt[key] = nxt.get(key, 0) + c
            states = nxt
        for (xt, g, R), c in states.items():
            if (xt, x0) not in valid:
                continue
            gg = g ^ valid[(xt, x0)][0]
            Rc = step(R, xt, x0)
            T = frozenset(e >> (2 * m) for e in Rc
                          if (e & (M - 1)) == ((e >> m) & (M - 1)))
            key = (T, gg)
            out[key] = out.get(key, 0) + c
    return out

def counts_brute(st, L):
    m = st.m
    M = 1 << m
    out = {}
    for word in itertools.product(range(st.nlet), repeat=L):
        g = 0
        ok = True
        for i in range(L):
            v, gi = st.anchor(word[i], word[(i + 1) % L])
            if not v:
                ok = False
                break
            g ^= gi
        if not ok:
            continue
        T = set()
        for lams in itertools.product(range(M), repeat=L):
            good = True
            t = 0
            for i in range(L):
                x, y = word[i], word[(i + 1) % L]
                if not st.lam_ok(x, y, lams[i], lams[(i + 1) % L]):
                    good = False
                    break
                # Evaluate each contribution directly in the cyclic word.
                for u, p, v, q in st.Q:
                    left, right = (i+p) % L, (i+q) % L
                    if lams[left] >> u & 1:
                        t ^= (word[right] >> (3*v)) & 7
                    if lams[right] >> v & 1:
                        t ^= (word[left] >> (3*u)) & 7
            if good:
                T.add(t)
        key = (frozenset(T), g)
        out[key] = out.get(key, 0) + 1
    return out

PLANES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

def to_h2(st, v):
    """H^1(slice) vector (bits along slice axes) -> H_2(T^4) via D: e_a^* -> other two axes."""
    out = 0
    for j in range(3):
        if (v >> j) & 1:
            other = tuple(sorted(a for a in st.axes if a != st.axes[j]))
            out ^= 1 << PLANES.index(other)
    return out

def to_h1(st, g):
    out = 0
    for j in range(3):
        if (g >> j) & 1:
            out ^= 1 << st.axes[j]
    return out

def span(vecs):
    S = {0}
    for v in vecs:
        if v not in S:
            S |= {s ^ v for s in S}
    return frozenset(S)

def dim(S):
    return len(S).bit_length() - 1

def combine(stacks, tables):
    """tables[k]: dict (W frozenset in F_2^3, g) -> count.  Returns (N, D)."""
    cur = {(frozenset([0]), 0): 1}
    for st, tab in zip(stacks, tables):
        nxt = {}
        for (B, G), c in cur.items():
            for (Wk, gk), ck in tab.items():
                B2 = span(list(B) + [to_h2(st, v) for v in Wk])
                key = (B2, G ^ to_h1(st, gk))
                nxt[key] = nxt.get(key, 0) + c * ck
        cur = nxt
    N = sum(c for (B, G), c in cur.items() if G == 0)
    D = sum(c for (B, G), c in cur.items() if G == 0 and dim(B) < 6)
    return N, D

def check_four(tab):
    """Count directly over four single-stack classes using dual functionals.
    A proper span has a common nonzero annihilator. Coordinates of each
    dual plane are in the order 01,02,03,12,13,23."""
    rows = []
    for omit, planes in enumerate(((5,4,3), (5,2,1), (4,2,0), (3,1,0))):
        choices = []
        for (T, g), count in tab.items():
            parity = (g % (1 << omit)) | ((g >> omit) << (omit+1))
            images = [sum(1 << p for i,p in enumerate(planes) if v >> i & 1) for v in T]
            dual = sum(1 << z for z in range(1,64)
                       if all((z & v).bit_count() % 2 == 0 for v in images))
            choices.append((parity, dual, count))
        rows.append(choices)
    N = D = 0
    for (a,u,i),(b,v,j),(c,w,k),(d,x,l) in itertools.product(*rows):
        if a ^ b ^ c ^ d:
            continue
        N += i*j*k*l
        if u & v & w & x:
            D += i*j*k*l
    return N,D


def rank_hist(tab):
    h = [0, 0, 0, 0]
    for (T, g), c in tab.items():
        if g == 0:
            h[dim(span(T))] += c
    return h

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for st, sizes in [
        (Stack(2, [[(0, 0, 1, 1)]], [(0, 0, 1, 0)], 3), (1,2)),
        (Stack(1, [], [(0, 0, 0, 1)], 3), (1,2,3,4)),
        (Stack(2, [[(0, 0, 0, 1)]], [(0, 0, 1, 1), (1, 0, 0, 0)], 3), (1,2))]:
        for L in sizes:
            a = counts_dfa(st, L)
            assert a == counts_brute(st, L)
            print("slots",st.m,"side",L,"classes",len(a),"ranks",rank_hist(a))
    st = Stack(2, [], [(0,0,1,0)], 3)
    a = counts_dfa(st, 2)
    b = counts_brute(st, 2)
    assert a == b
    stacks = [Stack(2, [], [(0,0,1,0)], j) for j in range(4)]
    assert combine([st], [a])[0] == combine([st], [a])[1]
    totals = combine(stacks, [a]*4)
    assert totals == check_four(b)
    print("four stacks", totals)
    # Keep the stack, anchor tests and global wedge sum fixed.
    assert counts_dfa(st, 2, omit_second=True) != b
    print("word counts PASS")
