# Finite pairing test on two 4D CSS lists. YES and NO are the outputs of
# the promise algorithm. This computation does not test storage or robustness.
#   face code (qubits on 2-cells, X stars on edges, Z on cube boundaries)
#   edge code (qubits on 1-cells, X stars on vertices, Z on plaquettes)
# Presentations: A: P -> F, d: G -> F with pi A = epsilon.
#   face: F = C_2 + C^2, G = C_3 + C^1, A(x,z) = (z, x), d(c, e) = (bd3 c, cobd1 e)
#   edge: F = C_0 + C^1, G = C^0,       A(x,z) = (bd1 z, x), d(v) = (0, cobd0 v)
# At side L we compute W_L = {p : A_L p in im d_L} by solving A p + d q = 0 (method 1), compare its
# symplectic orthogonal with Lambda A_L^T ker d_L^T (orthogonality formula, method 2), and report the symplectic
# rank of V_L and whether V_L is inside W_L.  Also the constant-mode test (X_i = 1).
import itertools, sys

n = 4


def set_side(side):
    global L, CELLS, INDEX
    L = side
    verts = list(itertools.product(range(L), repeat=n))
    CELLS = {k: [(x,I) for I in itertools.combinations(range(n),k) for x in verts]
             for k in range(n+1)}
    INDEX = {k: {c:j for j,c in enumerate(cells)} for k,cells in CELLS.items()}


def add_e(x, i):
    y = list(x)
    y[i] = (y[i] + 1) % L
    return tuple(y)

def bd_cols(k):
    """columns of boundary C_k -> C_{k-1} as bitmasks over (k-1)-cells"""
    cols = []
    for (x, I) in CELLS[k]:
        v = 0
        for i in I:
            J = tuple(j for j in I if j != i)
            v ^= 1 << INDEX[k - 1][(x, J)]
            v ^= 1 << INDEX[k - 1][(add_e(x, i), J)]
        cols.append(v)
    return cols

def transpose(cols, nrows):
    rows = [0] * nrows
    for j, c in enumerate(cols):
        while c:
            b = c & -c
            rows[b.bit_length() - 1] |= 1 << j
            c ^= b
    return rows   # rows of M = columns of M^T

def kernel(cols, ncols):
    """basis of {v : sum_j v_j cols[j] = 0}"""
    piv = {}
    ker = []
    for j in range(ncols):
        v, tag = cols[j], 1 << j
        while v:
            h = v.bit_length() - 1
            if h in piv:
                pv, pt = piv[h]
                v ^= pv
                tag ^= pt
            else:
                piv[h] = (v, tag)
                break
        if not v:
            ker.append(tag)
    return ker

def echelon(vecs):
    piv = {}
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    return piv

def rank(vecs):
    return len(echelon(vecs))

def in_span(piv, v):
    while v:
        h = v.bit_length() - 1
        if h not in piv:
            return False
        v ^= piv[h]
    return True

def apply(cols, v):
    out = 0
    while v:
        b = v & -v
        out ^= cols[b.bit_length() - 1]
        v ^= b
    return out

def run(name, nq, A_cols, d_cols, nF):
    # P = x (nq bits) | z (nq bits) shifted by nq.  Symplectic form: <x,z'> + <z,x'>.
    nP = 2 * nq
    # method 1: kernel of (p, q) -> A p + d q, projected to p
    M = A_cols + d_cols
    ker = kernel(M, len(M))
    maskP = (1 << nP) - 1
    W = [k & maskP for k in ker]
    Wp = echelon(W)
    # symplectic orthogonal of W, computed as a kernel
    def lam(p):
        return ((p >> nq) | ((p & ((1 << nq) - 1)) << nq))
    # V = {p' : <lam(p'), w> = 0 for all w in W}  i.e. dot(p', lam(w)) = 0
    Wl = [lam(w) for w in Wp.values()]
    # kernel of the map p' -> (dot(p', lam w_k))_k : build its columns
    cols = []
    for j in range(nP):
        c = 0
        for k, wl in enumerate(Wl):
            if (wl >> j) & 1:
                c |= 1 << k
        cols.append(c)
    V1 = kernel(cols, nP)
    # method 2: V = Lambda A^T ker d^T
    dT_cols = transpose(d_cols, nF)          # d^T : F -> G, columns indexed by F coordinates
    kdT = kernel(dT_cols, nF)
    AT_cols = transpose(A_cols, nF)          # A^T : F -> P
    V2 = [lam(apply(AT_cols, y)) for y in kdT]
    e1, e2 = echelon(V1), echelon(V2)
    same = len(e1) == len(e2) and all(in_span(e1, v) for v in V2)
    # symplectic rank of V
    Vb = list(e1.values())
    G = []
    for a in Vb:
        row = 0
        for j, b in enumerate(Vb):
            if bin(a & lam(b)).count("1") % 2:
                row |= 1 << j
        G.append(row)
    srank = rank(G)
    inside = all(in_span(Wp, v) for v in Vb)
    assert same and inside == (srank == 0) and srank == (12 if name == "face code" else 0)
    print("%s L=%d: dim W=%d dim V=%d  orthogonality holds: %s  symplectic rank of V=%d  V inside W: %s"
          % (name, L, len(Wp), len(e1), same, srank, inside), flush=True)

    return srank


def compare(side):
    set_side(side)
    # face code
    bd2, bd3, bd1 = bd_cols(2), bd_cols(3), bd_cols(1)
    nf, nc, ne, nv = len(CELLS[2]), len(CELLS[3]), len(CELLS[1]), len(CELLS[0])
    cob1 = transpose(bd2, ne)    # columns of delta_1 : C^1 -> C^2 (indexed by edges, bits over faces)
    # F = C_2 (bits 0..nf-1) + C^2 (bits nf..2nf-1); P = x (faces) + z (faces)
    A_face = []
    for j in range(nf):               # x on face j -> (0, e_j) in F
        A_face.append(1 << (nf + j))
    for j in range(nf):               # z on face j -> (e_j, 0)
        A_face.append(1 << j)
    d_face = [c for c in bd3] + [c << nf for c in cob1]
    face = run("face code", nf, A_face, d_face, 2 * nf)

    # edge code: P = x (edges) + z (edges); F = C_0 (bits 0..nv-1) + C^1 (bits nv..nv+ne-1); G = C^0
    cob0 = transpose(bd1, nv)    # delta_0 columns (indexed by vertices, bits over edges)
    A_edge = []
    for j in range(ne):               # x on edge j -> (0, e_j)
        A_edge.append(1 << (nv + j))
    for j in range(ne):               # z on edge j -> (bd1 e_j, 0)
        A_edge.append(bd1[j])
    d_edge = [c << nv for c in cob0]
    edge = run("edge code", ne, A_edge, d_edge, nv + ne)

    return face, edge


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    compare(3)
    # At side one the translations evaluate to one in the cellular matrices.
    ranks = compare(1)
    assert ranks == (12, 0)
    for name, r in zip(("face", "edge"), ranks):
        print("constant mode:", name, "rank", r, "->", "YES" if r else "NO")
