"""Finite checks B. Evaluate ordered paths on demand, count orbits by rank."""
import itertools as it
from functools import lru_cache
from math import comb


def digest(entries):
    a, b, c = 0, 0, 0
    for v, axes in entries:
        z = 7**len(v) + sum(v[-j]*7**(j-1) for j in range(1,len(v)+1))
        z = 256*z + sum(2**r for r in axes)
        a += 1
        b += z
        c += z**2
    return a, b % 1000000007, c % 1000000007


def cell_test(n):
    axes = tuple(range(n))
    sites = list(it.product([0,1,2],repeat=n))
    def step(v, i, direction=1):
        coords = list(v)
        coords[i] = (coords[i]+direction) % 3
        return tuple(coords)

    def stamp(v):
        return sum(weight*(4+4*coord+coord*coord) for weight,coord in enumerate(v,1))

    def potential(v, field):
        if field == -1:
            return int(stamp(v) % 7 in {4,1,0})
        return int((stamp(v)+3*v[field]+field)%5 <= 1)

    @lru_cache(None)
    def edge(v, k, field, mode):
        if mode == 'flat':
            return (potential(v,field)+potential(step(v,k),field)+(k==field and v[k]==2))%2
        value = int(((2+k+field)*stamp(v)+field+7*v[(field+k)%n]) % 11 <= 4)
        if mode == 'changed':
            value += potential(v,-1)+potential(step(v,k),-1)
        return value % 2

    def evaldual(tangent, omit=None, alter=None, flat=False):
        # On a top cube select a monotone route to the base of the output face.
        # The last factor pairs with the whole remaining face.
        chain = set()
        for face in it.combinations(axes,tangent):
            cross = [k for k in axes if k not in face]
            for dest in sites:
                start = dest
                for k in cross:
                    start = step(start,k,-1)
                parity = 0
                for route in it.permutations(cross):
                    at = start
                    count = 0
                    for fld in range(n-1):
                        if fld == omit:
                            if not flat and not potential(at,-1):
                                break
                        else:
                            k = route[count]
                            count += 1
                            kind = 'flat' if flat else ('changed' if fld == alter else 'raw')
                            if not edge(at,k,fld,kind):
                                break
                            at = step(at,k)
                    else:
                        parity = 1 - parity
                if parity:
                    chain.add((dest,face))
        return chain

    def boundary(s, width):
        # For each candidate face, count the incident cells that contain it.
        ans = set()
        for v in sites:
            for f in it.combinations(axes,width):
                parity = 0
                for k in axes:
                    if k in f:
                        continue
                    parent = tuple(sorted((*f,k)))
                    parity += ((v,parent) in s) + ((step(v,k,-1),parent) in s)
                if parity%2:
                    ans.add((v,f))
        return ans

    print("dimension",n,"side",3)
    original = evaldual(1)
    print("current",*digest(original))
    for slot in range(n-1):
        insertion = evaldual(2,omit=slot)
        residual = boundary(insertion,1) ^ original ^ evaldual(1,alter=slot)
        assert boundary(residual,0) == boundary(original ^ evaldual(1,alter=slot),0)
        print("insertion",slot,*digest(insertion),*digest(residual))
    cycle = evaldual(2,omit=n-2,flat=True)
    assert not boundary(cycle,1)
    # Measure homology on parallel cuts different from the representative.
    signs = []
    for pair in it.combinations(axes,2):
        count = sum(1 for v,face in cycle if face == pair and all(v[i]==0 for i in pair))
        signs.append(count%2)
    assert signs == [0]*(comb(n,2)-1)+[1]
    print("sweep",*digest(cycle),sum(2**i*x for i,x in enumerate(signs)))


def rank_counts():
    # In dimension m, one zero guard leaves all pairs free. Each nonzero
    # guard leaves exactly four pairs. A fixed 2-plane has six bases.
    def total(m):
        return 4**m+4*(2**m-1)
    rank2 = (8-1)*(8-2)
    print("guard",total(3)-rank2,*([rank2//7]*7))
    # In four coordinates each nonzero wedge corresponds to a 2-plane.
    # Project to three coordinates. Independent images and zero mixed part
    # give exactly the bases in the base hyperplane. Independent images allow
    # all four lifts. A rank-one image with nonzero mixed part contains the
    # vertical direction, hence seven possible planes.
    full = 6*7
    mixed_only = 7*6
    print("extended",total(4)-4*full-mixed_only,mixed_only,full,3*full)
    # Transfer matrix on the eight port signals.
    counts = [1]*8
    results = []
    for _ in range(5):
        counts = [9*counts[0]] + counts[1:]
        results.extend((counts[0],sum(counts[1:])))
    print("port sweeps",*results)



def coupled():
    pts = list(it.product(range(5),repeat=3))
    steps = [(p,i) for p in pts for i in range(3)]
    def go(p,i):
        q = list(p)
        q[i] = (q[i]+1)%5
        return tuple(q)
    def slope(s):
        return {a for a in steps if (a[0] in s)!=(go(*a) in s)}
    def rfield(point,direction,j):
        def variable(p):
            return (sum((k+1)*(p[k]+2)**2 for k in range(3))+j*p[2])%7<3
        seam = direction==2 and point[direction]==4
        curved = direction==0 and point==(1+2*j,)*3
        return variable(point)^variable(go(point,direction))^seam^curved
    rsets = [{a for a in steps if rfield(*a,j)} for j in [0,1]]
    holes = [(1,1,1),(3,3,3)]
    hidden = set()
    options = []
    for a in holes:
        b,c,e = go(a,0),go(a,1),go(go(a,0),1)
        edges = {(a,0),(a,1),(b,1),(c,0)}
        hidden |= edges
        # Build all attainable square edge patterns with fixed root.
        dct = {}
        for pick in it.product((0,1),repeat=3):
            op = slope({v for v,x in zip([b,c,e],pick) if x})
            dct[frozenset(edges & op)] = op
        options.append((edges,dct))
    bulk = set(it.product([0,1,2],repeat=3))|set(it.product([2,3,4],repeat=3))
    parts = [bulk]+[{p} for p in pts if p not in bulk]
    U,V = set(),set()
    inc = []
    for j in range(2):
        applied = set()
        for S in parts:
            applied.update(S)
            # Reconstruct the increment from the prefix solution instead
            # of computing its ordered insertions on differential forms.
            sol = {a for a in rsets[j] if a[0] in applied}
            sol.discard((holes[j],0))
            if j==0:
                sheet = {(go(p,i),tuple(k for k in range(3) if k!=i)) for p,i in sol}
            for edges,table in options:
                sol ^= table[frozenset(sol & edges)]
            target = V ^ sol
            assert not target & hidden
            inc.append(len(target ^ U))
            U = target
            grad = slope(applied)
            for a in pts:
                for i,k in it.combinations(range(3),2):
                    east,north = go(a,i),go(a,k)
                    loop = {(a,i),(a,k),(east,k),(north,i)}
                    test = ((a,i) in grad and (east,k) in rsets[j]) ^ ((a,k) in grad and (north,i) in rsets[j])
                    assert len(U & loop)%2==test
        V = U
        print("matched",j,*digest({(p,(i,)) for p,i in U}),*digest(sheet))
    # Solve for the final auxiliary gradient by path integration.
    labels = {(0,0,0):False}
    for p in pts:
        for axis in range(3):
            u = go(p,axis)
            wanted = labels[p] ^ ((p,axis) in U)
            assert labels.setdefault(u,wanted)==wanted
    assert slope({p for p,b in labels.items() if b}) == U
    print("batches, total and maximum auxiliary flips",len(inc),sum(inc),max(inc))
    print("COUPLED PASS")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    from contextlib import redirect_stdout
    from hashlib import sha256
    from io import StringIO
    report = StringIO()
    with redirect_stdout(report):
        for dim in [3,5]:
            cell_test(dim)
        rank_counts()
        print("PASS")
        coupled()
    text = report.getvalue()
    # Common SHA-256 of the two reports, with LF line endings.
    assert sha256(text.encode("ascii")).hexdigest() == (
        "615ac74d7eae062beb375090c5ad5f52635fe29ddf3659a12c4e9a6edfd61e76")
    print(text, end="")

