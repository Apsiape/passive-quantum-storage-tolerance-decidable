"""Exact factors of the ordered, sign-blind and optional color tables.
Use signs -1,1 for Pauli eigenvalues. Arbitrary input tables are supplied as
finite dictionaries. Energies and dimensionless rewards are kept distinct.
"""
from itertools import product, combinations
from fractions import Fraction as F
from math import prod, lcm, factorial

SIGNS = (-1, 1)


def pair_reward(a, b, table, gap):
    colors = {u for u, v in table}
    best = table[a, a]
    assert best >= gap > 0
    for u, v in product(colors, repeat=2):
        assert table[u,v] >= 0
        assert table[u,v] == best if u == v else table[u,v] <= best-gap
    return table[a,b]


def row(kind, labels, enable, refinement, bits, strength=1):
    """labels are the support colors. bits = (a,b,bar b)."""
    r = refinement[labels[0]]
    if kind != 'always' and any(refinement[c] != r for c in labels):
        return 0
    if kind == 'cube':
        assert all(enable[c] == enable[labels[0]] for c in labels)
        z = bits[1 if enable[labels[0]] else 2]
    else:
        assert kind in ('always','star')
        z = bits[0]
    return strength*((1+z)//2)


def private(weights, c, rho):
    """Check (O2) on all rows of private Boltzmann weights.
    Rational enclosures can be checked on both endpoint tables."""
    return c > 0 and 0 <= rho < F(1,4) and all(
        min(w) >= 1 and len(w)*c*(1-rho) <= sum(w) <= len(w)*c*(1+rho)
        for w in weights.values())


def selector(dummy, mark, spin, ports, secret, mode='signed', target=-1):
    """signed: (S3). pin: one output of (O4) or the rational implementation of (R1)."""
    if dummy or mode == 'pin' and mark and spin != target:
        return secret
    return prod(ports)*(-spin if mark and mode == 'signed' else 1)


def sign_energy(beta, *args):
    return -F(1+selector(*args),beta)


def planar(spin, terms, bonds):
    """terms give (amplitudes by color, sequence of (bond,color) sign keys)."""
    assert sum(max(a.values()) for a,t in terms) <= F(1,100000)
    assert all(min(a.values()) >= 0 for a,t in terms)
    return 1+sum(a[spin]*prod(bonds[k] for k in t) for a,t in terms)


def numerical(k, q, U, beta, T, wall, sizes, tables, d=1, C=1,
              incident=(), boltz=0):
    """Sufficient numerical tests (O5), with exact rational inputs.
    wall and boltz are supplied upper bounds on exp(-J) and exp(-beta).
    tables lists (rho, |D'|) at the origin, incident lists the rhos at a bundle.
    Supports, incidences and exponential bounds are given, not inferred."""
    if min(k,d,C) < 1 or q < 2 or U < 0 or beta < 2 or wall <= 0:
        return False
    lo = 1 if k == 1 else F(1, 16*(2*k*(1+U))**(k-1))
    hi = 1 if k == 1 else k*factorial(k)+2
    delta = F(lo,10**10*hi)
    if T*delta < 10**6*q:
        return False
    if any(not 0 <= r < F(1,4) for r in [x for x,j in tables]+list(incident)):
        return False
    first = sum(2*wall*T**j for j in sizes)
    first += sum(F(2*r,1-r)*T**j for r,j in tables)
    if first >= F(1,20):
        return False
    if k == 1:
        return True
    nu = d**(k-1)*boltz
    ratio = prod(F(1+r,1-r) for r in incident)
    return 0 < nu*beta**(k-1) < 1 and nu*T**C*ratio < F(1,20)


def check_bounds(check_private, factor, test):
    # Compare each row to the allowable relative error, including both endpoints.
    for a,b in product((F(1,2),1,F(3,2),2,F(5,2),3), repeat=2):
        for c,rho in product((1,F(3,2),2), (0,F(1,8),F(1,5),F(1,4))):
            good = min(a,b) >= 1 and rho < F(1,4) and abs(F(a+b,2*c)-1) <= rho
            assert check_private({0:[c,c],1:[a,b]},c,rho) == good
    # Maxima occur on opposite signs. Testing the sum at each sign would miss this.
    unit = F(1,100000)
    for x,y,valid in ((unit/2,unit/2,True),(unit*3/4,unit/2,False),
                      (unit,-unit/3,False),(0,unit,True)):
        terms = [({1:x,-1:0},[0]),({1:0,-1:y},[1])]
        try:
            got = factor(1,terms,{0:1,1:-1})
        except AssertionError:
            assert not valid
        else:
            assert valid and got == 1+x
    # e^{-n} < 2^{-n}. Test the arithmetic separately at exact rational
    # thresholds, also using deliberately loose upper bounds.
    T = 10**20
    tiny = F(1,2**512)
    r = F(1,100*T)
    shared = dict(k=2,q=2,U=1,beta=512,T=T,wall=tiny,sizes=(2,3),
                  tables=[(r,1)],d=4,C=2,incident=(r,r),boltz=tiny)
    assert test(**shared)
    for change in [dict(T=10**19),dict(beta=1),dict(tables=[(r,2)]),
                   dict(wall=F(1,40*T**3)),dict(boltz=F(1,80*T**2)),
                   dict(boltz=F(1,80*T**2+1)),dict(C=8),dict(incident=(F(1,4),))]:
        assert not test(**(shared | change))
    # Make the beta power test decisive while the second bound passes.
    huge = shared | dict(beta=10**50,boltz=F(1,4*10**50))
    assert not test(**huge)
    assert test(**(huge | dict(boltz=F(1,8*10**50))))
    unshared = dict(k=1,q=2,U=0,beta=512,T=T,wall=F(1,40*T),sizes=(1,),tables=[])
    assert not test(**unshared)
    assert test(**(unshared | dict(wall=F(1,40*T+1))))
    assert not test(**(unshared | dict(wall=tiny, sizes=(1,8))))


def colored_cube(colors, enable, z, shadow):
    if len(set(colors)) != 1:
        return 1
    return int((z if enable[colors[0]] else shadow) == -1)


def share(symbols, dimension, ref=0):
    base = symbols[ref]
    return base, tuple((v-base)%dimension for j,v in enumerate(symbols) if j != ref)


def lifted(energies, bundles):
    """energies is a sequence of (logical energy, declared support indices)."""
    bad = [any(w) for _,w in bundles]
    return sum(bad)+sum(u for u,s in energies if all(not bad[x] for x in s))


def probe(j, spin, w):
    """Difference bits in one replicated color register. Return multiplier and new bits."""
    return (spin if j == 0 else 1,
            tuple(z ^ int(j == 0 or j == i+1) for i,z in enumerate(w)))


def field_grid(b, tau):
    delta = 2*F(tau)/(b+2)
    return tuple(-tau+i*delta for i in range(b+3))


def secant(x, y, z, c, d):
    if 2*(y-x) > -c*d:
        return 1
    if 2*(z-y) < c*d:
        return -1
    return 0


def compile_walsh(values):
    """Return a common denominator and signed Pauli supports with multiplicities.
    A negative occurrence uses XX,ZZ,YY T, a positive one ZI,IZ,ZZ T."""
    n = len(next(iter(values)))
    a = {}
    for j in range(n+1):
        for subset in combinations(range(n),j):
            a[subset] = sum(F(values[x])*prod(x[i] for i in subset)
                            for x in product(SIGNS,repeat=n))/(1 << n)
    M = lcm(*(x.denominator for x in a.values()))
    return M, [(('ZI','IZ','ZZ') if w>0 else ('XX','ZZ','YY'), t, int(M*abs(w)))
               for t,w in a.items() if w]


def ordered_cell(colors, agree, onsite, bonds, rows, extra=()):
    """Local reward stream. Include each translated occurrence just at its anchor.
    colors and agree are maps on named positions. The latter records bundle agreement.
    Each bond entry gives endpoint, pair table, minimum gap. A row entry gives
    (kind, box, declared support, enabling bits, refinement, measured signs, strength).
    Each extra entry is a declared support and its value on the supplied arguments.
    One unit of physical energy per broken bundle must be added separately.
    """
    def gated(support, value):
        return value if all(agree[i] for i in support) else 0
    yield gated([0], onsite[colors[0]])
    for neighbor, table, gap in bonds:
        yield gated([0,neighbor],pair_reward(colors[0],colors[neighbor],table,gap))
    for kind,box,support,enable,refine,bits,strength in rows:
        yield gated(support,row(kind,tuple(colors[i] for i in box),enable,refine,bits,strength))
    for support,value in extra:
        yield gated(support,value)


def bell(x, z):
    """Unnormalized joint eigenstate of X_A X_B and Z_A Z_B."""
    return (1,0,0,x) if z==1 else (0,1,x,0)


def check_cell(cell, basis):
    for x,z in product(SIGNS,repeat=2):
        v = basis(x,z)
        assert sum(q*q for q in v)==2
        for i,q in enumerate(v):
            assert v[3-i]==x*q and (1 if i in (0,3) else -1)*q==z*q
    for s,t,a,b,r,w in product(SIGNS,repeat=6):
        for g,h in product((0,1),repeat=2):
            table = {(i,j):3*int(i==j) for i,j in product(SIGNS,repeat=2)}
            f = {-1:0,1:1}
            rows = [('cube',(0,1),(0,1),f,f,(a,b,r),5),
                    ('always',(0,1),(0,),f,f,(a,b,r),7)]
            values = list(cell([s,t],[g,h],{-1:0,1:2},[(1,table,3)],rows,[((1,),1+w)]))
            assert values == [g*(1+s),g*h*3*(s==t),g*h*5*(s==t)*((b if s>0 else r)>0),
                              g*7*(a>0),h*(1+w)]


def check_rows(rule, color_rule):
    # The folds are over a running refinement and an absorbing mixed state.
    for enable_bits in product((0,1),repeat=3):
        enabled = dict(enumerate(enable_bits))
        for ref in (enabled, dict(enumerate(range(3)))):
            for lab in product(range(3),repeat=3):
                for a,b,z in product(SIGNS, repeat=3):
                    active = ref[lab[0]]==ref[lab[1]]==ref[lab[2]]
                    args = lab,enabled,ref,(a,b,z)
                    assert rule('always',*args)==int(a>0)
                    assert rule('star',*args)==int(active and a>0)
                    use_a = all(enabled[i] for i in lab)
                    assert rule('cube',*args)==int(active and (b if use_a else z)>0)
                    assert color_rule(lab,enabled,b,z)==int(len(set(lab))>1 or (b if use_a else z)<0)
    reward = {(i,j): 3-int(i!=j) for i,j in product(range(3),repeat=2)}
    for a,b in reward:
        assert pair_reward(a,b,reward,1)==2+int(a==b)
    assert private({0:[1,2],1:[1,2]},F(3,2),0)
    assert not private({0:[1,3]},F(3,2),F(1,5))


def check_selector(rule, factor):
    for length in range(7):
        for signs in product(SIGNS,repeat=length):
            parity = (-1)**signs.count(-1)
            for dummy, mark, s, p, goal in product((0,1),(0,1),SIGNS,SIGNS,SIGNS):
                args = dummy,mark,s,signs,p
                expected = p if dummy else parity*(-s)**mark
                assert rule(*args)==expected
                assert sign_energy(5,*args)==-F(1+expected,5)
                assert rule(*args,'pin',goal)==(p if dummy or mark and goal!=s else parity)
            for a,b in product((0,F(1,200000)),repeat=2):
                for s in SIGNS:
                    terms = [({1:a,-1:b},list(range(length))),({1:b,-1:a},[])]
                    assert factor(s,terms,dict(enumerate(signs))) == (
                        1+a*parity+b if s>0 else 1+b*parity+a)


def check_shares(gate, transition):
    for k in range(1,8):
        for v in product(range(2),repeat=k):
            for j in range(k):
                x,w = share(v,2,j)
                assert (not any(w)) == (len(set(v))==1)
                assert tuple(x^z for z in w)==v[:j]+v[j+1:]
                u = list(v)
                u[j] ^= 1
                a,b = share(v,2)
                c,d = share(u,2)
                for s in SIGNS:
                    assert transition(j,s,b)==(s**(a^c),d)
    for vs in product(range(3),repeat=6):
        pairs = [vs[:2],vs[2:4],vs[4:]]
        bad = [x!=y for x,y in pairs]
        u = gate([(-2,(0,1)),(-5,(1,2))],[share(t,3) for t in pairs])
        assert u==sum(bad)-2*int(not any(bad[:2]))-5*int(not any(bad[1:]))


def check_pairs(compiler):
    # Boolean truth tables on three inputs test every Walsh basis sign.
    for values in product((0,1),repeat=8):
        a = dict(zip(product(SIGNS,repeat=3),values))
        m,rows = compiler(a)
        for x in a:
            out = sum(t*prod(x[i] for i in indices)*(1 if gadget==('ZI','IZ','ZZ') else -1)
                      for gadget,indices,t in rows)
            assert out == m*a[x]
            assert all(g in [('ZI','IZ','ZZ'),('XX','ZZ','YY')] for g,_,_ in rows)
    # Coefficients of (1+a t)(1+b t)(1+ab sign T t).
    for e,z in product(SIGNS,repeat=2):
        poly = [0]*4
        for a,b in product(SIGNS,repeat=2):
            c = e*z*a*b
            for j,t in enumerate((1,a+b+c,a*b+b*c+c*a,a*b*c)):
                poly[j] += t
        assert poly==[4,0,0,4*e*z]


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_cell(ordered_cell,bell)
    check_rows(row,colored_cube)
    check_selector(selector,planar)
    check_shares(lifted,probe)
    check_pairs(compile_walsh)
    check_bounds(private,planar,numerical)
    for i in range(1,8):
        g = field_grid(i,F(1,7))
        assert len(g)==i+3 and g[0]==-g[-1]==-F(1,7) and len({v-u for u,v in zip(g,g[1:])})==1
    for a in range(-18,19):
        for b in range(a,19):
            assert secant(-a,0,b,32,1)==(1 if a>=-15 else -1 if b<=15 else 0)

    def unsigned(v):
        m,terms = compile_walsh(v)
        return m,[(('ZI','IZ','ZZ'),s,j) for g,s,j in terms]

    def drop_gate(colors, agree, onsite, bonds, rows, extra):
        return ordered_cell(colors,agree,onsite,bonds,rows,[((),v) for _,v in extra])

    def swapped(kind, labels, enable, refinement, bits):
        a,b,z = bits
        return row(kind,labels,enable,refinement,(a,z,b))

    def first_color(colors, enable, z, shadow):
        return colored_cube(colors[:1],enable,z,shadow)

    def wrong_pin(dummy, mark, spin, ports, secret, mode='signed', target=-1):
        return selector(dummy,mark,spin,ports,secret,mode,-target)

    def missing_port(spin, terms, bonds):
        return planar(spin,[(a,t[1:]) for a,t in terms],bonds)

    def short_gate(energies, bundles):
        return lifted([(e,s[:1]) for e,s in energies],bundles)

    def missed_flip(j, spin, w):
        phase, out = probe(j,spin,w)
        return phase, (out[:-1]+w[-1:] if j==0 else out)

    def mean_only(weights,c,rho):
        # Forget that each private Boltzmann weight must be at least one.
        return all(abs(F(sum(w),len(w)*c)-1) <= rho for w in weights.values())

    def per_sign(spin, terms, bonds):
        # Check the sum at just the current sign.
        return planar(spin,[({i:a[spin] for i in SIGNS},t) for a,t in terms],bonds)

    def omit_incidence(**params):
        return numerical(**(params | dict(incident=())))

    faults = [lambda: check_cell(ordered_cell,lambda x,z: bell(z,x)),
              lambda: check_cell(drop_gate,bell),
              lambda: check_rows(swapped,colored_cube),
              lambda: check_rows(row,first_color),
              lambda: check_selector(wrong_pin,planar),
              lambda: check_selector(selector,missing_port),
              lambda: check_shares(short_gate,probe),
              lambda: check_shares(lifted,missed_flip),
              lambda: check_pairs(unsigned),
              lambda: check_bounds(mean_only,planar,numerical),
              lambda: check_bounds(private,per_sign,numerical),
              lambda: check_bounds(private,planar,omit_incidence)]
    for check in faults:
        try:
            check()
        except AssertionError:
            continue
        raise AssertionError("undetected mutation")
    print("ordered factors, sharing, probes, signed pairs and (O2), (O4), (O5) PASS,",
          len(faults), "mutations rejected")


if __name__=='__main__':
    main()
