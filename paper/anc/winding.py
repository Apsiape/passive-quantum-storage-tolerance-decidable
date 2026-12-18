"""Finite interaction constructors for winding switches, including independent layers.
Slots are named locally. Each type index t is the full record from tiles().
The device argument is a callable returning a fresh iterator. Thus even the
quadratic list can be streamed. The stream key identifies a slice and device. Layer coordinates are implicit.
"""
from itertools import combinations, permutations, product
from math import factorial
from functools import reduce
from operator import xor


def sub(a, b):
    return tuple(i for i in a if i not in b)


def boundary(cell, axes, star):
    """Faces in X(delta edge) or Z(boundary cube). Sites are signed unit shifts."""
    for i in (sub(axes, cell) if star else cell):
        face = tuple(sorted(cell+(i,))) if star else sub(cell, (i,))
        yield (), face
        yield ((i, -1 if star else 1),), face


def cup(monomial, cell):
    """Ordered product of one-forms. Return sum of products of edge reads.
    For a dual current, put the argument p last and collect by its edge."""
    assert len(monomial) == len(cell)
    for a in permutations(cell):
        yield tuple((slot, tuple(sorted(a[:j])), i) for j, (slot, i) in
                    enumerate(zip(monomial, a)))


def d1(slot, cell):
    a, b = cell
    return ((slot, (), a), (slot, (b,), a), (slot, (), b), (slot, (a,), b))


def wedge(x, y, m):
    return sum(((((x >> i) & (y >> j)) ^ ((x >> j) & (y >> i))) & 1) << k
               for k, (i, j) in enumerate(combinations(range(m), 2)))


def pair(t, offset=0):
    return (('left', t, offset), ('right', t, offset))


def primary(types, guards):
    for t in types():
        yield from pair(t)
        for i in range(guards):
            yield ('guard', t, i)


def equations(types, guards, designated=None):
    """Yield name and a fresh monomial stream. Formal offsets 1,2,n are plane bonds."""
    for t in types():
        for r in types():
            if t == r:
                break
            for i, j in product(range(2), repeat=2):
                yield ('cross', t, r, i, j), ((pair(t)[i], pair(r)[j]),)
        for k, j in product(range(guards), range(2)):
            yield ('guard', t, k, j), ((('guard', t, k), pair(t)[j]),)
    for i, step in enumerate((1, 2, 'n')):
        # Print each nonempty color equation once, at its earliest occurrence.
        # At most two colors per tile in the chosen direction.
        def colors(i=i):
            for t in types():
                for side in (1+2*i, 2+2*i):
                    c = t[-1][side]
                    if c is not None:
                        yield c

        def terms(color, i=i, step=step):
            for t in types():
                if t[-1][2+2*i] == color:
                    yield pair(t)
                if t[-1][1+2*i] == color:
                    yield pair(t, step)

        for j, c in enumerate(colors()):
            for k, earlier in enumerate(colors()):
                if k == j:
                    yield ('bond', step, c), terms(c)
                    break
                if earlier == c:
                    break
    if designated is not None:
        def mark():
            yield designated
            yield from marked(types)
        yield ('control', designated), mark()


def marked(types):
    return (pair(t) for t in types() if t[-1][0])


def plaquettes(axes, primaries, polys):
    """A failure bit is the XOR of d1 and every product from the iterator."""
    for ab in combinations(axes, 2):
        for slot in primaries():
            yield ('u', slot, ab), d1(slot, ab), ()
        for j, polynomial in polys():
            def terms(poly=polynomial, cell=ab):
                for monomial in poly:
                    yield from cup(monomial, cell)
            yield ('v', j, ab), d1(('aux', j), ab), terms()


def layout(d):
    """Residual dimensions are independent layer coordinates."""
    assert d >= 5
    axes = tuple(range(6 if d >= 8 else 5))
    for i in combinations(axes, len(axes)-1 if d >= 8 else 3):
        plane = (6, 7) if d >= 8 else sub(axes, i)
        yield axes, i, plane, tuple(range(8 if d >= 8 else 5, d))


def code(axes):
    for i in axes:
        yield 'y', (i,), tuple(boundary((i,), axes, True))
    for c in combinations(axes, 3):
        yield 'z', c, tuple(boundary(c, axes, False))


def switches(d, types, guards):
    """Each primary and auxiliary stream has the indicated slice and device prefix.
    The J streams are XORed into y by the final p slot with base translated to zero."""
    axes = next(layout(d))[0]
    yield 'code', code(axes)
    for _, i, plane, _ in layout(d):
        if d >= 8:
            yield (i, 'main'), plaquettes(i, lambda: iter('ABCD'), lambda: iter(()))
            yield (i, 'J'), cup(('A','B','C','D','p'), i)
            controls = combinations('ABC', 2)
        else:
            def current(cell=i):
                for t in marked(types):
                    yield from cup(t+('p',), cell)
            yield (i, 'J'), current()
            controls = [None]
        for c in controls:
            yield (i, plane, c), plaquettes(i, lambda: primary(types, guards),
                                            lambda c=c: equations(types, guards, c))


def stack(omit, slots, polys, target):
    """Row slot = (name, integer offset). Mixed offsets in the same stack are legal."""
    axes = sub(tuple(range(4)), (omit,))
    assert len(axes) == 3
    # Validation and each plaquette need separate passes over the same finite data.
    slots = tuple(slots)
    polys = tuple(tuple(tuple(term) for term in poly) for poly in polys)
    target = tuple(tuple(term) for term in target)
    for poly in polys+(target,):
        for u, v in poly:
            assert u != v and all(t[0] in slots and isinstance(t[1], int) for t in (u,v))
    yield 'checks', plaquettes(axes, lambda: ((s, 0) for s in slots), lambda: enumerate(polys))
    yield 'J', (term for mon in target for term in cup(tuple(mon)+('p',), axes))


def check_algebra(multiply, pairmap, boundary_op):
    for m in (3, 4, 5):
        for x, y in product(range(1 << m), repeat=2):
            w = pairmap(x, y, m)
            assert (w == 0) == (x == y or not x or not y)
            for k, (a,b) in enumerate(combinations(range(m), 2)):
                det = ((x >> a) % 2)*((y >> b) % 2)-((x >> b) % 2)*((y >> a) % 2)
                assert ((w >> k) & 1) == det % 2
            if w:
                assert all(not (pairmap(x,z,m) == pairmap(y,z,m) == 0)
                           for z in range(1, 1 << m))
    for dim in (4,5,6):
        axes = tuple(range(dim))
        for star, degree in ((True,1),(False,3)):
            for cell in combinations(axes,degree):
                support = list(boundary_op(cell, axes, star))
                expected = set()
                for f in combinations(axes, 2):
                    diff = set(cell)^set(f)
                    if len(diff)==1:
                        expected |= {((),f), (((diff.pop(), -1 if star else 1),),f)}
                assert len(support) == len(expected) and set(support) == expected
        for size in (2, 3, 5):
            for cell in combinations(axes,size):
                paths = list(multiply(tuple(range(size)),cell))
                assert len(set(paths)) == len(paths) == factorial(size)
                for path in paths:
                    visited = set()
                    for j, (s, pos, ax) in enumerate(path):
                        assert j == s and set(pos) == visited and ax not in visited
                        visited.add(ax)
                    assert visited == set(cell)
                if size==2:
                    assert set(d1(0, cell)) == {(0,base,ax) for path in paths for s,base,ax in path}


def check_equations(emit):
    # In each direction enumerate absent and two unequal colors at each end.
    # Different directions are disjoint sums. Two types test all cross slots,
    # a third tests repetition of a color and the complete cross list.
    for direction, offset in enumerate([1, 2, 'n']):
        for entries in product([None,1,2],repeat=4):
            def types():
                for j in range(3):
                    p = [j != 1]+[None]*6
                    p[1+2*direction:3+2*direction] = entries[2*(j%2):2*(j%2)+2]
                    yield (j,tuple(p))
            ts = list(types())
            for designated in [None,('A','C')]:
                got = [(k,tuple(v)) for k,v in emit(types,2,designated)]
                rows = dict(got)
                colors = set(entries)-{None}
                assert len(got)==len(rows)==24+len(colors)+(designated is not None)
                for j,t in enumerate(ts):
                    for side in (0,1):
                        for g in (0,1):
                            assert rows['guard', t,g,side] == ((('guard',t,g),pair(t)[side]),)
                        for r in ts[:j]:
                            for a in (0,1):
                                assert rows['cross',t,r,side,a] == ((pair(t)[side],pair(r)[a]),)
                for col in colors:
                    expect = [pair(t, offset if h==0 else 0) for j,t in enumerate(ts)
                              for h in (0,1) if entries[2*(j%2)+h]==col]
                    actual = rows['bond',offset,col]
                    assert len(expect)==len(actual) and set(actual)==set(expect)
                if designated:
                    assert rows['control',designated]==(designated,pair(ts[0]),pair(ts[2]))


def test_layout(design):
    for d in range(5,11):
        items = list(design(d))
        q, h = (6,5) if d>=8 else (5,3)
        assert {i for _,i,_,_ in items} == set(combinations(range(q),h))
        for a,i,p,t in items:
            assert a == tuple(range(q)) and len(set(p)) == 2
            assert not set(i)&set(p) and set(t) == set(range(8 if d>=8 else 5,d))
            assert set(p) == (set(a)-set(i) if q==5 else {6,7})
    for j in range(4):
        data = (('a',0),('b',1))
        (_,checks),(_,current) = stack(j, 'ab', [(data,)], [data])
        table = [(t,len(u),len(list(v))) for t,u,v in checks]
        expected_current = list(current)
        assert len(table)==9 and sum(x[2] for x in table)==6 and len(expected_current)==6
        (_,checks),(_,current) = stack(j, iter('ab'), iter([iter([data])]), iter([data]))
        assert [(t,len(u),len(list(v))) for t,u,v in checks] == table
        assert list(current) == expected_current


def test_printed_list():
    # Minimal alphabet with one port of each kind, complementary endpoints
    # and exactly one marked type. Use the actual streams in both dimensions.
    def types():
        yield ('mark',(True,None,1,None,1,None,1))
        yield ('other',(False,1,None,1,None,1,None))
    for d in (5,8):
        q, h = (6,5) if d>=8 else (5,3)
        printed = dict(switches(d,types,1))
        axes = tuple(range(q))
        expected_code = [('y',(j,),tuple(boundary((j,),axes,True))) for j in axes]
        expected_code += [('z',c,tuple(boundary(c,axes,False))) for c in combinations(axes,3)]
        assert list(printed.pop('code')) == expected_code
        for axes,i,plane,_ in layout(d):
            count = h*(h-1)//2
            monomials = list(printed.pop((i,'J')))
            assert len(monomials)==factorial(h)
            expected = ('A','B','C','D') if d==8 else pair(next(types()))
            assert set(monomials) == set(cup(expected+('p',), i))
            if d==8:
                assert len(list(printed.pop((i,'main'))))==4*count
            for c in (combinations('ABC',2) if d==8 else [None]):
                u, v = 0, 0
                for key,entries,poly in printed.pop((i,plane,c)):
                    name = key[1] if key[0]=='u' else ('aux',key[1])
                    assert entries == d1(name, key[2])
                    n = len(list(poly))
                    if key[0]=='u':
                        u += 1
                        assert not n
                    else:
                        v += 1
                        assert n == (4 if key[1][0] in ('bond','control') else 2)
                assert u==6*count and v==(11+int(d==8))*count
        assert not printed


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_algebra(cup, wedge, boundary)
    check_equations(equations)
    test_layout(layout)
    test_printed_list()

    def short(*args):
        return iter(list(cup(*args))[1:])

    def unguarded(*args):
        return ((k, v) for k,v in equations(*args) if k[0] != 'guard')

    def missing(d):
        return iter(list(layout(d))[1:])

    for mutation in (lambda: check_algebra(short, wedge, boundary),
                     lambda: check_equations(unguarded), lambda: test_layout(missing)):
        try:
            mutation()
        except AssertionError:
            continue
        raise AssertionError("mutation survived")
    print("cell paths, wedges, port equations, slices and stacks PASS, 3 mutations rejected")
