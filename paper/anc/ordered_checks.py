"""Finite checks for the ordered construction."""
from decimal import Decimal, getcontext
from fractions import Fraction as F
from itertools import product, permutations
from functools import lru_cache
from math import prod, factorial

getcontext().prec = 50
D = Decimal

def estimates():
    y = D(160)*D('2.05').exp()*2*(D(2)*D('1e-5')+D('1e-10')+D('1e-18'))
    assert y < D('.051')
    tail = y**9 / (160*(1-y))
    small = D('2.05').exp()*2*D('1e-18')
    assert small/(1-160*small) < D('1e-14')
    assert tail < D('1e-13')
    assert max(D(j)**4*(-D('1.5')*j).exp() for j in range(1,100)) < D(2)
    print('Planar series ratio %.9f, tail from size nine %.6g' % (y,tail))

def parity():
    loops = 0
    for k in range(2,8):
        jumps = (2**(k-1)-1,)+tuple(2**j for j in range(k-1))
        for bits in product((0,1), repeat=k):
            val=0
            for bit,x in zip(bits,jumps):
                if bit: val ^= x
            assert (val == 0) == (len(set(bits))==1)
        for order in permutations(range(k)):
            s=0
            states=[]
            for i in order:
                states.append(s)
                s ^= jumps[i]
            assert s==0 and len(set(states))==k
            loops+=1
    print('Share return, k=2..7, all parity masks and %d ordered loops' % loops)

def odds():
    # Independent finite calculation using a rational matrix power series.
    # Tr exp(-D*(w!=0)+sum v_j X_j) to degree 34 in the entire matrix,
    # with truncated polynomials in a common flip variable through degree k.
    # The parity cancellation is exact at each matrix degree.
    def tr(k,sign):
        n=2**(k-1)
        delta=F(2)
        jumps = [(n-1,sign)]+[(1<<j,1) for j in range(k-1)]
        total=[F(0)]*(k+1)
        for start in range(n):
            a=[[F(int(w==start and j==0)) for j in range(k+1)] for w in range(n)]
            for r in range(35):
                for j in range(k+1):
                    total[j]+=a[start][j]
                b=[[F(0)]*(k+1) for _ in range(n)]
                for w in range(n):
                    for j in range(k+1):
                        if not a[w][j]: continue
                        if w: b[w][j]-=delta*a[w][j]/(r+1)
                        if j<k:
                            for m,t in jumps:
                                b[w^m][j+1]+=t*a[w][j]/(r+1)
                a=b
        return total
    out=[]
    for k in range(2,6):
        u,v=tr(k,1),tr(k,-1)
        assert u[:k]==v[:k] and u[k]>v[k]
        out.append(round(float((u[k]-v[k])/u[0]),8))
    print('Order k trace contrast, matrix Taylor degree 34, D=2, k=2..5',out)

def face():
    # Tiny binary incidence map, including a row relation.
    rows=(3,6,5)
    def d(x):
        return sum((((x & r).bit_count())%2)<<i for i,r in enumerate(rows))
    image=set(map(d,range(8)))
    cases=0
    for zero_slots in range(8):
        for b in image:
            for e in range(8):
                bar=b^d(e)
                v=b^d(zero_slots&e)
                assert v^d(zero_slots&e)==b
                for i,r in enumerate(rows):
                    if r & zero_slots==r: assert not (v^bar)&(1<<i)
                    if r & zero_slots==0: assert not (v^b)&(1<<i)
                cases+=1
        assert sorted((b^d(zero_slots&e),e) for b in image for e in range(8))==sorted(product(image,range(8)))
    print('Local cube-source substitution and multiplicity, %d cases' % cases)

def nested():
    # Three concentric optional shells with distinct collar sizes. An
    # occupied shell is supported away from the next shell. A missing
    # shell contributes background sites. Each has two hole colors.
    size=(5,3,1)
    collar=(3,2,1)
    colors=(0,1)
    d=(F(1),F(7,10))
    def w(i,a,b): return F(1+3*i+2*a+4*b,30+3*i)
    @lru_cache(None)
    def true(i,a):
        if i==3: return F(1)
        return d[a]**(size[i]+collar[i])*true(i+1,a)+sum(
            w(i,a,b)*d[b]**collar[i]*true(i+1,b) for b in colors)
    def activity(i,a,b):
        return w(i,a,b)*d[a]**(-size[i])*(d[b]/d[a])**collar[i]*true(i+1,b)/true(i+1,a)
    tests=0
    for a in colors:
        labels=(-1,0,1)
        for depth in range(3):
            V=sum(size[depth:])+sum(collar[depth:])
            groups={}
            for entry in product(labels,repeat=3-depth):
                pairset=[(i,b) for i,b in enumerate(entry,depth) if b>=0]
                outer=pairset[0] if pairset else None
                val=d[a]**V*prod(activity(i,a,b) for i,b in pairset)
                capped=d[a]**V*prod(min(activity(i,a,b),w(i,a,b)*F(3,2)**size[i]) for i,b in pairset)
                assert capped<=val
                groups[outer]=groups.get(outer,F(0))+val
                tests+=1
            assert sum(groups.values())==true(depth,a)
            for key,got in groups.items():
                if key is None: assert got==d[a]**V
                else:
                    i,b=key
                    ext=sum(size[depth:i])+sum(collar[depth:i])
                    assert got==d[a]**ext*w(i,a,b)*d[b]**collar[i]*true(i+1,b)
    print('Nested contour cancellation including collars, %d fictitious lists' % tests)

def grid():
    # Affine test pressures with arbitrary competing rational offsets.
    total=0
    for b in (1,2,3,4):
        Q=list(product((-1,1),repeat=b))
        gridpoints=list(product(range(b+1),repeat=b))
        for seed in range(11):
            near={}
            for x in gridpoints:
                val=[((j+1)**2*seed)%29 + 4*sum((2*t-b)*s for t,s in zip(x,a)) for j,a in enumerate(Q)]
                near[x]=[a for a,w in zip(Q,val) if max(val)-w<=4]
            for i in range(b):
                projected=[x[:i]+x[i+1:] for x,v in near.items() if len({a[i] for a in v})>1]
                assert len(set(projected))==len(projected)
            assert sum(len(v)==1 for v in near.values())>=(b+1)**(b-1)
            total+=len(gridpoints)
    print('Finite opposing-slope grid, %d points' % total)

def secants():
    # Piecewise affine convex pressures. Exact secant test with deterministic
    # errors attaining both ends of the prescribed interval. score slope 8, pressure slope 32, spacing 1.
    count=0
    for b in range(1,5):
        Q=list(product((-1,1), repeat=b))
        for seed in range(11):
            @lru_cache(None)
            def scores(x):
                return [((j+1)**2*seed)%53 + 8*sum((t-2)*s for t,s in zip(x,a))
                        for j,a in enumerate(Q)]
            def measured(x):
                return 4*max(scores(x)) + (-1)**(sum(x)+seed)
            resolved=0
            for x in product(range(1,b+2),repeat=b):
                count+=1
                label=[]
                for i in range(b):
                    left=x[:i]+(x[i]-1,)+x[i+1:]
                    right=x[:i]+(x[i]+1,)+x[i+1:]
                    plus=measured(x)-measured(left)>-16
                    minus=measured(right)-measured(x)<16
                    assert not (plus and minus)
                    if not (plus or minus): break
                    label.append(1 if plus else -1)
                if len(label)==b:
                    resolved+=1
                    val=scores(x)
                    a=Q.index(tuple(label))
                    gap = 4*(val[a] - max(val[:a]+val[a+1:]))
                    assert gap > F(7*32,16)  # 7cd/16 in pressure units
            assert resolved >= (b+1)**(b-1)
            scores.cache_clear()
    print('Secant search with signed numerical errors, %d points' % count)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("enable assertions")
    for run in (estimates,parity,odds,face,nested,grid,secants): run()

