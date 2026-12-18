"""Finite checks for the sign-blind construction."""
from itertools import product
from fractions import Fraction as F
from math import prod
from collections import Counter
from random import Random

rng = Random(914)
def signs(n):
    return product((-1,1), repeat=n)

def subsets(n):
    return range(1<<n)

def ids(mask,n):
    return [i for i in range(n) if mask>>i&1]

def sub(m):
    original=m
    while True:
        yield m
        if not m:
            break
        m = (m-1)&original

def parity_check():
    checked=0
    for n in range(1,6):
        for _ in range(30):
            cols=[rng.choice([c for c in range(1,1<<n) if c.bit_count()<=2]) for _ in range(n+2)]
            mark=rng.randrange(1<<n)
            spin=rng.randrange(1<<n)
            parity=mark & (~spin)
            hist=Counter()
            for z in subsets(len(cols)):
                u=parity
                for i in ids(z,len(cols)):
                    u ^= cols[i]
                hist[u]+=1
            comps=[]
            todo=(1<<n)-1
            while todo:
                a=todo&-todo
                for _ in range(n):
                    for c in cols:
                        if a&c:
                            a|=c
                todo ^= a
                if not any(c&a and c.bit_count()==1 for c in cols):
                    comps.append(a)
            for u in subsets(n):
                assert hist[u] == (1<<(len(cols)-n))*prod(1+(-1)**((u^parity)&c).bit_count() for c in comps)
                checked+=1
    print('port fibre comparisons',checked)

def interpolation():
    cases=0
    # Exact rational equality interpolation and signed parity for overlapping polymers on a path.
    for n in range(1,6):
        for f in subsets(n):
            coeffs=[(-1)**i*(i+1) for i in range(n)]
            def w(y,u):
                # Poly with compatible sets of singleton activities.
                p,q=F(1),F(1)
                for i in range(n):
                    a=F(coeffs[i]*(1+((y>>i)&1))*u[i],10000)
                    p,q=q,q+p*a
                return q
            def transform(b,u):
                return sum((-1)**((b^v).bit_count())*7**v.bit_count()*w(v,u) for v in sub(b))/6**b.bit_count()
            u0=tuple(rng.choice([-1,1]) for _ in range(n))
            assert sum(6**b.bit_count()*transform(b,u0) for b in sub(f))==7**f.bit_count()*w(f,u0)
            num=F(0)
            for u in signs(n):
                c=transform(f,u)
                assert c>0
                num+=prod(u)*c*prod(3 if i==1 else 1 for i in u)
            assert num>0
            cases+=1
    print('exact bond interpolation and signed parity instances',cases)

def datatest():
    # CSS toy square. One weight-four star, three dependent even Z rows.
    n=4
    zrows=(3,12,15)
    def synd(s):
        return tuple((s&r).bit_count()%2 for r in zrows)
    kset={(x,z) for x in subsets(n) for z in subsets(n) if not any(synd(x)) and z.bit_count()%2==0}
    assert len(kset)==1<<(2*n-3)
    trials=0
    for a,b,m in product(subsets(n),repeat=3):
        d=a^b
        av=a^(m&d)
        bv=b^(m&d)
        assert av^bv==d
        for q,r in enumerate(zrows):
            if m&r in (0,r):
                assert synd(av)[q]==synd(b if m&r else a)[q]
        # Complementing initial spins, swapping both sources, then any common error.
        e=rng.randrange(16)
        target=m^rng.randrange(16)
        reverse=15^target
        for q,r in enumerate(zrows):
            if target&r in (0,r):
                assert synd((a if not target&r else b)^e)[q]==synd((b if not reverse&r else a)^e)[q]
        # Minimum local simultaneous solve matches every fully minus row.
        sol=min(c for c in subsets(n) if c&m==c and all(not (r&m==r) or not ((c^d)&r).bit_count()%2 for r in zrows))
        assert sol & ~m == 0
        corrected = synd(a ^ sol ^ e)
        for q, r in enumerate(zrows):
            if m & r == r:
                assert corrected[q] == synd(b ^ e)[q]
            elif m & r == 0:
                assert corrected[q] == synd(a ^ e)[q]

        trials+=1
    print('CSS counting and conditional solve cases',trials)

def eye(n):
    return [[float(a==b) for b in range(n)] for a in range(n)]

def scale(a,u):
    return [[v*u for v in r] for r in a]

def add(a,b):
    return [[x+y for x,y in zip(r,s)] for r,s in zip(a,b)]

def mul(a,b):
    bt=list(zip(*b))
    return [[sum(x*y for x,y in zip(r,c)) for c in bt] for r in a]

def ex(a):
    t=eye(len(a))
    res=t
    for j in range(1,41):
        t=scale(mul(t,a),1/j)
        res=add(res,t)
    return res

def norm(a):
    return max(sum(map(abs,r)) for r in a)

def pos(a):
    # Hermitian positive definiteness by Schur complements.
    while a:
        assert a[0][0]>1e-11
        assert max(abs(r[0]-x) for r,x in zip(a,a[0]))<1e-10
        a=[[a[i][j]-a[i][0]*a[0][j]/a[0][0] for j in range(1,len(a))] for i in range(1,len(a))]

def masktest():
    n=4
    d=2**n
    h=[[0.]*d for _ in range(d)]
    for i in range(d):
        h[i][i]=sum(.18*(-1)**(((i>>k)^(i>>(k+1)))&1) for k in range(n-1))+.13*(-1)**(i&1)
    p=.025
    def v(s):
        a=[[0.]*d for _ in range(d)]
        for k in ids(s,n):
            for i in range(d):
                a[i][i^(1<<k)]=.001*(-1)**k
        return a
    half=ex(scale(h,.5))
    neg=ex(scale(h,-.5))
    raw=[mul(mul(half,ex(scale(add(h,v(s)),-1))),half) for s in subsets(n)]
    c=[]
    for s in subsets(n):
        a=scale(eye(d),0)
        for z in sub(s):
            a=add(a,scale(raw[z],(-1)**((z^s).bit_count())))
        c.append(a)
    sep=norm(add(c[9],scale(mul(c[1],c[8]),-1)))
    assert sep<1e-12
    total=scale(eye(d),0)
    for m in subsets(n):
        a=scale(eye(d),0)
        for s in sub(m):
            a=add(a,scale(c[s],p**(-s.bit_count())))
        pos(a)
        w=scale(mul(mul(neg,a),neg),p**m.bit_count()*(1-p)**(n-m.bit_count()))
        pos(w)
        total=add(total,w)
    err=norm(add(total,scale(ex(scale(add(h,v(15)),-1)),-1)))
    assert err<1e-11
    print('positive operator masks',1<<n,'sum error %.3g, separated error %.3g'%(err,sep))

def repeat():
    ntest=0
    for k in range(1,6):
        for root in range(k):
            masks=[(1<<i) if i!=root else ((1<<k)-1)^(1<<root) for i in range(k)]
            for occ in subsets(k):
                w=0
                for j in ids(occ,k):
                    w^=masks[j]
                assert (w==0)==(occ in (0,(1<<k)-1))
                if w==0 and occ:
                    assert occ>>root&1
                ntest+=1
    # k-share single-bundle transfer matrices in two logical spin sectors
    for k in range(1,5):
        d=1<<(k-1)
        def part(v,s):
            mat=scale(eye(d),-.7)
            mat[0][0]=.2
            for i in range(d):
                mat[i][i^(d-1)]-=s*v
                for j in range(k-1):
                    mat[i][i^(1<<j)]+=v
            a=ex(mat)
            return sum(a[i][i] for i in range(d))
        ratio=[]
        for v in (.04,.02):
            diff=part(v,-1)-part(v,1)
            assert diff>0
            ratio.append(diff/v**k)
        assert abs(ratio[0]/ratio[1]-1)<.01
    print('protected-share return tests',ntest,'and order-k tilt tests',4)

def switch():
    # Signs z0,z1,z2,z3 and two order spins. In the broken picture
    # z3 replaces z0 at the end of the triangle. Use a general X-diagonal
    # perturbation with many-body terms linking bits.
    biases=[]
    for linked in (False, True):
        for trial in range(3):
            size=64
            mat=scale(eye(size),0)
            for j in range(size):
                bits=[(-1)**(j>>i&1) for i in range(6)]
                s,t,x,y,z,w=bits
                end=x if linked else w
                mat[j][j]=-.61*s*x*y+.51*y*z+.71*z*end+.37*s*t
            for word in range(1,size):
                d=rng.uniform(-.001,.001)
                for j in range(size):
                    mat[j][j^word]+=d
            # Sparse matrix-vector expansion would also work. Take the
            # diagonal of the exponential by 7 squarings.
            a=scale(mat,1/128)
            v=eye(size)
            e=eye(size)
            for i in range(1,9):
                v=scale(mul(v,a),1/i)
                e=add(e,v)
            for _ in range(7):
                e=mul(e,e)
            totals=[sum(e[j][j] for j in range(b,size,4)) for b in range(4)]
            for pair in [(1,2),(3,0)]:
                bias=totals[pair[0]]/totals[pair[1]]-1
                if linked:
                    assert bias>.1
                    biases.append(bias)
                else:
                    assert abs(bias)<1e-11
    print('transverse triangle traces: 6 broken comparisons and 6 matched, minimum matched odds gain %.6f'%min(biases))

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("enable assertions")
    parity_check()
    interpolation()
    datatest()
    masktest()
    repeat()
    switch()

