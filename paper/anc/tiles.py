"""Factored tile table. Integers 4,1,2 denote the left, input, work masks.
Run directly for finite checks. Use tiles() as a lazy iterator, never a list.
"""
from itertools import product
from collections import deque


def interpreter():
    # Instructions are (register, next) or (register, zero, positive).
    # Register -1 is a halt.
    code, labels = [], {}

    def label(name):
        labels[name] = len(code)

    def emit(*args):
        code.append(tuple(len(code)+1 if a is None else a for a in args))

    def move(src, dst=None, then=None):
        i = len(code)
        emit(src, then if then is not None else i+1+(dst is not None),
             i+(dst is not None))
        if dst is not None:
            emit(dst, i)

    def pop(dst=None):
        # The cursor contains 2^v(2w+1). Count v, retain w.
        i = len(code)
        end = i+5+(dst is not None)
        emit(5, i+3, None)
        emit(5, end, None)
        emit(6, i)
        move(6, 5, i if dst is None else i+5)
        if dst is not None:
            emit(dst, i)
        move(6, 5)

    label('fetch')
    emit(0, 3, None)
    emit(5, None)
    emit(6, 0)
    move(6, 0)
    label('seek')
    emit(1, 'read', None)
    for _ in range(2):
        pop()
    # Third skip rejoins seek without a jump instruction.
    pop()
    code[-2] = (6, 'seek', code[-2][2])
    label('read')
    for r in (7, 8, 9):
        pop(r)
    move(5)
    for op in range(7):
        emit(7, 'op'+str(op), None if op < 6 else 'op0')
    label('op0')
    emit(-1)
    for op in range(1, 7):
        label('op'+str(op))
        reg = 2+(op-1) % 3
        if op <= 3:
            emit(reg, 'A')
        else:
            emit(reg, 'A', 'B')
    for name, a, b in [('A', 8, 9), ('B', 9, 8)]:
        label(name)
        move(b)
        move(a, 1, 'fetch')
    return tuple(tuple(labels.get(z, z) for z in ins) for ins in code)


PROGRAM = interpreter()


def start(prefix=0):
    return ('write', prefix, 0) if prefix else ('offset', 0, 0)


def step(q, symbol, program=PROGRAM):
    phase, i, left = q
    if phase == 'write':
        return symbol | 1, 1, (('write', i-1, 0) if i > 1 else ('home', 0, 0))
    if phase == 'home':
        if symbol & 4:
            return symbol, 0, ('offset', i, max(0, program[i][0]-1))
        return symbol, -1, q
    ins = program[i]
    reg = ins[0]
    if reg == -1:
        return symbol, 0, q
    mask, stride = (1, 1) if reg == 0 else (2, 9)
    if left:
        return symbol, (-1 if phase == 'back' else 1), (phase, i, left-1)
    if phase == 'back':
        return symbol & ~mask, 0, ('home', ins[2], 0)
    if symbol & mask:
        return symbol, 1, ('scan', i, stride-1)
    if len(ins) == 2:
        return symbol | mask, 0, ('home', ins[1], 0)
    if phase == 'offset':
        return symbol, 0, ('home', ins[1], 0)
    return symbol, -1, ('back', i, stride-1)


def accept(q):
    return q is not None and q[0] == 'offset' and PROGRAM[q[1]][0] == -1


def states(prefix=0, transition=step):
    todo, seen = deque([start(prefix)]), set()
    while todo:
        q = todo.popleft()
        if q not in seen:
            seen.add(q)
            for s in range(8):
                todo.append(transition(q, s)[2])
    return sorted(seen)


# A tape letter is (symbol, head state or None). None alone is the sentinel.
def update(triple, transition=step):
    x = triple[1][0]
    h = None
    for a, letter in enumerate(triple):
        if letter is None or letter[1] is None:
            continue
        w, direction, state = transition(letter[1], letter[0])
        if a == 1:
            x = w
            if triple[1+direction] is None:
                return None
        if a+direction == 1:
            h = state
    return x, h


# Bottom scan. Return incoming flag, outgoing flag, long-out and long-in.
def bottom(column, letter, prefix=0):
    if prefix:
        if letter == ((4, start(prefix)) if column == 'L' else (0, None)):
            yield None, None, False, False
    elif column == 'L' and letter == (5, start()):
        yield None, 'U', True, False
    elif column == 'M':
        if letter == (1, None):
            yield 'U', 'U', False, False
        if letter == (0, None):
            yield 'U', 'A', False, True
            yield 'A', 'A', False, False
    elif column == 'R' and letter == (0, None):
        yield 'A', None, False, False


def edges(x, alphabet):
    a, b, c = alphabet
    before = [None] if x == a else [a, b]
    after = [None] if x == c else [b, c]
    # For R (T), the predecessor is necessarily M. Likewise L (B).
    if x == c:
        before = [b]
    if x == a:
        after = [b]
    return product(before, after)


def ports(column, row, triple, prefix=0):
    """Yield (mark,W,E,S,N,long-in,long-out). None is an unused port."""
    l, x, r = triple
    if (l is None) != (column == 'L') or (r is None) != (column == 'R'):
        return
    if x is None or sum(z is not None and z[1] is not None for z in triple) > 1:
        return
    if row == 'T' and column == 'L' and not accept(x[1]):
        return
    y = update(triple)
    if y is None:
        return
    flags = bottom(column, x, prefix) if row == 'B' else [(None, None, False, False)]
    for u, v, outp, inp in flags:
        for a, b in edges(column, 'LMR'):
            for c, d in edges(row, 'BMT'):
                yield (column == 'L' and row == 'B',
                       a and (a, column, row, l, x, u), b and (column, b, row, x, r, v),
                       c and (c, row, column, x), d and (row, d, column, y),
                       inp or None, outp or None)


def tiles(prefix=0):
    """Finite type stream. A type includes its local choices, even if ports coincide."""
    heads = states(prefix)
    for col, row in product('LMR', 'BMT'):
        idx = [j for j in range(3) if j == 1 or (j == 0 and col != 'L')
               or (j == 2 and col != 'R')]
        for pos in [None]+idx:
            for h in ([None] if pos is None else heads):
                for tape in product(range(8), repeat=len(idx)):
                    t = [None]*3
                    for j, letter in zip(idx, tape):
                        t[j] = (letter, h if j == pos else None)
                    for p in ports(col, row, tuple(t), prefix):
                        yield col, row, tuple(t), p


def check_step(transition, prefix):
    for phase, pc, n in states(prefix):
        for s in range(8):
            q = (phase, pc, n)
            u, d, p = transition(q, s)
            assert 0 <= u < 8 and (s ^ u) & 4 == 0 and d in (-1, 0, 1)
            if phase == 'write':
                assert (u, d) == (s | 1, 1)
                assert p == (('home', 0, 0) if pc == 1 else ('write', pc-1, 0))
                continue
            ins = PROGRAM[pc]
            r = ins[0]
            if phase == 'home':
                assert u == s and d == (0 if s >= 4 else -1)
                assert p == (q if s < 4 else ('offset', pc, (r-1 if r > 0 else 0)))
            elif r < 0:
                assert (u, d, p) == (s, 0, q) and accept(q)
            elif n > 0:
                assert (u, d, p) == (s, -1 if phase == 'back' else 1, (phase, pc, n-1))
            else:
                bit, delay = (2, 8) if r else (1, 0)
                if phase == 'back':
                    assert u == s-(s & bit) and d == 0 and p == ('home', ins[-1], 0)
                elif s & bit:
                    assert (u, d, p) == (s, 1, ('scan', pc, delay))
                elif len(ins) == 2:
                    assert (u, d, p) == (s+bit, 0, ('home', ins[1], 0))
                elif phase == 'scan':
                    assert (u, d, p) == (s, -1, ('back', pc, delay))
                else:
                    assert (u, d, p) == (s, 0, ('home', ins[1], 0))


def check_malformed(rule, prefix):
    # For each sentinel/head pattern, one symbol and one head label suffice
    # to exercise the two structural filters. Include a missing central letter.
    n = 0
    letters = (None, (0, None), (0, start(prefix)))
    for col, row in product('LMR', 'BMT'):
        for t in product(letters, repeat=3):
            present = tuple(j for j in range(3) if t[j] is not None)
            required = {'L': (1,2), 'M': (0,1,2), 'R': (0,1)}[col]
            if present != required or t.count(letters[2]) > 1:
                assert not list(rule(col, row, t, prefix))
                n += 1
    return n


def check_table(rule, prefix):
    # Head labels enter the filters through start, acceptance and action only.
    # Test all raw symbols and all head positions, retaining one representative
    # per action at each scanned symbol (the output state is a copied label).
    reps = {}
    for s, q in product(range(8), states(prefix)):
        u, d, _ = step(q, s)
        reps[s, u, d, q == start(prefix), accept(q)] = q
    by_s = [[q for (z, *rest), q in reps.items() if z == s] for s in range(8)]
    cases = 0
    for col in 'LMR':
        for a, b, c in product([None] if col == 'L' else range(8), range(8),
                               [None] if col == 'R' else range(8)):
            letters = (a, b, c)
            choices = [(1, None)]+[(i, q) for i, s in enumerate(letters)
                                    if s is not None for q in by_s[s]]
            for i, q in choices:
                t = tuple(None if s is None else (s, q if j == i else None)
                          for j, s in enumerate(letters))
                x = t[1]
                u, d, p = (b, 0, None) if q is None else step(q, letters[i])
                ok = not (i == 1 and letters[i+d] is None)
                expected = (u if i == 1 else b, p if i+d == 1 else None)
                assert update(t) == (expected if ok else None)
                for row in 'BMT':
                    cases += 1
                    got = list(rule(col, row, t, prefix))
                    flags = [(None, None, None, None)]
                    if row == 'B':
                        if prefix:
                            flags *= int(x == ((4, start(prefix)) if a is None else (0, None)))
                        else:
                            flags = {
                                ('L', (5, start())): [(None, 'U', None, True)],
                                ('M', (1, None)): [('U', 'U', None, None)],
                                ('M', (0, None)): [('U', 'A', True, None), ('A', 'A', None, None)],
                                ('R', (0, None)): [('A', None, None, None)]
                            }.get((col, x), [])
                    if not ok or row == 'T' and a is None and not accept(x[1]):
                        flags = []
                    def neighbors(k):
                        return ([('L', 'M'), ('L', 'R'), ('M', 'M'), ('M', 'R')]
                                if k == 'M' else [(None, 'M')] if k in 'LB' else [('M', None)])
                    want = set()
                    for (l, r), (v, w), (f, g, j, k) in product(neighbors(col), neighbors(row), flags):
                        v = 'B' if v == 'L' else v
                        w = 'T' if w == 'R' else w
                        want.add((row+col == 'BL',
                                  l and (l, col, row, t[0], x, f), r and (col, r, row, x, t[2], g),
                                  v and (v, row, col, x), w and (row, w, col, expected), j, k))
                    assert len(got) == len(want) and set(got) == want
    return cases


def simulate(n, prefix, limit):
    tape = {i: 1 for i in range(n)}
    tape[0] = tape.get(0, 0) | 4
    head, q = 0, start(prefix)
    for _ in range(limit):
        if accept(q):
            return head == 0
        tape[head], d, q = step(q, tape.get(head, 0))
        head += d
        assert head >= 0
    return False


def reject(check, faulty):
    try:
        check(faulty, 0)
    except AssertionError:
        return
    raise AssertionError("mutation survived")



def encode(program, tail=0):
    for op, a, b in reversed(program):
        for field in (b, a, op):
            assert field >= 0
            tail = (2*tail+1) << field
    return tail


def accepting_picture(n, prefix, width=72):
    """Build the example row by row, using the actual tile filters."""
    tape = [int(not prefix and j<n) for j in range(width)]
    tape[0] |= 4
    h, q, below = 0, start(prefix), None
    cols = 'L'+'M'*(width-2)+'R'
    for time in range(20000):
        row = 'T' if accept(q) else 'B' if not time else 'M'
        new, d, state = step(q, tape[h])
        up = 'T' if accept(state) else 'M'
        letters = [None]+[(x, q if j==h else None) for j,x in enumerate(tape)]+[None]
        side, north, send, receive = None, [], [], []
        for j, col in enumerate(cols):
            def match(p):
                return (p[1]==side and (j==width-1 or p[2][1]==cols[j+1])
                        and (below is None or p[3]==below[j]) and (row=='T' or p[4][1]==up))
            p, = [p for p in ports(col,row,letters[j:j+3],prefix) if match(p)]
            assert p[0] == (time==0 and j==0)
            side = p[2]
            north.append(p[4])
            if p[5]:
                receive.append(j)
            if p[6]:
                send.append(j)
        assert side is None
        assert send == ([] if time or prefix else [0])
        assert receive == [j+n for j in send]
        if row=='T':
            assert h==0 and not any(north)
            return time+1
        tape[h], h, q, below = new, h+d, state, north
        assert 0 <= h < width
    raise AssertionError('missing acceptance in example')


def check_dispatch():
    # Exercise every valid opcode, both test exits and two skip lengths.
    for op, positive, address in product(range(7), range(2), range(3)):
        inst = [(0,0,0)]*3
        inst[address] = (op,0,1)
        n = encode(inst)
        # Run only the fetching and dispatch of the chosen instruction.
        v, pc = [n,address,positive,positive,positive]+[0]*5, 0
        expected = v[:]
        for _ in range(40*n+1000):
            r, *dst = PROGRAM[pc]
            if r == -1:
                assert op==0
                break
            if len(dst)==1:
                v[r] += 1
                pc = dst[0]
            elif v[r]:
                v[r] -= 1
                pc = dst[1]
            else:
                pc = dst[0]
            if pc==0 and v[0]==n:
                assert op>0
                j = 2+(op-1)%3
                expected[1] = int(op>3 and positive)
                expected[j] = positive+1 if op<=3 else 0
                assert v == expected
                break
        else:
            raise AssertionError('missing return from instruction')


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_dispatch()
    for prefix in (0, 7):
        check_step(step, prefix)
        print("malformed windows rejected", check_malformed(ports, prefix))
        # Sample the lazy stream separately from the window enumeration.
        record = next(tiles(prefix), None)
        assert record is not None
        col, row, t, p = record
        assert (col, row) == ('L','B') and t[1] == (4 if prefix else 5, start(prefix))
        assert p in list(ports(col, row, t, prefix))
        print("prefix", prefix, "states", len(states(prefix)), "table cases", check_table(ports, prefix))
        print("example height", accepting_picture(7,prefix))

    def broken(q, s):
        u, d, p = step(q, s)
        return u & 3, d, p

    def missing(*args):
        for p in ports(*args):
            yield p[:-1]+(None,)

    reject(check_step, broken)
    reject(check_table, missing)
    # (0,0,0) halts. (1,0,0) loops. (4,1,0),(0,0,0) branches to halt.
    assert encode([(4,1,0),(0,0,0)]) == 2000
    assert simulate(7, 0, 10000) and simulate(0, 7, 10000)
    assert not simulate(14, 0, 50000)
    # Exercise a longer instruction sequence on the primitive machine.
    v, pc = [2000]+[0]*9, 0
    for _ in range(200000):
        r, *dst = PROGRAM[pc]
        if r < 0:
            break
        if len(dst) == 1:
            v[r] += 1
            pc = dst[0]
        else:
            pc = dst[int(v[r] > 0)]
            v[r] = max(0, v[r]-1)
    assert PROGRAM[pc] == (-1,) and v[0] == 2000
    print(len(PROGRAM), "instructions. Machine and tile mutations rejected. PASS")


if __name__ == '__main__':
    main()
