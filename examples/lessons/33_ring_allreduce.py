"""第 33 课 · 图解 Ring AllReduce 的每一轮通信"""

n = 4
rows = [[10*r+c+1 for c in range(n)] for r in range(n)]
reference = [sum(col) for col in zip(*rows)]
for phase in range(2):
    for step in range(n-1):
        send = [(r+phase-step)%n for r in range(n)]
        wire = [rows[r][c] for r,c in enumerate(send)]
        for r,c in enumerate(send):
            dest = rows[(r+1)%n]
            dest[c] = dest[c]+wire[r] if phase==0 else wire[r]
        print(phase,step,rows[3])
assert all(row==reference for row in rows)
assert reference==[64,68,72,76]
