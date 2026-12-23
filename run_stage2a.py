import numpy as np
from simulator import Simulator
from main import N, make_inputs, baseline
from stages import position, stage2a_coalesce

A, B = make_inputs()
expected, base = baseline(A, B)

sim = Simulator()
sim.cpu["A"], sim.cpu["B"] = A, B
sim.to_gpu("A")
sim.to_gpu("B")
a, b = sim.gpu["A"].astype(np.float32), sim.gpu["B"].astype(np.float32)
C = np.full((N, N), np.nan, dtype=np.float32)

for bid in range(N * N // 1024):            # 1024 blocks
    for tid in range(1024):
        stage2a_coalesce(tid, bid, a, b, C)
    for w in range(32):                     # count memory trips per warp
        pos = [position(w * 32 + i, bid) for i in range(32)]
        row, col = np.array(pos).T
        sim.access((row * N * 2)[None, :], repeat=N)   # A[row][k]
        sim.access((col * 2)[None, :], repeat=N)       # B[k][col]
        sim.access(((row * N + col) * 2)[None, :])     # write C
sim.compute(N ** 3)
sim.gpu["C"] = C.astype(np.float16)
sim.to_cpu("C")

r = sim.report()
for name, value in r.items():
    print(f"{name}: {value:,}")
for name in ("moves", "total_cycles"):
    print(f"{name} down by {100 * (1 - r[name] / base[name]):.1f}%")
print("result:", "PASS" if np.array_equal(sim.cpu["C"], expected) else "FAIL")