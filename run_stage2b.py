import numpy as np
from simulator import Simulator
from main import N, make_inputs, baseline
from stages import S, tile_position, stage2b_tile

A, B = make_inputs()
expected, base = baseline(A, B)

sim = Simulator()
sim.cpu["A"], sim.cpu["B"] = A, B
sim.to_gpu("A")
sim.to_gpu("B")
a, b = sim.gpu["A"].astype(np.float32), sim.gpu["B"].astype(np.float32)
C = np.zeros((N, N), dtype=np.float32)
sA = np.zeros((S, S), dtype=np.float32)
sB = np.zeros((S, S), dtype=np.float32)

for bid in range((N // S) ** 2):
    row0, col0 = (bid // 8) * S, (bid % 8) * S
    for k0 in range(0, N, S):
        # count the two tile copies (fp16 data)
        sim.wait(sim.copy_to_shared("sA", sim.gpu["A"][row0:row0 + S, k0:k0 + S]))
        sim.wait(sim.copy_to_shared("sB", sim.gpu["B"][k0:k0 + S, col0:col0 + S]))
        for tid in range(1024):
            stage2b_tile(bid, tid, C, a[:, k0:k0 + S], b[k0:k0 + S, :], sA, sB)
        sim.compute(S ** 3)
    # write this tile of C back to GPU memory
    r_idx = row0 + np.arange(S)[:, None]
    c_idx = col0 + np.arange(S)[None, :]
    sim.access((r_idx * N + c_idx) * 2)

# check Shared bank conflicts (the pattern is the same for every block and k)
for w in range(32):
    pos = [tile_position(w * 32 + i) for i in range(32)]
    for j in range(4):
        rows = np.array([p[0][j] for p in pos])
        cols = np.array([p[1][j] for p in pos])
        sim.shared_access((rows * S * 2)[None, :])  # sA[row][k]
        sim.shared_access((cols * 2)[None, :])      # sB[k][col]

sim.gpu["C"] = C.astype(np.float16)
sim.to_cpu("C")

r = sim.report()
for name, value in r.items():
    print(f"{name}: {value:,}")
for name in ("moves", "total_cycles"):
    print(f"{name} down by {100 * (1 - r[name] / base[name]):.2f}%")
print("result:", "PASS" if np.array_equal(sim.cpu["C"], expected) else "FAIL")