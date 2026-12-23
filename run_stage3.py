import numpy as np
from simulator import Simulator
from main import N, make_inputs, baseline
from stages import S, stage2b_tile, stage3_double_buffer

A, B = make_inputs()
expected, _ = baseline(A, B)

sim = Simulator()
sim.cpu["A"], sim.cpu["B"] = A, B
sim.to_gpu("A")
sim.to_gpu("B")
a, b = sim.gpu["A"].astype(np.float32), sim.gpu["B"].astype(np.float32)
C = np.zeros((N, N), dtype=np.float32)
copy_cycles = 0.0                       # time spent copying tiles


class Buffer:
    """One pair of tile buffers in Shared memory."""
    def __init__(self, name):
        self.name = name
        self.sA = np.zeros((S, S), dtype=np.float32)
        self.sB = np.zeros((S, S), dtype=np.float32)

    def start_load(self, tile):
        global copy_cycles
        self.tile = tile
        bid, k0 = tile
        row0, col0 = (bid // 8) * S, (bid % 8) * S
        before = sim.move_cycles
        sim.copy_to_shared("sA" + self.name, sim.gpu["A"][row0:row0 + S, k0:k0 + S])
        self.ready = sim.copy_to_shared("sB" + self.name,
                                        sim.gpu["B"][k0:k0 + S, col0:col0 + S])
        copy_cycles += sim.move_cycles - before

    def wait(self):
        sim.wait(self.ready)

    def compute(self):
        assert sim.now >= self.ready, "computing before the tile arrived"
        bid, k0 = self.tile
        for tid in range(1024):
            stage2b_tile(bid, tid, C, a[:, k0:k0 + S], b[k0:k0 + S, :],
                         self.sA, self.sB)
        sim.compute(S ** 3)
        if k0 == N - S:                 # C tile finished: write it back
            r = (bid // 8) * S + np.arange(S)[:, None]
            c = (bid % 8) * S + np.arange(S)[None, :]
            sim.access((r * N + c) * 2)


tiles = [(bid, k0) for bid in range((N // S) ** 2) for k0 in range(0, N, S)]
stage3_double_buffer(Buffer("0"), Buffer("1"), tiles)
sim.gpu["C"] = C.astype(np.float16)
sim.to_cpu("C")

r = sim.report()
for name, value in r.items():
    print(f"{name}: {value:,}")
STAGE2_TOTAL = 1_463_714
hidden = r["move_cycles"] + r["compute_cycles"] - r["total_cycles"]
print(f"total_cycles down from stage 2 by {100 * (1 - r['total_cycles'] / STAGE2_TOTAL):.1f}%")
print(f"tile copy time hidden: {100 * hidden / copy_cycles:.1f}%")
print(f"all move time hidden: {100 * hidden / r['move_cycles']:.1f}%")
print("result:", "PASS" if np.array_equal(sim.cpu["C"], expected) else "FAIL")