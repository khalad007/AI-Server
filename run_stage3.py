"""Stage 3: compute while PCIe transfers, tile copies and C write-back run."""
import numpy as np
from simulator import Simulator, PCIE_BW, PCIE_LAT, HBM_BW, HBM_LAT, LINE, SMS
from main import N, make_inputs, baseline
from stages import S, stage2b_tile, stage3_double_buffer

A, B = make_inputs()
expected, _ = baseline(A, B)

sim = Simulator()
sim.cpu["A"], sim.cpu["B"] = A, B
sim.gpu["A"] = np.zeros_like(A)
sim.gpu["B"] = np.zeros_like(B)
sim.cpu["C"] = np.zeros_like(A)
C = np.zeros((N, N), dtype=np.float32)

PARTS = ("PCIe transfers", "Tile copies", "Writing C")
total = dict.fromkeys(PARTS, 0.0)    # time each kind of move takes
exposed = dict.fromkeys(PARTS, 0.0)  # time the computation waits for it
pcie_free = 0.0                      # PCIe has its own copy engine
last_write = last_download = 0.0


def pcie(nbytes, after=0.0):
    """Start a PCIe transfer without waiting. Returns its finish time."""
    global pcie_free
    cycles = PCIE_LAT + nbytes / PCIE_BW
    pcie_free = max(sim.now, pcie_free, after) + cycles
    total["PCIe transfers"] += cycles
    sim.move_cycles += cycles
    sim.bytes_moved += nbytes
    sim.trips += 1
    return pcie_free


def stall(part, until):
    """Wait until the given time and record who we waited for."""
    exposed[part] += max(0.0, until - sim.now)
    sim.wait(until)


# send A and B in 128-wide strips, in the order they are first needed
a_at, b_at = {}, {}
for kind, i in [("A", 0)] + [("B", i) for i in range(N // S)] + [("A", i) for i in range(1, N // S)]:
    part = slice(i * S, (i + 1) * S)
    if kind == "A":
        sim.gpu["A"][part, :] = A[part, :]
        a_at[i] = pcie(A[part, :].nbytes)
    else:
        sim.gpu["B"][:, part] = B[:, part]
        b_at[i] = pcie(B[:, part].nbytes)


class Buffer:
    """One pair of tile buffers in Shared memory."""
    def __init__(self, name):
        self.name = name
        self.sA = np.zeros((S, S), dtype=np.float32)
        self.sB = np.zeros((S, S), dtype=np.float32)

    def start_load(self, tile):
        self.tile = tile
        bid, k0 = tile
        row, col = divmod(bid, N // S)
        self.arrival = max(a_at[row], b_at[col])   # strips must be on the GPU
        sim.dma_free = max(sim.dma_free, self.arrival)
        before = sim.move_cycles
        sim.copy_to_shared("sA" + self.name, sim.gpu["A"][row * S:(row + 1) * S, k0:k0 + S])
        self.ready = sim.copy_to_shared("sB" + self.name,
                                        sim.gpu["B"][k0:k0 + S, col * S:(col + 1) * S])
        total["Tile copies"] += sim.move_cycles - before

    def wait(self):
        stall("PCIe transfers", min(self.arrival, self.ready))
        stall("Tile copies", self.ready)

    def compute(self):
        global last_write, last_download
        assert sim.now >= self.ready, "computing before the tile arrived"
        bid, k0 = self.tile
        a = sim.gpu["A"][:, k0:k0 + S].astype(np.float32)  # current k slice
        b = sim.gpu["B"][k0:k0 + S, :].astype(np.float32)
        for tid in range(1024):
            stage2b_tile(bid, tid, C, a, b, self.sA, self.sB)
        sim.compute(S ** 3)
        if k0 == N - S:        # C tile finished: write it back without waiting
            row, col = divmod(bid, N // S)
            r, c = slice(row * S, (row + 1) * S), slice(col * S, (col + 1) * S)
            trips = S * S * 2 // LINE
            cycles = trips * LINE / HBM_BW + trips * HBM_LAT / SMS
            last_write = sim._move(trips * LINE, trips, cycles)
            total["Writing C"] += cycles
            sim.gpu.setdefault("C", np.zeros_like(A))[r, c] = C[r, c]
            if col == N // S - 1:   # a whole strip of C is ready: send it home
                last_download = pcie(sim.gpu["C"][r, :].nbytes, after=last_write)
                sim.cpu["C"][r, :] = sim.gpu["C"][r, :]


tiles = [(bid, k0) for bid in range((N // S) ** 2) for k0 in range(0, N, S)]
stage3_double_buffer(Buffer("0"), Buffer("1"), tiles)
stall("Writing C", last_write)
stall("PCIe transfers", last_download)

r = sim.report()
for name, value in r.items():
    print(f"{name}: {value:,}")
STAGE2_TOTAL = 1_463_714
print(f"total_cycles down from stage 2 by {100 * (1 - r['total_cycles'] / STAGE2_TOTAL):.1f}%")
print(f"{'part':16}{'total':>10}{'exposed':>10}{'hidden':>10}")
for p in PARTS:
    print(f"{p:16}{total[p]:10,.0f}{exposed[p]:10,.0f}{total[p] - exposed[p]:10,.0f}")
move, wait = sum(total.values()), sum(exposed.values())
print(f"all move time hidden: {100 * (move - wait) / move:.1f}%")
assert abs(sim.now - r["compute_cycles"] - wait) < 1, "breakdown does not add up"
print("result:", "PASS" if np.array_equal(sim.cpu["C"], expected) else "FAIL")