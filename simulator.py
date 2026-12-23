"""Simple CPU / GPU / Shared memory simulator. 1 cycle = 1 ns (1 GHz, assumed)."""
import numpy as np

LINE = 128                  # bytes per GPU memory trip
HBM_BW, HBM_LAT = 1200, 400 # 1.2 TB/s = 1200 bytes/cycle
PCIE_BW, PCIE_LAT = 16, 1500
SHARED_LIMIT = 256 * 1024   # assumed to be per SM
SMS = 64
MACS_PER_SM = 32            # ASSUMED: multiply-adds per SM per cycle


class Simulator:
    def __init__(self):
        self.cpu, self.gpu, self.shared = {}, {}, {}  # three separate memories
        self.now = 0.0       # current time (total cycles)
        self.dma_free = 0.0  # when the copy engine is next free
        self.move_cycles = self.compute_cycles = 0.0
        self.bytes_moved = self.trips = self.conflicts = 0

    def _move(self, nbytes, trips, cycles):
        """Start a move in the background. Returns its finish time."""
        self.bytes_moved += int(nbytes)
        self.trips += int(trips)
        self.move_cycles += cycles
        self.dma_free = max(self.now, self.dma_free) + cycles
        return self.dma_free

    def wait(self, finish_time):
        self.now = max(self.now, finish_time)

    def to_gpu(self, name):
        data = self.cpu[name]
        self.gpu[name] = data.copy()
        self.wait(self._move(data.nbytes, 1, PCIE_LAT + data.nbytes / PCIE_BW))

    def to_cpu(self, name):
        data = self.gpu[name]
        self.cpu[name] = data.copy()
        self.wait(self._move(data.nbytes, 1, PCIE_LAT + data.nbytes / PCIE_BW))

    def access(self, addr, repeat=1):
        """GPU memory access. addr: byte addresses, shape (warps, 32).
        repeat: how many times this same pattern happens."""
        lines = np.sort(np.asarray(addr) // LINE, axis=1)
        trips = (len(lines) + np.count_nonzero(np.diff(lines, axis=1))) * repeat
        cycles = trips * LINE / HBM_BW + trips * HBM_LAT / SMS
        self.wait(self._move(trips * LINE, trips, cycles))

    def copy_to_shared(self, name, data):
        """Start copying a tile from GPU memory to Shared. Call wait() on the result."""
        self.shared[name] = np.array(data, copy=True)
        used = sum(t.nbytes for t in self.shared.values())
        if used > SHARED_LIMIT:
            raise MemoryError(f"Shared is full: {used} bytes")
        trips = -(-data.nbytes // LINE)
        return self._move(trips * LINE, trips, HBM_LAT + trips * LINE / HBM_BW)

    def shared_access(self, offsets, repeat=1):
        """Count bank conflicts. offsets: byte offsets, shape (warps, 32)."""
        for warp in np.asarray(offsets):
            words = np.unique(warp // 4)          # 32 banks, 4 bytes wide
            extra = np.bincount(words % 32).max() - 1
            self.conflicts += int(extra) * repeat
            self.now += int(extra) * repeat / SMS

    def compute(self, macs):
        cycles = macs / (SMS * MACS_PER_SM)
        self.compute_cycles += cycles
        self.now += cycles

    def report(self):
        return {"total_cycles": round(self.now),
                "move_cycles": round(self.move_cycles),
                "compute_cycles": round(self.compute_cycles),
                "bytes_moved": self.bytes_moved,
                "moves": self.trips,
                "shared_conflicts": self.conflicts}