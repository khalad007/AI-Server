import numpy as np
from simulator import Simulator

N = 1024

def make_inputs():
    rng = np.random.default_rng(0)           # same input every run
    A = rng.integers(-1, 2, (N, N)).astype(np.float16)
    B = rng.integers(-1, 2, (N, N)).astype(np.float16)
    return A, B

def baseline(A, B):
    sim = Simulator()
    sim.cpu["A"], sim.cpu["B"] = A, B
    sim.to_gpu("A")
    sim.to_gpu("B")
    a, b = sim.gpu["A"].astype(np.float32), sim.gpu["B"].astype(np.float32)

    # the real math, one k at a time
    C = np.zeros((N, N), dtype=np.float32)
    for k in range(N):
        C += a[:, k:k+1] * b[k:k+1, :]

    # memory pattern: the 32 threads of a warp take 32 different rows, same column
    t = np.arange(32)[None, :]
    warps = N * N // 32
    sim.access(t * N * 2, repeat=warps * N)  # A[row][k]: 32 trips
    sim.access(t * 0, repeat=warps * N)      # B[k][col]: 1 trip
    sim.compute(N ** 3)
    sim.access(t * N * 2, repeat=warps)      # write C: 32 trips

    sim.gpu["C"] = C.astype(np.float16)
    sim.to_cpu("C")
    return sim.cpu["C"], sim.report()

if __name__ == "__main__":
    A, B = make_inputs()
    C, r = baseline(A, B)
    for name, value in r.items():
        print(f"{name}: {value:,}")
    print(f"move / compute: {r['move_cycles'] / r['compute_cycles']:,.0f}")
    print(f"bandwidth: {r['bytes_moved'] / r['total_cycles']:.2f} GB/s")
    ok = all(C[i, j] == sum(float(A[i, k]) * float(B[k, j]) for k in range(N))
             for i, j in [(0, 0), (5, 700), (1023, 1023)])
    print("spot check of result:", "PASS" if ok else "FAIL")