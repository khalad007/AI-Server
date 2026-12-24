"""Runs all stages, then writes results.csv and three figures."""
import csv, re, subprocess, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = [("Baseline", "main.py"), ("2a Coalesced", "run_stage2a.py"),
        ("2 Tiling", "run_stage2b.py"), ("3 Double buffer", "run_stage3.py")]
keys = ["total_cycles", "move_cycles", "compute_cycles",
        "bytes_moved", "moves", "shared_conflicts"]

rows = []
for stage, script in runs:
    print("running", script)
    out = subprocess.run([sys.executable, script], capture_output=True,
                         text=True, check=True).stdout
    if "FAIL" in out:
        sys.exit(script + " gave a wrong result")
    row = {"stage": stage}
    for k in keys:
        row[k] = int(re.search(rf"^{k}: ([\d,]+)", out, re.M)[1].replace(",", ""))
    row["bandwidth_GBps"] = round(row["bytes_moved"] / row["total_cycles"], 2)
    rows.append(row)

for row in rows:
    for k in ("total_cycles", "bytes_moved", "moves"):
        row[k + "_pct"] = round(100 * row[k] / rows[0][k], 4)

with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

names = [r["stage"] for r in rows]

def save(filename, title, ylabel):
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()

plt.figure(figsize=(7, 4))
bars = plt.bar(names, [r["total_cycles_pct"] for r in rows])
plt.bar_label(bars, fmt="%.3g%%")
plt.yscale("log")
plt.ylim(top=300)
save("fig1_cycles.png", "Total cycles (share of baseline)", "% (log scale)")

plt.figure(figsize=(7, 4))
move = [100 * r["move_cycles"] / (r["move_cycles"] + r["compute_cycles"]) for r in rows]
plt.bar(names, move, label="move")
plt.bar(names, [100 - m for m in move], bottom=move, label="compute")
plt.legend()
save("fig2_move_compute.png", "Move and compute work (before overlap)", "%")

# bandwidth of each link while it is moving data
pcie_bytes, pcie_cycles = 3 * 2097152, 3 * (1500 + 2097152 / 16)
hbm = [(r["bytes_moved"] - pcie_bytes) / (r["move_cycles"] - pcie_cycles) for r in rows[:3]]
hbm.append(hbm[2])  # stage 3 makes the same GPU memory copies as stage 2
plt.figure(figsize=(7, 4))
bars = plt.bar(names, hbm, label="GPU memory, real")
plt.bar_label(bars, fmt="%.0f")
plt.axhline(1200, color="red", label="GPU memory peak (1200)")
plt.axhline(pcie_bytes / pcie_cycles, color="orange", label="PCIe, real")
plt.axhline(16, color="green", linestyle="--", label="PCIe peak (16)")
plt.yscale("log")
plt.ylim(10, 3000)
plt.legend(fontsize=8, loc="center left")
save("fig3_bandwidth.png", "Peak and real bandwidth", "GB/s (log scale)")
print("done: results.csv and 3 figures")