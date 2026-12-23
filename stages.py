import numpy as np

S = 128   # tile size


def position(tid, bid):
    """Stage 2a: which element of C does this thread compute?"""
    row = (bid // 32) * 32 + tid // 32
    col = (bid % 32) * 32 + tid % 32
    return row, col


def stage2a_coalesce(tid, bid, A, B, C):
    row, col = position(tid, bid)
    C[row, col] = (A[row, :] * B[:, col]).sum()


def tile_position(tid):
    """Stage 2b: the 4 rows and 4 columns (inside a tile) of this thread.
    Neighbouring threads get neighbouring columns: no bank conflicts."""
    rows = tid // 32 + 32 * np.arange(4)
    cols = tid % 32 + 32 * np.arange(4)
    return rows, cols


def stage2b_tile(bid, tid, C, A, B, sA, sB):
    """One thread, one k-step. A is N x S and B is S x N (the current k slice).
    bid (0..63) selects a 128 x 128 tile of C."""
    row0 = (bid // 8) * S
    col0 = (bid % 8) * S
    if tid == 0:  # load the tiles once; stands for a shared load + barrier
        sA[:, :] = A[row0:row0 + S, :]
        sB[:, :] = B[:, col0:col0 + S]
    rows, cols = tile_position(tid)
    part = (sA[rows, :][:, :, None] * sB[:, cols][None, :, :]).sum(axis=1)
    C[np.ix_(row0 + rows, col0 + cols)] += part


def stage3_double_buffer(cur, nxt, tiles):
    """Compute the tile in cur while the next tile is copied into nxt."""
    cur.start_load(tiles[0])
    for t in range(len(tiles)):
        if t + 1 < len(tiles):
            nxt.start_load(tiles[t + 1])  # start moving, do not wait
        cur.wait()                        # current tile must have arrived
        cur.compute()
        cur, nxt = nxt, cur               # swap buffers