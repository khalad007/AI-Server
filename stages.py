def position(tid, bid):
    """Which element of C does this thread compute?"""
    row = (bid // 32) * 32 + tid //32
    col = (bid % 32) * 32 + tid % 32
    return row, col

def stage2a_coalesce(tid, bid, A, B, C):
    row, col = position(tid, bid)
    acc = (A[row, :] * B[:, col]).sum()
    C[row, col] = acc