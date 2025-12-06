import numpy as np
loops = np.load("loop_edges.npy", allow_pickle=True)
print("type:", type(loops))
# If it's an object array, print first few elements
for i, e in enumerate(loops[:8]):
    print(i, type(e), e.keys() if isinstance(e, dict) else None)
    print(e)
    print("-----")
