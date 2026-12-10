"""Cross-check of the square-graded operator B by an INDEPENDENT construction:
fracpinn2.muntz_matrix_nodes (monomial basis + QR pinv, dps=150) on the same
24 graded nodes, vs the Legendre-basis square_legendre used in
build_graded_operators.py. If both agree on Lambda ~ 1e15, the explosion of
Lambda for graded square collocation is real, not an assembly artefact.
Also cross-checks C1's Lambda against the paper's quoted 1.1e6 (already done
in build: C1 excl-t0 Lambda = 1.078e6, C2 = 4.587e6 vs paper 1.1e6-4.6e6).
"""
import sys, time
sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import numpy as np, torch
import mpmath as mp
torch.set_num_threads(1)
import fracpinn2 as F

MU = 0.7
E24 = F.exponent_set(MU, 24)
with mp.workdps(80):
    nodesB = [((1 - mp.cos(mp.pi * k / 24)) / 2) ** (1 / mp.mpf(MU)) for k in range(1, 25)]
t0 = time.time()
M, t = F.muntz_matrix_nodes(MU, E24, nodesB, dps=150)
print("muntz_matrix_nodes dps150: %.0fs Lambda=%.4e" % (time.time() - t0, np.abs(M).sum(1).max()))
leg = np.load("graded_operators.npz")["B_M"][1:, 1:]
print("legendre-basis Lambda   =%.4e" % np.abs(leg).sum(1).max())
print("max |M_mono - M_legendre| = %.3e  (relative to max|M| = %.3e)"
      % (np.abs(M - leg).max(), np.abs(leg).max()))
print("max |M_mono - M_legendre| / max|M| = %.3e" % (np.abs(M - leg).max() / np.abs(leg).max()))
