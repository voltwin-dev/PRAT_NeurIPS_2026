"""Verify the four new initialization controls in modules.PRATModule.

Prints the effective metric diag(D) each init_type produces from the
roman-empire training-split signature, so the intended factorial
(sign information x magnitude information) can be checked before any run.
"""
import numpy as np
import torch
import sys

sys.path.insert(0, "/home/sky/prat/heterophilous-graphs")
from modules import PRATModule  # noqa: E402

# roman-empire training-split spectrum (exp_results/sig_stability_abs_v2.json ref_eigs)
EIGS = np.array([
    0.0030901993649454455, 0.0013388362899580308, 0.000737522011973697,
    0.0005438599035744772, 0.0004508357829906888, 0.00030539970104743677,
    0.0002171176135419831, 0.0001306329398462966, 9.053931408487492e-05,
    4.538910513758216e-05, 2.9930403489790767e-06, -5.795911383536942e-05,
    -0.00018228589540437187, -0.00038649650741268875, -0.00040297966737426667,
    -0.0005843087442737037, -0.0014581001150010006, -0.00159476399661673])

C = len(EIGS)
ref = EIGS / np.std(EIGS) / np.sqrt(C)

print(f"reference signature init: {np.sum(ref > 0)} positive, {np.sum(ref < 0)} negative, "
      f"mean |value| {np.abs(ref).mean():.4f}, uniform scale {1/np.sqrt(C):.4f}")

for init_type, seed in [("signature", 0), ("ones", 0), ("abs_pos", 0),
                        ("flip", 0), ("sign", 0),
                        ("random", 0), ("random", 1)]:
    m = PRATModule(dim=64, hidden_dim_multiplier=1, num_heads=2, dropout=0.0,
                   num_classes=C, signature_eigenvalues=EIGS,
                   init_type=init_type, init_seed=seed)
    raw = m.D.data[0].numpy()
    eff = torch.nn.functional.softplus(m.D.data[0]).numpy() if init_type in ("ones", "abs_pos") else raw
    same_across_heads = np.allclose(m.D.data[0].numpy(), m.D.data[1].numpy())
    print(f"\n{init_type}{'' if init_type != 'random' else f' seed={seed}'}: "
          f"n_pos={np.sum(eff > 1e-9)} n_neg={np.sum(eff < -1e-9)} "
          f"mean|.|={np.abs(eff).mean():.4f} heads_identical={same_across_heads}")
    print("  effective diag:", np.array2string(eff, precision=4, max_line_width=200))
    if init_type == "abs_pos":
        print("  matches |signature| magnitudes:", np.allclose(eff, np.abs(ref), atol=1e-6))
    if init_type == "flip":
        print("  matches -signature exactly:", np.allclose(eff, -ref, atol=1e-9))
    if init_type == "sign":
        print("  matches sign(signature)/sqrt(C):", np.allclose(eff, np.sign(ref) / np.sqrt(C), atol=1e-9))
    if init_type == "random":
        print("  same negative count as signature:",
              int(np.sum(eff < 0)) == int(np.sum(ref < 0)))
