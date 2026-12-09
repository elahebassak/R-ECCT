"""
X_Codes.py
Extension of the original ECCT Codes.py for the Recurrent (RLT-style) ECCT.

Everything from Codes.py is re-exported unchanged; this file only adds the
syndrome-recomputation utilities needed by:
  (i)  syndrome-gated early exit          (stopping rule), and
  (ii) decision-feedback syndrome update  (hard or soft re-injection).

Sign conventions follow the original repo:
  bin_to_sign: 0 -> +1, 1 -> -1     sign_to_bin: +1 -> 0, -1 -> 1
The model output z_pred are logits such that sigma(-z_pred) = P(bit flipped),
matching Main.py's call  model.loss(-z_pred, z_mul, y).
"""
import torch
from Codes import *  # noqa: F401,F403  (sign_to_bin, bin_to_sign, BER, FER, ...)


def hard_decision(z_pred, y):
    """Hard codeword estimate x_hat in {0,1}, identical to the rule inside
    ECC_Transformer.loss:  x_hat = bin(sign(z_pred * sign(y)))."""
    return sign_to_bin(torch.sign(z_pred * torch.sign(y)))


def hard_syndrome_bin(x_hat, pc_matrix):
    """Binary syndrome H x_hat^T (mod 2). pc_matrix: (n-k, n). Returns (B, n-k)."""
    return torch.remainder(torch.matmul(x_hat, pc_matrix.t().float()), 2)


def syndrome_is_zero(z_pred, y, pc_matrix):
    """Per-sample boolean: does the current hard decision satisfy every parity
    check? Used as the early-exit test (same test practical BP decoders use)."""
    s = hard_syndrome_bin(hard_decision(z_pred, y), pc_matrix)
    return (s.sum(dim=-1) == 0)


def hard_syndrome_update(z_pred, y, pc_matrix):
    """Decision-feedback syndrome (hard): recompute the +/-1 syndrome from the
    current hard decision. Detached (non-differentiable through the sign)."""
    with torch.no_grad():
        s_bin = hard_syndrome_bin(hard_decision(z_pred, y), pc_matrix)
    return bin_to_sign(s_bin)


def soft_syndrome_update(z_pred, syndrome_in, pc_matrix):
    """Decision-feedback syndrome (soft, differentiable, bounded in [-1, 1]).

    Derivation: the soft sign of the multiplicative noise on bit b is
    E[sign(z~_b)] = tanh(z_pred_b / 2). The soft sign of codeword bit b is
    sign(y_b) * tanh(z_pred_b / 2), so the soft syndrome of check i is
        prod_{b in N(i)} sign(y_b)  *  prod_{b in N(i)} tanh(z_pred_b / 2).
    The first product is exactly the +/-1 input syndrome the dataset already
    provides (syndrome_in), so:
        s_soft_i = syndrome_in_i * prod_{b in N(i)} tanh(z_pred_b / 2).

    Gradient safety (the MaskCode Remark-1 lesson, applied twice): NO arctanh
    anywhere, and NO log-space product either -- exp(H @ log|t|) has 1/|t|
    gradients that explode when any tanh is near 0 (i.e., always at init).
    The product is computed directly: non-participating entries are replaced
    by 1 and multiplied out, so every partial derivative is a product of the
    remaining tanh factors, each bounded by 1. Memory is O(B*(n-k)*n), fine
    for the code lengths ECCT targets (chunk over checks if n grows large).
    pc_matrix: (n-k, n) float; returns (B, n-k) in [-1, 1].
    """
    t = torch.tanh(z_pred / 2.0)                                # (B, n)
    Hb = (pc_matrix > 0)                                        # (n-k, n)
    factors = torch.where(Hb.unsqueeze(0), t.unsqueeze(1),
                          torch.ones((), device=t.device, dtype=t.dtype))
    return syndrome_in * factors.prod(dim=-1)                   # (B, n-k)
