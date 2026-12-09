"""
X_Model.py
Recurrent Error Correction Code Transformer (R-ECCT).

Combines the original ECCT (Choukroun & Wolf, 2022) with three ideas mapped
over from the Recurrent Looped Transformer (RLT, 2026), with RLT's token axis
re-interpreted as ECCT's *decoding-iteration* axis:

  A. Weight-tied recurrence + gated merge (core substrate).
     A single block of `N_dec` ECCT layers is applied `T_iters` times. Between
     iterations, the channel-evidence embedding phi is re-injected through
     RLT's gated merge (Eqs. 2.9-2.11):
         r_t   = RMSNorm(s_{t-1})
         g_t   = sigmoid(W_g [phi_t ; r_t] + b_g)
         u_t   = phi_t + alpha * g_t * (W_s r_t)
     giving effective depth T_iters * N_dec at the parameter count of N_dec
     layers. Re-injecting phi every iteration is the neural analogue of BP
     re-injecting channel LLRs each iteration.

  B. Deep supervision + syndrome-gated early exit.
     A shared readout head produces a noise estimate at *every* iteration and
     the training loss supervises all of them, so every intermediate iterate
     is a valid decoder output. At inference, a per-sample hard-decision
     syndrome check (H x_hat = 0) freezes finished samples, so average
     latency at moderate/high SNR drops well below T_iters while worst-case
     latency equals T_iters.

  D. Decision-feedback syndrome update (optional, --feedback_mode hard|soft).
     After each iteration the syndrome slots of phi are refreshed from the
     current estimate; 'soft' uses a bounded, arctanh-free product-of-tanh
     form (see X_Codes.soft_syndrome_update) following the MaskCode evidence
     that soft syndrome inputs help while unrolled arctanh chains destabilize
     training. Codeword invariance is preserved: all inputs remain functions
     of (|y|, H y_b) and network outputs only.

The ECCT layer internals (masked multi-head attention with the code-aware
g(H) mask, feed-forward, pre-norm sublayers) are reused verbatim from
Model.py, so a (N_dec=..., T_iters=1, feedback_mode=none) configuration
reproduces the original architecture up to the extra (ineffective) merge
parameters.

  E. EEC substrate (--block_type eec): EfficientMPT's two-stream
     message-passing blocks (ICLR 2026) as an alternative recurrent block,
     replacing the earlier YOCO-style branch C (there is no K/V memory left
     to cache: EEC attention has no V, pools Q into a single global vector,
     and pushes K across the Tanner graph by direct multiplication with H).
     Single-code decoder only; all foundation-model aspects of that paper
     (shared scalar embeddings, multi-code training) are intentionally NOT
     implemented -- we use per-position embeddings as in ECCT/CrossMPT.
     Per EEC block pair (one message-passing iteration):
         dM = [q_glob(S)^i  (*) (H^T K(S)^i)]_i W_O ;  M <- FFN/norm(M + dM)
         dS = [q_glob(M')^i (*) (H   K(M')^i)]_i W_O;  S <- FFN/norm(S + dS)
     with q_glob^i = softmax_channels(sum_rows Q^i)  (rank-1 per head, no V,
     no mask, no (2n-k)^2 attention map). Readout follows the paper:
     z = Linear_{d->1}(M_final + H^T S_final).
     Because tying removes per-depth weight diversity and EEC blocks are
     rank-1 per head, --iter_film adds per-iteration scale/shift (O(T*d)
     params) as a cheap diversity restorer to ablate.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import logging

from Model import EncoderLayer, MultiHeadedAttention, PositionwiseFeedForward
from torch.nn import LayerNorm
from X_Codes import (sign_to_bin, syndrome_is_zero,
                     hard_syndrome_update, soft_syndrome_update)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return self.weight * x / rms


class GatedMerge(nn.Module):
    """RLT Eqs. 2.9-2.11, applied per element position."""

    def __init__(self, d_model, alpha=0.1):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.W_g = nn.Linear(2 * d_model, d_model)
        self.W_s = nn.Linear(d_model, d_model, bias=False)
        self.alpha = alpha

    def forward(self, phi, s_prev):
        r = self.norm(s_prev)
        g = torch.sigmoid(self.W_g(torch.cat([phi, r], dim=-1)))
        return phi + self.alpha * g * self.W_s(r)



def apply_merge(merge, phi, s_prev, mode, t):
    """Evidence re-injection variants (rebuttal ablations).
      gated   : RLT gated merge  u = phi + a*g(phi,r)*W_s r,  r=RMSNorm(s_prev)
      ungated : u = phi + a*W_s r               (re-injection without the gate)
      none    : u = phi at t=0, else u = s_prev (plain weight tying: evidence
                enters once, then the block just loops on its own state)"""
    if mode == 'gated':
        return merge(phi, s_prev)
    if mode == 'ungated':
        return phi + merge.alpha * merge.W_s(merge.norm(s_prev))
    if mode == 'none':
        return phi if t == 0 else s_prev
    raise ValueError(f'unknown merge_mode {mode}')


def deep_sup_loss(z_pred_list, z2, y, final_weight=2.0, deep_sup=True):
    """BCE on every iterate (deep supervision) with the last up-weighted; with
    deep_sup=False only the final iterate is trained (rebuttal ablation)."""
    target = sign_to_bin(torch.sign(z2))
    if deep_sup:
        weights = [1.0] * (len(z_pred_list) - 1) + [final_weight]
    else:
        weights = [0.0] * (len(z_pred_list) - 1) + [1.0]
    wsum = sum(weights)
    loss = 0.
    for w, z_pred in zip(weights, z_pred_list):
        if w == 0.0:
            continue
        loss = loss + w * F.binary_cross_entropy_with_logits(-z_pred, target)
    loss = loss / wsum
    x_pred = sign_to_bin(torch.sign(z_pred_list[-1] * torch.sign(y)))
    return loss, x_pred


class EarlyExitMixin:
    """Syndrome-gated early exit shared by both substrates. Subclasses provide
    _init_state(B, device) -> tuple of state tensors,
    _step(mag, syn, state, t) -> (state, z_pred),
    _index_state(state, idx) -> state restricted to rows idx.

    compact=True  : finished words are REMOVED from the active batch each
                    iteration, so the work done is proportional to the sum of
                    per-word iteration counts (this is what makes the
                    average-iteration saving a real runtime saving).
    compact=False : the whole batch keeps running until every word has
                    exited (cost = batch maximum); kept for comparison.
    Both return identical per-word outputs up to floating-point batching
    effects. Returned iters[b] is the iteration at which word b exited
    (= T if it never satisfied the parity check)."""

    @torch.no_grad()
    def forward_early_exit(self, magnitude, syndrome, y, max_iters=None,
                           compact=True):
        T = max_iters if max_iters is not None else self.T_iters
        fb = getattr(self, 'feedback_mode', 'none')
        B = magnitude.size(0)
        dev = magnitude.device
        z_out = torch.zeros(B, self.n, device=dev)
        iters = torch.full((B,), T, dtype=torch.long, device=dev)
        if compact:
            idx = torch.arange(B, device=dev)          # global ids of active rows
            mag, syn_in, yy = magnitude, syndrome, y
            syn_t = syn_in
            state = self._init_state(B, dev)
            for t in range(1, T + 1):
                state, z = self._step(mag, syn_t, state, t - 1)
                done = syndrome_is_zero(z, yy, self.pc_matrix_f)
                z_out[idx] = z                         # provisional for everyone
                iters[idx[done]] = t
                keep = ~done
                if not keep.any():
                    break
                idx = idx[keep]
                mag, syn_in, yy = mag[keep], syn_in[keep], yy[keep]
                state = self._index_state(state, keep)
                z = z[keep]
                syn_t = (self._updated_syndrome(z, syn_in, yy)
                         if fb != 'none' else syn_in)
            return z_out, iters
        # ---- naive (no compaction) ----
        active = torch.ones(B, dtype=torch.bool, device=dev)
        syn_t = syndrome
        state = self._init_state(B, dev)
        for t in range(1, T + 1):
            state, z = self._step(magnitude, syn_t, state, t - 1)
            z_out[active] = z[active]
            done_now = syndrome_is_zero(z, y, self.pc_matrix_f) & active
            iters[done_now] = t
            active = active & ~done_now
            if not active.any():
                break
            if fb != 'none':
                syn_t = self._updated_syndrome(z, syndrome, y)
        return z_out, iters


class TiedEncoder(nn.Module):
    """One evaluation of the shared block: N_dec ECCT layers + final norm.
    Mirrors Model.Encoder (incl. its mid-stack norm) but is *reused* across
    iterations instead of stacked."""

    def __init__(self, layer, N):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = LayerNorm(layer.size)
        if N > 1:
            self.norm2 = LayerNorm(layer.size)

    def forward(self, x, mask):
        for idx, layer in enumerate(self.layers, start=1):
            x = layer(x, mask)
            if idx == len(self.layers) // 2 and len(self.layers) > 1:
                x = self.norm2(x)
        return self.norm(x)


class IterFiLM(nn.Module):
    """Per-iteration scale/shift: u * (1 + gamma_t) + beta_t. Restores a
    little per-depth diversity to a weight-tied stack at O(T_max * d) params.
    Iterations beyond T_max (test-time extrapolation) reuse the last pair."""

    def __init__(self, T_max, d):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(T_max, d))
        self.beta = nn.Parameter(torch.zeros(T_max, d))

    def forward(self, u, t):
        t = min(t, self.gamma.size(0) - 1)
        return u * (1.0 + self.gamma[t]) + self.beta[t]


# ==================== EEC substrate (EfficientMPT, ICLR 2026) =============

class EECAttention(nn.Module):
    """Efficient Error Correcting attention (EfficientMPT Sec. 4.2).
    Consumes only the SOURCE stream; Q,K from source, no V:
        q_glob^i = softmax_over_channels( sum_rows Q^i )   in R^{1 x d_h}
        K_P^i    = P K^i     (P = H or H^T: variable<->check projector)
        delta    = [q_glob^1 (*) K_P^1, ..., q_glob^h (*) K_P^h] W_O
    Linear in sequence length; no attention map, no mask."""

    def __init__(self, h, d_model):
        super().__init__()
        assert d_model % h == 0
        self.h, self.d_k = h, d_model // h
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, src, proj):
        B, L, _ = src.shape
        Q = self.W_Q(src).view(B, L, self.h, self.d_k).transpose(1, 2)
        K = self.W_K(src).view(B, L, self.h, self.d_k).transpose(1, 2)
        q_glob = F.softmax(Q.sum(dim=2), dim=-1)          # (B, h, d_k)
        K_P = torch.einsum('ts,bhsd->bhtd', proj, K)      # (B, h, L_tgt, d_k)
        out = q_glob.unsqueeze(2) * K_P                   # rank-1 broadcast
        out = out.transpose(1, 2).contiguous().view(B, proj.size(0), -1)
        return self.W_O(out)


class EECLayer(nn.Module):
    """One directional update (source stream -> target stream), following
    EfficientMPT Fig. 1: normed source -> EEC attention -> residual add to
    target -> norm -> FFN (residual) -> norm."""

    def __init__(self, d_model, h, dropout=0):
        super().__init__()
        self.attn = EECAttention(h, d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_model * 4, dropout)
        self.norm_src = LayerNorm(d_model)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)

    def forward(self, tgt, src, proj):
        x = self.norm1(tgt + self.attn(self.norm_src(src), proj))
        return self.norm2(x + self.ffn(x))


class EECPairBlock(nn.Module):
    """One full message-passing iteration = M-update (from S via H^T) then
    S-update (from M' via H), as in EfficientMPT's paired gray blocks."""

    def __init__(self, d_model, h, dropout=0):
        super().__init__()
        self.m_layer = EECLayer(d_model, h, dropout)
        self.s_layer = EECLayer(d_model, h, dropout)

    def forward(self, m, s, H, Ht):
        m = self.m_layer(m, s, Ht)   # magnitude <- syndrome, via H^T
        s = self.s_layer(s, m, H)    # syndrome  <- magnitude', via H
        return m, s


class TiedEECEncoder(nn.Module):
    """The shared (weight-tied) block: N_dec EEC pair-blocks, reused across
    iterations. N_dec=1 keeps exact parity with one EfficientMPT iteration."""

    def __init__(self, d_model, h, N, dropout=0):
        super().__init__()
        self.pairs = nn.ModuleList(
            [EECPairBlock(d_model, h, dropout) for _ in range(N)])

    def forward(self, m, s, H, Ht):
        for pair in self.pairs:
            m, s = pair(m, s, H, Ht)
        return m, s


class Recurrent_EEC_Transformer(EarlyExitMixin, nn.Module):
    """RLT-style recurrence (A), deep supervision + early exit (B) and
    decision feedback (D) on the EEC two-stream substrate (E). Shares the
    interface of Recurrent_ECC_Transformer: forward -> list of per-iteration
    noise-logit predictions; forward_early_exit; loss."""

    def __init__(self, args, dropout=0):
        super().__init__()
        code = args.code
        self.n = code.n
        self.n_pc = code.pc_matrix.size(0)
        self.T_iters = args.T_iters
        self.feedback_mode = getattr(args, 'feedback_mode', 'none')
        self.merge_mode = getattr(args, 'merge_mode', 'gated')
        self.deep_sup = getattr(args, 'deep_sup', True)
        d = args.d_model

        # per-position embeddings (single-code; NOT the foundation shared W)
        self.mag_embed = nn.Parameter(torch.empty(self.n, d))
        self.syn_embed = nn.Parameter(torch.empty(self.n_pc, d))

        self.block = TiedEECEncoder(d, args.h, args.N_dec, dropout)

        # readout per the paper: Linear_{d->1}(M + H^T S)
        self.norm_m = LayerNorm(d)
        self.norm_s = LayerNorm(d)
        self.out_lin = nn.Linear(d, 1)

        # RLT parts: one gated merge + learned initial state per stream
        self.merge_m = GatedMerge(d, alpha=args.alpha_feedback)
        self.merge_s = GatedMerge(d, alpha=args.alpha_feedback)
        self.m_star = nn.Parameter(torch.zeros(1, 1, d))
        self.s_star = nn.Parameter(torch.zeros(1, 1, d))

        self.use_film = getattr(args, 'iter_film', False)
        if self.use_film:
            self.film_m = IterFiLM(args.T_iters, d)
            self.film_s = IterFiLM(args.T_iters, d)

        H = code.pc_matrix.float()
        self.register_buffer('pc_matrix_f', H)
        # Degree-normalized projectors (mean- instead of sum-aggregation over
        # the Tanner graph). A fixed diagonal rescale of the paper's raw H /
        # H^T, absorbable by W_O / out_lin, but crucial for conditioning
        # here: dense-H codes (e.g. Polar row degree up to n) otherwise blow
        # the residual stream and the readout logits up by the graph degree
        # at init (measured: logit rms ~15, grad norms ~1e6 on Polar(64,32)).
        deg_chk = H.sum(1, keepdim=True).clamp(min=1.0)     # (n-k, 1)
        deg_var = H.sum(0, keepdim=True).clamp(min=1.0)     # (1, n)
        self.register_buffer('H_proj', H / deg_chk)         # var -> check
        self.register_buffer('Ht_proj',
                             (H / deg_var).t().contiguous())  # check -> var

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.m_star.zero_()
            self.s_star.zero_()
            if self.use_film:
                self.film_m.gamma.zero_(), self.film_m.beta.zero_()
                self.film_s.gamma.zero_(), self.film_s.beta.zero_()

    # ---------------- helpers ----------------
    def embed(self, magnitude, syndrome):
        phi_m = self.mag_embed.unsqueeze(0) * magnitude.unsqueeze(-1)
        phi_s = self.syn_embed.unsqueeze(0) * syndrome.unsqueeze(-1)
        return phi_m, phi_s

    def readout(self, m, s):
        combined = self.norm_m(m) + torch.einsum(
            'ts,bsd->btd', self.Ht_proj, self.norm_s(s))
        return self.out_lin(combined).squeeze(-1)

    def _updated_syndrome(self, z_pred, syndrome_in, y):
        if self.feedback_mode == 'hard':
            return hard_syndrome_update(z_pred, y, self.pc_matrix_f)
        if self.feedback_mode == 'soft':
            return soft_syndrome_update(z_pred, syndrome_in, self.pc_matrix_f)
        return syndrome_in

    def _iterate(self, magnitude, syn_t, m, s, t):
        mode = getattr(self, 'merge_mode', 'gated')
        phi_m, phi_s = self.embed(magnitude, syn_t)
        u_m = apply_merge(self.merge_m, phi_m, m, mode, t)
        u_s = apply_merge(self.merge_s, phi_s, s, mode, t)
        if getattr(self, 'use_film', False):
            u_m, u_s = self.film_m(u_m, t), self.film_s(u_s, t)
        m, s = self.block(u_m, u_s, self.H_proj, self.Ht_proj)
        return m, s, self.readout(m, s)

    # ---- EarlyExitMixin hooks ----
    def _init_state(self, B, device):
        return (self.m_star.expand(B, self.n, -1).contiguous(),
                self.s_star.expand(B, self.n_pc, -1).contiguous())

    def _step(self, mag, syn, state, t):
        m, s = state
        m, s, z = self._iterate(mag, syn, m, s, t)
        return (m, s), z

    def _index_state(self, state, keep):
        return (state[0][keep], state[1][keep])

    # ---------------- recurrence ----------------
    def forward(self, magnitude, syndrome, y=None, n_iters=None):
        T = n_iters if n_iters is not None else self.T_iters
        assert self.feedback_mode == 'none' or y is not None, \
            'decision feedback needs the channel output y'
        B = magnitude.size(0)
        syn_t = syndrome
        m = self.m_star.expand(B, self.n, -1)
        s = self.s_star.expand(B, self.n_pc, -1)
        preds = []
        for t in range(T):
            m, s, z_pred = self._iterate(magnitude, syn_t, m, s, t)
            preds.append(z_pred)
            if self.feedback_mode != 'none':
                syn_t = self._updated_syndrome(z_pred, syndrome, y)
        return preds

    # ---------------- loss (identical to R-ECCT) ----------------
    def loss(self, z_pred_list, z2, y, final_weight=2.0):
        return deep_sup_loss(z_pred_list, z2, y, final_weight,
                             getattr(self, 'deep_sup', True))


def build_model(args, dropout=0):
    """Substrate switch: --block_type ecct (masked self-attention, default)
    or eec (EfficientMPT two-stream message passing)."""
    if getattr(args, 'block_type', 'ecct') == 'eec':
        return Recurrent_EEC_Transformer(args, dropout)
    return Recurrent_ECC_Transformer(args, dropout)


# ==========================================================================

class Recurrent_ECC_Transformer(EarlyExitMixin, nn.Module):
    def __init__(self, args, dropout=0):
        super().__init__()
        code = args.code
        c = copy.deepcopy
        attn = MultiHeadedAttention(args.h, args.d_model)
        ff = PositionwiseFeedForward(args.d_model, args.d_model * 4, dropout)

        self.n = code.n
        self.seq_len = code.n + code.pc_matrix.size(0)
        self.T_iters = args.T_iters
        self.feedback_mode = getattr(args, 'feedback_mode', 'none')
        self.merge_mode = getattr(args, 'merge_mode', 'gated')
        self.deep_sup = getattr(args, 'deep_sup', True)

        # --- ECCT parts (unchanged roles) ---
        self.src_embed = nn.Parameter(torch.empty((self.seq_len, args.d_model)))
        self.block = TiedEncoder(EncoderLayer(args.d_model, c(attn), c(ff),
                                              dropout), args.N_dec)
        self.oned_final_embed = nn.Sequential(nn.Linear(args.d_model, 1))
        self.out_fc = nn.Linear(self.seq_len, code.n)

        # --- RLT parts ---
        self.merge = GatedMerge(args.d_model, alpha=args.alpha_feedback)
        self.s_star = nn.Parameter(torch.zeros(1, 1, args.d_model))  # RLT s*
        self.use_film = getattr(args, 'iter_film', False)
        if self.use_film:
            self.film = IterFiLM(args.T_iters, args.d_model)

        self.get_mask(code)
        self.register_buffer('pc_matrix_f', code.pc_matrix.float())
        logging.info(f'Mask:\n {self.src_mask}')
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.s_star.zero_()  # start recurrence from a neutral state
            if self.use_film:
                self.film.gamma.zero_(), self.film.beta.zero_()

    # ---------------- ECCT-identical helpers ----------------
    def embed(self, magnitude, syndrome):
        emb = torch.cat([magnitude, syndrome], -1).unsqueeze(-1)
        return self.src_embed.unsqueeze(0) * emb

    def readout(self, s):
        return self.out_fc(self.oned_final_embed(s).squeeze(-1))

    def get_mask(self, code, no_mask=False):
        if no_mask:
            self.src_mask = None
            return

        def build_mask(code):
            mask_size = code.n + code.pc_matrix.size(0)
            mask = torch.eye(mask_size, mask_size)
            for ii in range(code.pc_matrix.size(0)):
                idx = torch.where(code.pc_matrix[ii] > 0)[0]
                for jj in idx:
                    for kk in idx:
                        if jj != kk:
                            mask[jj, kk] += 1
                            mask[kk, jj] += 1
                            mask[code.n + ii, jj] += 1
                            mask[jj, code.n + ii] += 1
            return ~(mask > 0).unsqueeze(0).unsqueeze(0)

        src_mask = build_mask(code)
        a = self.seq_len ** 2 if hasattr(self, 'seq_len') else src_mask.numel()
        logging.info(
            f'Self-Attention Sparsity Ratio='
            f'{100 * torch.sum(src_mask.int()) / a:0.2f}%')
        self.register_buffer('src_mask', src_mask)

    # ---------------- recurrence ----------------
    def _updated_syndrome(self, z_pred, syndrome_in, y):
        if self.feedback_mode == 'hard':
            return hard_syndrome_update(z_pred, y, self.pc_matrix_f)
        if self.feedback_mode == 'soft':
            return soft_syndrome_update(z_pred, syndrome_in, self.pc_matrix_f)
        return syndrome_in

    def forward(self, magnitude, syndrome, y=None, n_iters=None):
        """Training / plain inference: run n_iters (default T_iters) and
        return the list of per-iteration noise-logit predictions.
        y is required only when feedback_mode != 'none'."""
        T = n_iters if n_iters is not None else self.T_iters
        assert self.feedback_mode == 'none' or y is not None, \
            'decision feedback needs the channel output y'
        syn_t = syndrome
        s = self.s_star.expand(magnitude.size(0), self.seq_len, -1)
        preds = []
        for t in range(T):
            (s,), z_pred = self._step(magnitude, syn_t, (s,), t)
            preds.append(z_pred)
            if self.feedback_mode != 'none':
                syn_t = self._updated_syndrome(z_pred, syndrome, y)
        return preds

    # ---- EarlyExitMixin hooks ----
    def _init_state(self, B, device):
        return (self.s_star.expand(B, self.seq_len, -1).contiguous(),)

    def _step(self, mag, syn, state, t):
        (s,) = state
        mode = getattr(self, 'merge_mode', 'gated')
        phi = self.embed(mag, syn)
        u = apply_merge(self.merge, phi, s, mode, t)
        if getattr(self, 'use_film', False):
            u = self.film(u, t)
        s = self.block(u, self.src_mask)
        return (s,), self.readout(s)

    def _index_state(self, state, keep):
        return (state[0][keep],)

    # ---------------- loss ----------------
    def loss(self, z_pred_list, z2, y, final_weight=2.0):
        """Deep supervision (BCE at every iteration, final up-weighted) or,
        with deep_sup=False, loss on the final iterate only."""
        return deep_sup_loss(z_pred_list, z2, y, final_weight,
                             getattr(self, 'deep_sup', True))


if __name__ == '__main__':
    pass
