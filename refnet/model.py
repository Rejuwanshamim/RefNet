"""RefNet: a Reference-range-informed neural architecture for laboratory-test diagnosis.

Components
----------
1. Differentiable Reference-Range Encoder (DRRE)
   Each analyte x_j is mapped to a range-relative coordinate
        z_j = (t(x_j) - c~_j) / w~_j ,   t = log for log-normal analytes, identity otherwise
   where the clinical reference interval [l_j, u_j] (optionally sex-specific) gives the prior
   centre c_j and width w_j, and RefNet learns a bounded correction
        c~_j = c_j + w_j * dc_j ,   w~_j = w_j * exp(ds_j).
   The coordinate is expanded into a 6-d "clinical state" vector
        phi_j = [mu_low, mu_normal, mu_high, log1p(excess_low), log1p(excess_high), position]
   using fuzzy (sigmoidal, learnable-temperature) membership functions.
2. Prior-anchored boundary regularisation:  lambda * sum_j (dc_j^2 + ds_j^2)
   keeps learned boundaries close to clinical knowledge, and the learned shift is itself an
   interpretable, data-driven estimate of the disease-relevant decision boundary.
3. State tokens + Transformer interaction branch: phi_j is projected to a d-dim token
   (with a learned "missing" token per analyte), contextualised by self-attention with a
   [CLS] token that captures cross-analyte interactions.
4. Additive clinical-state head: logit = b + sum_j f_j(phi_j) + g * h(CLS).
   f_j is linear in the clinical-state vector, so every prediction decomposes into
   per-analyte low/normal/high contributions plus an interaction residual.
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_STATE = 6


class RefNetModule(nn.Module):
    def __init__(self, n_lab, n_oth, log_flags, d=32, n_layers=2, n_heads=4, dropout=0.1,
                 encoding="fuzzy", learn_bounds=True, additive=True, interaction=True,
                 attention=True, tau0=0.1):
        super().__init__()
        self.n_lab, self.n_oth = n_lab, n_oth
        self.encoding, self.learn_bounds = encoding, learn_bounds
        self.additive, self.interaction, self.attention = additive, interaction, attention
        self.register_buffer("log_flags", torch.as_tensor(log_flags, dtype=torch.bool))
        n_in = N_STATE if encoding == "fuzzy" else 1
        # learnable boundary corrections (DRRE)
        self.dc = nn.Parameter(torch.zeros(n_lab))
        self.ds = nn.Parameter(torch.zeros(n_lab))
        self.t_raw = nn.Parameter(torch.full((n_lab,), math.log(math.exp(tau0 - 0.02) - 1)))
        # tokenisers
        self.W_lab = nn.Parameter(torch.randn(n_lab, n_in, d) / math.sqrt(n_in))
        self.b_lab = nn.Parameter(torch.zeros(n_lab, d))
        self.miss_lab = nn.Parameter(torch.randn(n_lab, d) * 0.02)
        self.W_oth = nn.Parameter(torch.randn(max(n_oth, 1), d))
        self.b_oth = nn.Parameter(torch.zeros(max(n_oth, 1), d))
        self.miss_oth = nn.Parameter(torch.randn(max(n_oth, 1), d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        n_tok = n_lab + n_oth
        if interaction:
            if attention:
                layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout,
                                                   batch_first=True, norm_first=True)
                self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
                self.int_head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))
            else:  # ablation: plain MLP over concatenated tokens
                self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(n_tok * d, 2 * d), nn.ReLU(),
                                             nn.Dropout(dropout), nn.Linear(2 * d, d), nn.ReLU())
                self.int_head = nn.Linear(d, 1)
        if additive:
            self.A_lab = nn.Parameter(torch.zeros(n_lab, n_in))
            self.a_lab_miss = nn.Parameter(torch.zeros(n_lab))
            self.a_oth = nn.Parameter(torch.zeros(max(n_oth, 1)))
            self.a_oth_miss = nn.Parameter(torch.zeros(max(n_oth, 1)))
        self.bias = nn.Parameter(torch.zeros(1))

    # ---------------------------------------------------------------- encoder
    def boundaries(self, lo, hi):
        """Transformed-domain prior centre/width and learned centre/width."""
        lf = self.log_flags
        tlo = torch.where(lf, torch.log(lo.clamp_min(1e-3)), lo)
        thi = torch.where(lf, torch.log(hi.clamp_min(1e-3)), hi)
        c, w = (tlo + thi) / 2, (thi - tlo).clamp_min(1e-6)
        if self.learn_bounds:
            return c, w, c + w * self.dc, w * torch.exp(self.ds)
        return c, w, c, w

    def state(self, x, lo, hi):
        """Clinical-state vector phi (B, J, 6) for raw analyte values x (NaN-free)."""
        _, _, ct, wt = self.boundaries(lo, hi)
        tx = torch.where(self.log_flags, torch.log(x.clamp_min(1e-3)), x)
        z = (tx - ct) / wt
        tau = 0.02 + F.softplus(self.t_raw)
        a_hi, a_lo = (z - 0.5) / tau, (-z - 0.5) / tau
        mu_hi, mu_lo = torch.sigmoid(a_hi), torch.sigmoid(a_lo)
        mu_n = (1 - mu_hi - mu_lo).clamp_min(0)
        r_hi = torch.log1p(tau * F.softplus(a_hi))
        r_lo = torch.log1p(tau * F.softplus(a_lo))
        pos = 2 * z.clamp(-0.5, 0.5)
        return torch.stack([mu_lo, mu_n, mu_hi, r_lo, r_hi, pos], -1), z

    def forward(self, x_lab, m_lab, lo, hi, x_oth, m_oth, return_parts=False):
        if self.encoding == "fuzzy":
            phi, _ = self.state(x_lab, lo, hi)
        else:  # raw standardised value (ablation / FT-Transformer)
            phi = x_lab.unsqueeze(-1)
        phi = phi * (~m_lab).unsqueeze(-1)
        tok_lab = torch.einsum("bjk,jkd->bjd", phi, self.W_lab) + self.b_lab + m_lab.unsqueeze(-1) * self.miss_lab
        parts = []
        toks = [tok_lab]
        if self.n_oth:
            xo = x_oth * (~m_oth)
            toks.append(xo.unsqueeze(-1) * self.W_oth + self.b_oth + m_oth.unsqueeze(-1) * self.miss_oth)
        tokens = torch.cat(toks, 1)
        logit = self.bias.expand(x_lab.shape[0])
        contrib = None
        if self.additive:
            c_lab = (phi * self.A_lab).sum(-1) + m_lab * self.a_lab_miss
            contrib = c_lab
            if self.n_oth:
                c_oth = xo * self.a_oth + m_oth * self.a_oth_miss
                contrib = torch.cat([c_lab, c_oth], 1)
            logit = logit + contrib.sum(1)
        inter = torch.zeros_like(logit)
        if self.interaction:
            if self.attention:
                h = self.encoder(torch.cat([self.cls.expand(tokens.shape[0], -1, -1), tokens], 1))[:, 0]
            else:
                h = self.encoder(tokens)
            inter = self.int_head(h).squeeze(-1)
            logit = logit + inter
        if return_parts:
            return logit, contrib, inter
        return logit

    def prior_penalty(self):
        return (self.dc ** 2).sum() + (self.ds ** 2).sum()


class RefNetClassifier:
    """sklearn-style wrapper. ``fit(ds_train, ds_val)`` with TabularDataset objects."""

    def __init__(self, encoding="fuzzy", learn_bounds=True, anchor=0.05, additive=True,
                 interaction=True, attention=True, d=32, n_layers=2, n_heads=4, dropout=0.1,
                 lr=1e-3, weight_decay=1e-4, batch_size=64, max_epochs=300, patience=30,
                 bounds_override=None, seed=0, verbose=False):
        self.__dict__.update(locals()); del self.__dict__["self"]

    # ------------------------------------------------------------ tensors
    def _tensors(self, ds, idx=None):
        X = ds.X
        xl = X[ds.lab_cols].values.astype(np.float32)
        xo = X[ds.other_cols].values.astype(np.float32) if ds.other_cols else np.zeros((len(X), 0), np.float32)
        ml, mo = np.isnan(xl), np.isnan(xo)
        lo, hi = ds.bounds()
        if self.bounds_override is not None:      # e.g. data-derived quantile ranges (ablation)
            lo = np.broadcast_to(self.bounds_override[0], lo.shape).astype(np.float32).copy()
            hi = np.broadcast_to(self.bounds_override[1], hi.shape).astype(np.float32).copy()
        if self.encoding == "fuzzy":
            xl = np.where(ml, (lo + hi) / 2, xl)
        else:
            xl = np.where(ml, 0.0, (xl - self.mu_l_) / self.sd_l_)
        xo = np.where(mo, 0.0, (xo - self.mu_o_) / self.sd_o_)
        T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
        return (T(xl), T(ml, torch.bool), T(lo), T(hi), T(xo), T(mo, torch.bool))

    def fit(self, ds, ds_val):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        xl = ds.X[ds.lab_cols].values.astype(float)
        self.mu_l_, self.sd_l_ = np.nanmean(xl, 0), np.nanstd(xl, 0) + 1e-6
        xo = ds.X[ds.other_cols].values.astype(float) if ds.other_cols else np.zeros((len(ds.X), 0))
        self.mu_o_ = np.nan_to_num(np.nanmean(xo, 0)) if xo.shape[1] else np.zeros(0)
        self.sd_o_ = np.nan_to_num(np.nanstd(xo, 0), nan=1.0) + 1e-6 if xo.shape[1] else np.ones(0)
        self.net_ = RefNetModule(len(ds.lab_cols), len(ds.other_cols), ds.log_flags(), d=self.d,
                                 n_layers=self.n_layers, n_heads=self.n_heads, dropout=self.dropout,
                                 encoding=self.encoding, learn_bounds=self.learn_bounds,
                                 additive=self.additive, interaction=self.interaction, attention=self.attention)
        tr, va = self._tensors(ds), self._tensors(ds_val)
        ytr = torch.as_tensor(ds.y, dtype=torch.float32)
        yva = torch.as_tensor(ds_val.y, dtype=torch.float32)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        n = len(ytr); best, best_state, wait = np.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        self.history_ = []
        for ep in range(self.max_epochs):
            self.net_.train()
            perm = torch.randperm(n, generator=g)
            for s in range(0, n, self.batch_size):
                b = perm[s:s + self.batch_size]
                if len(b) < 2:
                    continue
                out = self.net_(*[t[b] for t in tr])
                loss = F.binary_cross_entropy_with_logits(out, ytr[b])
                if self.learn_bounds and self.anchor > 0 and self.encoding == "fuzzy":
                    loss = loss + self.anchor * self.net_.prior_penalty() / max(n // self.batch_size, 1)
                opt.zero_grad(); loss.backward(); opt.step()
            self.net_.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(self.net_(*va), yva).item()
            self.history_.append(vl)
            if vl < best - 1e-5:
                best, best_state, wait = vl, copy.deepcopy(self.net_.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.n_epochs_ = ep + 1
        return self

    def predict_proba(self, ds):
        self.net_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net_(*self._tensors(ds))).numpy()
        return np.c_[1 - p, p]

    def explain(self, ds):
        """Per-feature additive contributions (logit scale), interaction residual and bias."""
        self.net_.eval()
        with torch.no_grad():
            logit, contrib, inter = self.net_(*self._tensors(ds), return_parts=True)
        return contrib.numpy(), inter.numpy(), float(self.net_.bias)

    def learned_ranges(self, ds):
        """Return prior and learned reference interval (in original units) per lab column."""
        lo, hi = ds.bounds()
        with torch.no_grad():
            c, w, ct, wt = self.net_.boundaries(torch.as_tensor(lo), torch.as_tensor(hi))
        c, w, ct, wt = [a.numpy() for a in (c, w, ct, wt)]
        lf = ds.log_flags()
        inv = lambda v: np.where(lf, np.exp(v), v)
        return lo, hi, inv(ct - wt / 2), inv(ct + wt / 2)
