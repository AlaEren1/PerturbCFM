"""Neural + optimal-transport architecture of PerturbCFM (plan sections 2.3 - 2.5).

Modules
-------
``NBManifoldVAE``          Module A. Negative-Binomial count VAE: raw UMI counts <-> latent manifold z.
``EpistaticGATv2Encoder``  Module B. Prior-graph GATv2 + set attention (+ learnable Hill saturation) -> e_p.
``AdaLNZeroVectorField``   Module C. adaLN-Zero residual MLP, v_theta(z_t, t | e_p, c); exactly 0 at init.
``MinibatchOTSolver``      Per-group Kantorovich / Sinkhorn coupling with POT; never mixes groups.
``PerturbCFM``             Master module: losses for both training phases, CFG field, ODE sampling.

What the code does NOT claim
----------------------------
* The adaLN-Zero "identity" holds in *latent* space: at initialisation the ODE returns z_0 exactly, and the
  prediction is decoder(z_0), i.e. a reconstruction of the control cell, not the control cell itself.
* CFG here is standard classifier-free guidance. The null token is trained against the *perturbed* targets, so
  v(.|null) learns the context's average-perturbation field, not "no perturbation". Guidance w > 1 therefore
  extrapolates away from the average perturbation. That is a regularised conditional generator, not a causal
  estimator. Treat "causal" as a name, not a property.
* There is no dose information in the data pipeline. "Dosage" is a learnable per-modality efficacy fed through a
  Hill curve (plus an optional per-target ``pert_dose`` argument that defaults to 1). It is not identifiable
  from Norman/Replogle-style data.
"""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import ot
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GATv2Conv
from torchdiffeq import odeint

from .dataset import PriorGraph
from .utils import (
    CFGConfig,
    ModelConfig,
    ODEConfig,
    OTConfig,
    PerturbEncoderConfig,
    VAEConfig,
    VectorFieldConfig,
)

__all__ = [
    "NBManifoldVAE",
    "SignedHill",
    "SetAttentionBlock",
    "EpistaticGATv2Encoder",
    "AdaLNZeroBlock",
    "AdaLNZeroVectorField",
    "MinibatchOTSolver",
    "PerturbCFM",
]

logger = logging.getLogger(__name__)

_LOGVAR_MIN, _LOGVAR_MAX = -12.0, 8.0
_LOG_THETA_MIN, _LOG_THETA_MAX = -8.0, 12.0
_TIME_SCALE = 1000.0  # t in [0, 1] is scaled so the sinusoidal embedding actually varies


# =========================================================================== #
# Small helpers
# =========================================================================== #
def _inv_softplus(x: float) -> float:
    """Inverse of softplus for a positive scalar (used to initialise constrained parameters)."""
    return math.log(math.expm1(x))


def _zero_init(module: nn.Linear) -> None:
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


def _mlp(sizes: List[int], dropout: float) -> nn.Sequential:
    layers: List[nn.Module] = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers += [nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.SiLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


# =========================================================================== #
# Module A: Negative-Binomial manifold VAE
# =========================================================================== #
class NBManifoldVAE(nn.Module):
    """Count-aware VAE (plan 2.3).

    Encoder  q(z | log-normalised x, context) = N(mu, diag(sigma^2)).
    Decoder  rho = softmax(f(z, context)) over the G selected genes; counts ~ NB(mean = l * rho, theta_g).

    ``l`` is the library size summed over the same G genes the softmax spans (as produced by the data
    module). The decoder therefore models composition within the selected genes, not the full transcriptome.
    """

    def __init__(self, n_genes: int, n_contexts: int, cfg: VAEConfig, target_sum: float = 1.0e4) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_genes = n_genes
        self.latent_dim = cfg.latent_dim
        self.target_sum = float(target_sum)

        self.context_embedding = nn.Embedding(n_contexts, cfg.context_embed_dim)
        hidden = list(cfg.hidden_dims)
        self.encoder = _mlp([n_genes + cfg.context_embed_dim, *hidden], cfg.dropout)
        self.to_mu = nn.Linear(hidden[-1], cfg.latent_dim)
        self.to_logvar = nn.Linear(hidden[-1], cfg.latent_dim)
        self.decoder = _mlp([cfg.latent_dim + cfg.context_embed_dim, *reversed(hidden)], cfg.dropout)
        self.to_logits = nn.Linear(hidden[0], n_genes)

        shape = (n_genes,) if cfg.dispersion == "gene" else (n_contexts, n_genes)
        self.log_theta = nn.Parameter(torch.zeros(shape))  # theta = 1 at init; learned

    # ---- encoding / decoding ------------------------------------------------
    def encode(self, lognorm: Tensor, context: Tensor) -> Tuple[Tensor, Tensor]:
        h = self.encoder(torch.cat([lognorm, self.context_embedding(context)], dim=-1))
        return self.to_mu(h), self.to_logvar(h).clamp(_LOGVAR_MIN, _LOGVAR_MAX)

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode_log_rho(self, z: Tensor, context: Tensor) -> Tensor:
        """log of the compositional frequencies rho in the (G-1)-simplex."""
        h = self.decoder(torch.cat([z, self.context_embedding(context)], dim=-1))
        return F.log_softmax(self.to_logits(h), dim=-1)

    def log_inverse_dispersion(self, context: Tensor) -> Tensor:
        theta = self.log_theta if self.log_theta.ndim == 1 else self.log_theta[context]
        return theta.clamp(_LOG_THETA_MIN, _LOG_THETA_MAX)

    # ---- likelihood -----------------------------------------------------------
    @staticmethod
    def nb_log_prob(counts: Tensor, log_mean: Tensor, log_theta: Tensor) -> Tensor:
        """log NB(x | mean, theta), evaluated in log space (no division by tiny means).

        log p = lgamma(x+th) - lgamma(th) - lgamma(x+1) + th (log th - log(th+mu)) + x (log mu - log(th+mu))
        """
        counts, log_mean, log_theta = counts.float(), log_mean.float(), log_theta.float()
        theta = log_theta.exp()
        log_theta_mu = torch.logaddexp(log_theta, log_mean)
        return (
            torch.lgamma(counts + theta)
            - torch.lgamma(theta)
            - torch.lgamma(counts + 1.0)
            + theta * (log_theta - log_theta_mu)
            + counts * (log_mean - log_theta_mu)
        )

    def expected_lognorm(self, log_rho: Tensor) -> Tensor:
        """Deterministic readout on the scale of the input: log(1 + target_sum * rho)."""
        return torch.log1p(self.target_sum * log_rho.exp())

    @staticmethod
    def sample_counts(mean: Tensor, theta: Tensor) -> Tensor:
        """Draw NB counts as a Gamma-Poisson mixture: lambda ~ Gamma(theta, theta/mean), x ~ Poisson(lambda)."""
        mean = mean.clamp_min(1e-8)
        theta = theta.expand_as(mean)
        lam = torch.distributions.Gamma(theta, theta / mean).sample()
        return torch.poisson(lam)

    # ---- training objective -----------------------------------------------------
    def loss(self, batch: Mapping[str, Tensor], beta: Optional[float] = None) -> Dict[str, Tensor]:
        """Negative ELBO (per cell, averaged over the batch).

        ``beta`` overrides ``cfg.beta_kl`` (the trainer owns the KL warm-up schedule).
        Returns ``loss`` (differentiable) and detached ``nll``, ``kl``, ``log1p`` components.
        """
        beta = self.cfg.beta_kl if beta is None else beta
        lognorm, counts, libsize, context = batch["lognorm"], batch["counts"], batch["libsize"], batch["context"]
        mu, logvar = (t.float() for t in self.encode(lognorm, context))  # KL and likelihood in fp32 under autocast
        z = self.reparameterize(mu, logvar)
        log_rho = self.decode_log_rho(z, context)
        log_mean = torch.log(libsize.clamp_min(1.0)).unsqueeze(-1) + log_rho
        nll = -self.nb_log_prob(counts, log_mean, self.log_inverse_dispersion(context)).sum(-1)
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(-1)
        total = nll + beta * kl
        log1p_term = torch.zeros_like(nll)
        if self.cfg.log1p_weight > 0:
            log1p_term = (self.expected_lognorm(log_rho) - lognorm).pow(2).sum(-1)
            total = total + self.cfg.log1p_weight * log1p_term
        return {
            "loss": total.mean(),
            "nll": nll.detach().mean(),
            "kl": kl.detach().mean(),
            "log1p": log1p_term.detach().mean(),
        }

    def forward(self, batch: Mapping[str, Tensor], beta: Optional[float] = None) -> Dict[str, Tensor]:
        return self.loss(batch, beta)

    @torch.no_grad()
    def latent_report(self, lognorm: Tensor, context: Tensor, active_threshold: float = 0.01) -> Dict[str, float]:
        """Posterior-collapse diagnostic; log this at every evaluation.

        ``active_units`` = latent dims whose posterior mean varies across cells (variance > threshold, the
        Burda et al. criterion). With 0 active units the decoder ignores z and the flow has nothing to transport:
        the OT-CFM loss then looks excellent (~0) while the model is vacuous. Lower ``beta_kl`` if this happens.
        """
        was_training = self.training
        self.eval()
        mu, logvar = self.encode(lognorm, context)
        self.train(was_training)
        kl_per_dim = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).mean(0)
        active = int((mu.var(0) > active_threshold).sum())
        if active == 0:
            logger.warning("POSTERIOR COLLAPSE: 0/%d active latent dims (beta_kl=%g). The flow model would be vacuous.", self.latent_dim, self.cfg.beta_kl)
        return {"active_units": float(active), "active_frac": active / self.latent_dim, "kl_per_cell": float(kl_per_dim.sum())}


# =========================================================================== #
# Module B: epistatic perturbation encoder
# =========================================================================== #
class SignedHill(nn.Module):
    """Per-channel signed Hill saturation  f(x) = V * sign(x) |x|^n / (K^n + |x|^n).

    ``K = softplus(.) > 0`` (half-saturation), ``n = 1 + softplus(.) >= 1`` (cooperativity), ``V > 0`` (ceiling).
    n >= 1 is enforced so the slope at 0 is finite; |x|^(n-1) is evaluated as exp((n-1) log(|x|+eps)) so the
    gradient is finite at x = 0. f is odd, monotone, bounded by V, and ~linear for |x| << K when n = 1.
    """

    def __init__(self, channels: int, k_init: float = 1.0, n_init: float = 1.5, v_init: float = 1.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.raw_k = nn.Parameter(torch.full((channels,), _inv_softplus(k_init)))
        self.raw_n = nn.Parameter(torch.full((channels,), _inv_softplus(max(n_init - 1.0, 1e-3))))
        self.raw_v = nn.Parameter(torch.full((channels,), _inv_softplus(v_init)))

    @property
    def k(self) -> Tensor:
        return F.softplus(self.raw_k)

    @property
    def n(self) -> Tensor:
        return 1.0 + F.softplus(self.raw_n)

    @property
    def v(self) -> Tensor:
        return F.softplus(self.raw_v)

    def forward(self, x: Tensor) -> Tensor:
        n, k = self.n, self.k
        log_abs = torch.log(x.abs() + self.eps)
        numerator = x * torch.exp((n - 1.0) * log_abs)  # sign(x) |x|^n
        denominator = torch.exp(n * torch.log(k)) + torch.exp(n * log_abs)  # K^n + |x|^n
        return self.v * numerator / denominator


class DoseHill(nn.Module):
    """Hill dose-response gate per CRISPR modality: activity = d^n / (K^n + d^n) in (0, 1).

    Written as sigmoid(n (log d - log K)), which is the same function but stable for tiny d. The effective dose is
    ``d = dose * exp(s_modality)`` where ``s`` is a learnable per-modality efficacy (init 0) and ``dose`` is an
    optional per-target multiplier (default 1). With the default dose this is a learned per-modality scalar gate;
    it does not claim to recover a real dose-response.
    """

    def __init__(self, n_modalities: int, k_init: float = 1.0, n_init: float = 1.5) -> None:
        super().__init__()
        self.log_efficacy = nn.Parameter(torch.zeros(n_modalities))
        self.raw_k = nn.Parameter(torch.full((n_modalities,), _inv_softplus(k_init)))
        self.raw_n = nn.Parameter(torch.full((n_modalities,), _inv_softplus(max(n_init - 1.0, 1e-3))))

    def forward(self, modality: Tensor, dose: Optional[Tensor] = None) -> Tensor:
        log_d = self.log_efficacy[modality]
        if dose is not None:
            log_d = log_d + torch.log(dose.clamp_min(1e-6))
        k = F.softplus(self.raw_k)[modality]
        n = 1.0 + F.softplus(self.raw_n)[modality]
        return torch.sigmoid(n * (log_d - torch.log(k)))


class SetAttentionBlock(nn.Module):
    """Pre-LN multi-head self-attention + FFN over the (padded) set of perturbed targets.

    ``key_mask`` is True for REAL tokens. Padded keys receive a large negative logit (finite, not -inf, so a
    fully padded row cannot produce NaN). ``log_bias`` (P, K) is added to the key logits: tokens with low Hill
    activity are attended to less.
    """

    def __init__(self, dim: int, heads: int, dropout: float, ffn_ratio: float = 2.0) -> None:
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, int(dim * ffn_ratio)), nn.GELU(), nn.Dropout(dropout), nn.Linear(int(dim * ffn_ratio), dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, key_mask: Tensor, log_bias: Optional[Tensor] = None) -> Tensor:
        p, k, d = x.shape
        q, key, v = self.qkv(self.norm1(x)).reshape(p, k, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        neg = torch.finfo(x.dtype).min / 4
        bias = torch.where(key_mask, 0.0, neg).to(x.dtype)
        if log_bias is not None:
            bias = bias + log_bias.to(x.dtype)
        out = F.scaled_dot_product_attention(q, key, v, attn_mask=bias[:, None, None, :], dropout_p=self.dropout if self.training else 0.0)
        token = key_mask.unsqueeze(-1).to(x.dtype)
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(p, k, d))) * token
        x = x + self.drop(self.ffn(self.norm2(x))) * token
        return x


class EpistaticGATv2Encoder(nn.Module):
    """Perturbation encoder e_p = Pool(MHSA(tokens)) + phi_pair(sum_{j<r} u_j * u_r)   (plan 2.4).

    1. Node states H: [prior features | learnable embedding] -> Linear -> L x (GATv2 + residual + LayerNorm), run
       once per forward over the whole prior graph. Per-source multiplex edge weights are edge features.
    2. Tokens: h_{u_j} + psi_mod(m_j) + basal-expression term, scaled by a Hill *dose* activity a_j in (0, 1).
    3. Set attention (multi-head self-attention) over the tokens of one perturbation.
    4. Pooling: sigmoid-gated SUM over tokens, then a signed Hill *combination* saturation. A softmax-normalised
       average (the usual attention pooling) cannot represent super-additivity, and a plain sum has no
       saturation, so the gated sum + Hill is how a diminishing-returns combination prior is expressed.
    5. Pair term: ((sum u)^2 - sum u^2) / 2 with u_j = a_j h_j, through a bias-free MLP: exactly 0 for singletons.

    Non-targeting controls (no valid token) get e = 0 exactly. Output is invariant to target order and to the
    content of padded slots.
    """

    def __init__(self, graph: PriorGraph, n_modalities: int, cfg: PerturbEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dim = cfg.hidden_dim
        n_nodes, feat_dim = graph.node_features.shape

        # Graph tensors: moved with .to(device) but not stored in checkpoints (prior_graph.pt is saved by the data module).
        self.register_buffer("node_features", graph.node_features.float(), persistent=False)
        self.register_buffer("edge_index", graph.edge_index.long(), persistent=False)
        edge_feat = torch.cat([graph.edge_weight.float().unsqueeze(-1), graph.edge_attr.float()], dim=-1)
        self.register_buffer("edge_features", edge_feat, persistent=False)
        basal = graph.basal_expr.float()
        measured = graph.measured_mask.bool()
        mean, std = basal[measured].mean(), basal[measured].std().clamp_min(1e-6)
        basal_feat = torch.stack([torch.where(measured, (basal - mean) / std, torch.zeros_like(basal)), measured.float()], dim=-1)
        self.register_buffer("basal_features", basal_feat, persistent=False)

        self.node_in = nn.Linear(feat_dim + cfg.learnable_node_dim, dim)
        self.node_embedding = nn.Embedding(n_nodes, cfg.learnable_node_dim) if cfg.learnable_node_dim > 0 else None
        if self.node_embedding is not None:
            nn.init.normal_(self.node_embedding.weight, std=0.01)  # tiny: unseen targets must be driven by prior features
        edge_dim = edge_feat.shape[-1] if cfg.use_edge_attr else None
        self.gat = nn.ModuleList(
            [
                GATv2Conv(dim, dim // cfg.gat_heads, heads=cfg.gat_heads, concat=True, dropout=cfg.dropout, edge_dim=edge_dim, add_self_loops=True, fill_value="mean")
                for _ in range(cfg.n_gat_layers)
            ]
        )
        self.gat_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(cfg.n_gat_layers)])
        self.gat_drop = nn.Dropout(cfg.dropout)

        self.modality_embedding = nn.Embedding(n_modalities, dim)
        self.basal_proj = nn.Linear(2, dim) if cfg.use_basal_expression else None
        self.dose_hill = DoseHill(n_modalities, cfg.hill_k_init, cfg.hill_n_init) if cfg.use_hill else None
        self.set_layers = nn.ModuleList([SetAttentionBlock(dim, cfg.set_heads, cfg.dropout) for _ in range(cfg.n_set_layers)])
        self.set_norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.combination_hill = SignedHill(dim, cfg.hill_k_init, cfg.hill_n_init) if cfg.use_hill else None
        self.pair_mlp = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.SiLU(), nn.Linear(dim, dim, bias=False))

    @property
    def out_dim(self) -> int:
        return self.cfg.hidden_dim

    def node_states(self) -> Tensor:
        """Structure-informed embeddings H for every graph node: (n_nodes, d_p)."""
        x = self.node_features
        if self.node_embedding is not None:
            emb = self.node_embedding.weight
            if self.training and self.cfg.node_embed_dropout > 0:
                emb = emb * (torch.rand(emb.shape[0], 1, device=emb.device) >= self.cfg.node_embed_dropout).to(emb.dtype)
            x = torch.cat([x, emb], dim=-1)
        h = self.node_in(x)
        edge_attr = self.edge_features if self.cfg.use_edge_attr else None
        for conv, norm in zip(self.gat, self.gat_norm):
            h = norm(h + self.gat_drop(conv(h, self.edge_index, edge_attr)))
        return h

    def forward(
        self,
        pert_nodes: Tensor,
        pert_modality: Tensor,
        pert_mask: Tensor,
        pert_dose: Optional[Tensor] = None,
        *,
        return_aux: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
        """pert_* are (P, K); ``pert_mask`` is True for real targets. Returns e_p of shape (P, d_p)."""
        mask = pert_mask.bool()
        mask_f = mask.unsqueeze(-1).to(torch.float32)
        h = self.node_states()[pert_nodes]  # (P, K, d_p)

        if self.dose_hill is not None:
            activity = self.dose_hill(pert_modality, pert_dose) * mask
        else:
            activity = mask.to(h.dtype)
        a = activity.unsqueeze(-1)

        tok = h + self.modality_embedding(pert_modality)
        if self.basal_proj is not None:
            tok = tok + self.basal_proj(self.basal_features[pert_nodes])
        tok = a * tok
        log_bias = torch.log(activity.clamp_min(1e-6))
        for layer in self.set_layers:
            tok = layer(tok, mask, log_bias)
        tok = self.set_norm(tok) * mask_f

        pooled = (torch.sigmoid(self.gate(tok)) * self.value(tok) * mask_f).sum(dim=1)  # (P, d_p)
        combined = self.combination_hill(pooled) if self.combination_hill is not None else pooled

        u = a * h * mask_f
        pair_input = 0.5 * (u.sum(dim=1).pow(2) - u.pow(2).sum(dim=1))
        pair = self.pair_mlp(pair_input)

        e = (combined + pair) * mask.any(dim=1, keepdim=True).to(h.dtype)
        if return_aux:
            return e, {"activity": activity, "pooled": pooled, "combined": combined, "pair": pair}
        return e


# =========================================================================== #
# Module C: adaLN-Zero vector field
# =========================================================================== #
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: float = 10000.0, scale: float = _TIME_SCALE) -> None:
        super().__init__()
        half = dim // 2
        self.scale = scale
        self.register_buffer("freqs", torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half), persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        args = (t.float() * self.scale).unsqueeze(-1) * self.freqs
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class AdaLNZeroBlock(nn.Module):
    """x <- x + gate * MLP(LN(x) * (1 + scale) + shift), with (shift, scale, gate) = Linear(SiLU(cond)).

    The modulation Linear is zero-initialised, so gate = 0 and the block is exactly the identity at init.
    LayerNorm has no affine parameters of its own: the modulation supplies them.
    """

    def __init__(self, hidden_dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        inner = max(int(hidden_dim * mlp_ratio), 1)
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, inner), nn.GELU(), nn.Dropout(dropout), nn.Linear(inner, hidden_dim))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 3 * hidden_dim))
        _zero_init(self.modulation[-1])

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        shift, scale, gate = self.modulation(cond).chunk(3, dim=-1)
        return x + gate * self.mlp(self.norm(x) * (1.0 + scale) + shift)


class AdaLNZeroFinalLayer(nn.Module):
    """adaLN + output projection, both zero-initialised: output is exactly 0 at init."""

    def __init__(self, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        self.proj = nn.Linear(hidden_dim, out_dim)
        _zero_init(self.modulation[-1])
        _zero_init(self.proj)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        shift, scale = self.modulation(cond).chunk(2, dim=-1)
        return self.proj(self.norm(x) * (1.0 + scale) + shift)


class AdaLNZeroVectorField(nn.Module):
    """v_theta(z_t, t | e_p, c): stack of adaLN-Zero residual blocks modulated by [time, e_p, context].

    Blocks are MLPs, not attention: the state is one latent vector per cell, so there is no token axis to attend
    over. Two things are zero-initialised, and both are needed for v == 0 at init: every block's modulation
    (gates = 0 -> blocks are identities) and the final layer's modulation + projection (the projection of the
    block stack is otherwise non-zero even with all gates closed).
    """

    def __init__(self, latent_dim: int, n_contexts: int, pert_dim: int, cfg: VectorFieldConfig) -> None:
        super().__init__()
        hidden = cfg.hidden_dim
        self.latent_dim = latent_dim
        self.in_proj = nn.Linear(latent_dim, hidden)
        self.time_embedding = SinusoidalTimeEmbedding(cfg.time_embed_dim)
        self.time_mlp = nn.Sequential(nn.Linear(cfg.time_embed_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.context_embedding = nn.Embedding(n_contexts, cfg.context_embed_dim)
        self.context_proj = nn.Linear(cfg.context_embed_dim, hidden)
        self.pert_proj = nn.Linear(pert_dim, hidden)
        self.blocks = nn.ModuleList([AdaLNZeroBlock(hidden, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.depth)])
        self.final = AdaLNZeroFinalLayer(hidden, latent_dim)

    def forward(self, z: Tensor, t: Tensor, e: Tensor, context: Tensor) -> Tensor:
        """z (N, d), t scalar or (N,), e (N, d_p), context (N,) -> v (N, d)."""
        if t.ndim == 0:
            t = t.expand(z.shape[0])
        cond = self.time_mlp(self.time_embedding(t)) + self.pert_proj(e) + self.context_proj(self.context_embedding(context))
        h = self.in_proj(z)
        for block in self.blocks:
            h = block(h, cond)
        return self.final(h, cond)


# =========================================================================== #
# Minibatch optimal transport
# =========================================================================== #
class MinibatchOTSolver:
    """Minibatch OT coupling with POT, solved separately for every group.

    Each group from `ContextStratifiedSampler` is one (context, perturbation): B control latents and B perturbed
    latents. ``match_groups`` solves one B x B problem per group, so a control cell can only be paired with a
    perturbed cell of the same context AND perturbation. ``match_flat`` is the general entry point for a flat
    batch with context labels: it solves one problem per context and refuses a context that has no counterpart.

    Cost = squared Euclidean distance on detached latents, rescaled by its mean (so ``reg`` is relative to the
    batch cost scale, as documented in the config). ``exact`` uses ``ot.emd`` (equal uniform marginals give a
    permutation); ``sinkhorn`` uses log-domain Sinkhorn and samples a partner from each row of the plan.
    POT runs single-threaded on the CPU: expect a few ms per 128 x 128 group.
    """

    def __init__(self, cfg: OTConfig, max_iter: int = 5_000_000) -> None:
        self.cfg = cfg
        self.max_iter = max_iter
        self._warned = False

    # ---- plan -------------------------------------------------------------------
    def plan(self, x0: np.ndarray, x1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (transport plan (n0, n1), unscaled squared-distance cost) for float64 point clouds."""
        cost = ot.dist(x0, x1, metric="sqeuclidean")
        scale = float(cost.mean())
        a = np.full(x0.shape[0], 1.0 / x0.shape[0])
        b = np.full(x1.shape[0], 1.0 / x1.shape[0])
        if not np.isfinite(scale) or scale <= 0.0:
            return np.outer(a, b), cost  # degenerate cloud: every coupling costs the same
        scaled = np.ascontiguousarray(cost / scale)
        if self.cfg.method == "sinkhorn":
            plan = ot.sinkhorn(a, b, scaled, reg=self.cfg.reg, method="sinkhorn_log", numItermax=5000, stopThr=1e-9)
            if np.isfinite(plan).all() and np.abs(plan.sum(1) - a).max() < 1e-4 / max(a.size, 1):
                return plan, cost
            if not self._warned:
                logger.warning("Sinkhorn did not converge (reg=%.3g); falling back to exact EMD for this and similar groups.", self.cfg.reg)
                self._warned = True
        plan, info = ot.emd(a, b, scaled, numItermax=self.max_iter, log=True)
        if info.get("warning") and not self._warned:
            logger.warning("ot.emd: %s", info["warning"])
            self._warned = True
        return plan, cost

    @staticmethod
    def _sample_partners(plan: np.ndarray) -> Tensor:
        probs = torch.from_numpy(np.clip(plan, 0.0, None))
        row = probs.sum(1, keepdim=True)
        probs = torch.where(row > 0, probs / row.clamp_min(1e-300), torch.full_like(probs, 1.0 / probs.shape[1]))
        return torch.multinomial(probs, 1).squeeze(1)

    # ---- grouped / flat matching ---------------------------------------------------
    def match_groups(self, z0: Tensor, z1: Tensor) -> Tuple[Tensor, Dict[str, float]]:
        """z0, z1: (P, B, d). Returns ``idx`` (P, B) with ``z1[p, idx[p, i]]`` the partner of ``z0[p, i]``."""
        if z0.ndim != 3 or z0.shape != z1.shape:
            raise ValueError(f"expected two (P, B, d) tensors of equal shape, got {tuple(z0.shape)} and {tuple(z1.shape)}")
        p_groups, b, _ = z0.shape
        x0 = z0.detach().double().cpu().numpy()
        x1 = z1.detach().double().cpu().numpy()
        idx = torch.empty(p_groups, b, dtype=torch.long)
        ot_cost, indep_cost = 0.0, 0.0
        for g in range(p_groups):
            plan, cost = self.plan(np.ascontiguousarray(x0[g]), np.ascontiguousarray(x1[g]))
            idx[g] = self._sample_partners(plan)
            ot_cost += float(cost[np.arange(b), idx[g].numpy()].mean())
            indep_cost += float(cost.mean())
        info = {"ot_cost": ot_cost / p_groups, "independent_cost": indep_cost / p_groups}
        info["ot_cost_ratio"] = info["ot_cost"] / max(info["independent_cost"], 1e-12)
        return idx.to(z0.device), info

    def match_flat(self, z0: Tensor, context0: Tensor, z1: Tensor, context1: Tensor) -> Tuple[Tensor, Dict[str, float]]:
        """Flat batches (N0, d), (N1, d) with context labels. Returns, for every z0 row, the index of its z1 partner."""
        c0, c1 = context0.detach().cpu().numpy(), context1.detach().cpu().numpy()
        x0 = z0.detach().double().cpu().numpy()
        x1 = z1.detach().double().cpu().numpy()
        idx = torch.empty(x0.shape[0], dtype=torch.long)
        ot_cost, indep_cost = 0.0, 0.0
        for c in np.unique(c0):
            rows0, rows1 = np.flatnonzero(c0 == c), np.flatnonzero(c1 == c)
            if rows1.size == 0:
                raise ValueError(f"context {int(c)} has control cells but no perturbed cells in this batch; refusing to cross contexts")
            plan, cost = self.plan(np.ascontiguousarray(x0[rows0]), np.ascontiguousarray(x1[rows1]))
            local = self._sample_partners(plan).numpy()
            idx[torch.from_numpy(rows0)] = torch.from_numpy(rows1[local])
            ot_cost += float(cost[np.arange(rows0.size), local].sum())
            indep_cost += float(cost.mean() * rows0.size)
        n = x0.shape[0]
        info = {"ot_cost": ot_cost / n, "independent_cost": indep_cost / n}
        info["ot_cost_ratio"] = info["ot_cost"] / max(info["independent_cost"], 1e-12)
        return idx.to(z0.device), info


# =========================================================================== #
# Master module
# =========================================================================== #
class _GuidedField(nn.Module):
    """Callable ``f(t, z)`` for torchdiffeq: the CFG velocity of a fixed batch of conditions."""

    def __init__(self, model: "PerturbCFM", e: Tensor, context: Tensor, guidance_weight: float) -> None:
        super().__init__()
        self.model = model
        self.e = e
        self.context = context
        self.w = guidance_weight
        self.nfe = 0

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        self.nfe += 1
        return self.model.velocity(z, t, self.e, self.context, self.w)


class PerturbCFM(nn.Module):
    """NBManifoldVAE + EpistaticGATv2Encoder + AdaLNZeroVectorField + minibatch OT-CFM.

    Training (the trainer owns optimisers, schedules, EMA and the KL warm-up):

    * Phase 1: ``vae_loss`` on cell-level batches from ``vae_dataloader``.
    * Phase 2: ``freeze_vae(True)`` then ``flow_loss`` on grouped batches from ``flow_dataloader``.
      Flow latents are always stop-gradient (otherwise the flow loss can be minimised by shrinking the latent).

    Inference: ``generate`` encodes control cells, integrates dz/dt = v_CFG from t = 0 to 1 with torchdiffeq and
    decodes with the control cell's own library size.
    """

    def __init__(self, cfg: ModelConfig, dims: Mapping[str, int], graph: PriorGraph, target_sum: float = 1.0e4) -> None:
        super().__init__()
        self.cfg = cfg
        self.target_sum = float(target_sum)
        self.vae = NBManifoldVAE(dims["n_genes"], dims["n_contexts"], cfg.vae, target_sum)
        self.perturb_encoder = EpistaticGATv2Encoder(graph, dims["n_modalities"], cfg.perturb_encoder)
        self.vector_field = AdaLNZeroVectorField(cfg.vae.latent_dim, dims["n_contexts"], self.perturb_encoder.out_dim, cfg.vector_field)
        self.ot_solver = MinibatchOTSolver(cfg.ot)
        self._vae_frozen = False

    @classmethod
    def from_datamodule(cls, cfg: ModelConfig, datamodule: Any) -> "PerturbCFM":
        """Build from a set-up `PerturbSeqDataModule` (dims, prior graph and target_sum come from it)."""
        return cls(cfg, datamodule.dims, datamodule.graph, datamodule.cfg.target_sum)

    # ---- bookkeeping -------------------------------------------------------------------
    def vae_parameters(self) -> List[nn.Parameter]:
        return list(self.vae.parameters())

    def flow_parameters(self) -> List[nn.Parameter]:
        return [*self.perturb_encoder.parameters(), *self.vector_field.parameters()]

    def freeze_vae(self, frozen: bool = True) -> "PerturbCFM":
        """Freeze by ``requires_grad_(False)`` (not ``no_grad``): the NS-PB loss still needs d(decoder)/d(z_hat)."""
        self._vae_frozen = frozen
        self.vae.requires_grad_(not frozen)
        if frozen:
            self.vae.eval()
        return self

    def train(self, mode: bool = True) -> "PerturbCFM":
        super().train(mode)
        if self._vae_frozen:
            self.vae.eval()  # dropout inside a frozen VAE would randomise the OT latents
        return self

    def parameter_summary(self) -> Dict[str, int]:
        count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        return {"vae": count(self.vae), "perturb_encoder": count(self.perturb_encoder), "vector_field": count(self.vector_field)}

    # ---- phase 1 ----------------------------------------------------------------------
    def vae_loss(self, batch: Mapping[str, Tensor], beta: Optional[float] = None) -> Dict[str, Tensor]:
        return self.vae.loss(batch, beta)

    # ---- latents and conditions ---------------------------------------------------------
    def encode_latent(self, lognorm: Tensor, context: Tensor, sample: Optional[bool] = None) -> Tensor:
        """Latent for flow matching, no gradient. ``sample=None`` follows ``cfg.vae.flow_latent``."""
        sample = self.cfg.vae.flow_latent == "sample" if sample is None else sample
        # fp32 even under autocast: OT costs and the regression target z_1 - z_0 must not be bf16-rounded
        with torch.no_grad(), torch.autocast(device_type=lognorm.device.type, enabled=False):
            lead = lognorm.shape[:-1]
            mu, logvar = self.vae.encode(lognorm.reshape(-1, lognorm.shape[-1]).float(), context.reshape(-1))
            z = self.vae.reparameterize(mu, logvar) if sample else mu
        return z.float().reshape(*lead, -1)

    def perturbation_embedding(self, batch: Mapping[str, Tensor]) -> Tensor:
        return self.perturb_encoder(batch["pert_nodes"], batch["pert_modality"], batch["pert_mask"], batch.get("pert_dose"))

    # ---- phase 2 ----------------------------------------------------------------------
    def flow_loss(
        self,
        batch: Mapping[str, Tensor],
        *,
        lambda_nspb: float = 0.0,
        nspb_variance_floor: float = 1.0e-3,
    ) -> Dict[str, Tensor]:
        """OT-CFM loss (+ optional noise-scaled pseudobulk alignment) on a `FlowBatchCollator` batch.

        L_CFM = mean_{cells, dims} (v_theta(z_t, t | e_p, c) - (z_1 - z_0))^2, with (z_0, z_1) paired by the
        per-group OT plan, z_t = (1-t) z_0 + t z_1 + sigma_min * eps. Averaged over latent dims (not summed) so
        the loss scale does not depend on ``latent_dim``.

        L_NS-PB: one-step estimate z_hat_1 = z_t + (1-t) v_theta is decoded; per gene the group pseudobulk
        log1p(target_sum * mean_b rho_b) is compared with the observed log1p(target_sum * mean_b x_b / l_b) and
        divided by the moderated variance s_p^2/B + s_c^2/B + tau_0^2 (cell-level log-normalised variances).
        Pseudobulking the *rates* before the log keeps both sides the same estimator (no Jensen gap). Groups
        whose condition was dropped by CFG are excluded.
        """
        ctrl, pert = batch["ctrl_lognorm"], batch["pert_lognorm"]
        context = batch["context"]
        n_groups, b, _ = ctrl.shape
        if context.shape != (n_groups,):
            raise ValueError("batch['context'] must hold exactly one context per group")
        ctx_cells = context.repeat_interleave(b)

        z0 = self.encode_latent(ctrl, context[:, None].expand(n_groups, b))
        z1 = self.encode_latent(pert, context[:, None].expand(n_groups, b))
        partner, ot_info = self.ot_solver.match_groups(z0, z1)
        z1 = torch.gather(z1, 1, partner.unsqueeze(-1).expand_as(z1))

        sigma = self.cfg.ot.sigma_min
        t = torch.rand(n_groups, b, device=z0.device)
        zt = (1.0 - t.unsqueeze(-1)) * z0 + t.unsqueeze(-1) * z1 + sigma * torch.randn_like(z0)
        target = z1 - z0

        e = self.perturbation_embedding(batch)
        if self.training and self.cfg.cfg.p_drop > 0:
            dropped = torch.rand(n_groups, device=e.device) < self.cfg.cfg.p_drop
            e = torch.where(dropped.unsqueeze(-1), torch.zeros_like(e), e)
        else:
            dropped = torch.zeros(n_groups, dtype=torch.bool, device=e.device)

        v = self.vector_field(zt.reshape(n_groups * b, -1), t.reshape(-1), e.repeat_interleave(b, dim=0), ctx_cells).float().reshape_as(z0)
        cfm = (v - target).pow(2).mean()
        out: Dict[str, Tensor] = {
            "cfm": cfm.detach(),
            "dropped_frac": dropped.float().mean(),
            "ot_cost_ratio": torch.tensor(ot_info["ot_cost_ratio"], device=z0.device),
            "velocity_norm": v.detach().pow(2).sum(-1).sqrt().mean(),
            "target_norm": target.pow(2).sum(-1).sqrt().mean(),
        }
        total = cfm
        if lambda_nspb > 0:
            nspb = self._nspb_loss(batch, zt, t, v, ctx_cells, dropped, nspb_variance_floor)
            total = total + lambda_nspb * nspb
            out["nspb"] = nspb.detach()
        out["loss"] = total
        return out

    def _nspb_loss(self, batch: Mapping[str, Tensor], zt: Tensor, t: Tensor, v: Tensor, ctx_cells: Tensor, dropped: Tensor, floor: float) -> Tensor:
        n_groups, b, d = zt.shape
        z_hat = zt + (1.0 - t.unsqueeze(-1)) * v
        rho = self.vae.decode_log_rho(z_hat.reshape(-1, d), ctx_cells).exp().reshape(n_groups, b, -1)
        scale = self.target_sum
        pb_hat = torch.log1p(scale * rho.mean(dim=1))
        pert_rate = batch["pert_counts"] / batch["pert_libsize"].clamp_min(1.0).unsqueeze(-1)
        ctrl_rate = batch["ctrl_counts"] / batch["ctrl_libsize"].clamp_min(1.0).unsqueeze(-1)
        pb_obs = torch.log1p(scale * pert_rate.mean(dim=1))
        pb_ctrl = torch.log1p(scale * ctrl_rate.mean(dim=1))
        delta_hat, delta_obs = pb_hat - pb_ctrl, pb_obs - pb_ctrl
        variance = batch["pert_lognorm"].var(dim=1) / b + batch["ctrl_lognorm"].var(dim=1) / b + floor
        per_group = ((delta_hat - delta_obs).pow(2) / variance).mean(dim=-1)
        keep = (~dropped).float()
        return (per_group * keep).sum() / keep.sum().clamp_min(1.0)

    # ---- classifier-free guidance + ODE sampling ----------------------------------------------
    def velocity(self, z: Tensor, t: Tensor, e: Tensor, context: Tensor, guidance_weight: Optional[float] = None) -> Tensor:
        """v_CFG = v(.|null) + w (v(.|e_p) - v(.|null)), null = zero embedding (plan 2.5). w == 1 is one forward pass."""
        w = self.cfg.cfg.guidance_weight if guidance_weight is None else guidance_weight
        if w == 1.0:
            return self.vector_field(z, t, e, context)
        n = z.shape[0]
        t2 = t if t.ndim == 0 else torch.cat([t, t])
        both = self.vector_field(torch.cat([z, z]), t2, torch.cat([e, torch.zeros_like(e)]), torch.cat([context, context]))
        v_cond, v_null = both[:n], both[n:]
        return v_null + w * (v_cond - v_null)

    def integrate(self, z0: Tensor, e: Tensor, context: Tensor, guidance_weight: Optional[float] = None) -> Tuple[Tensor, int]:
        """Integrate the guided field from t = 0 to 1. Returns (z_1, number of function evaluations)."""
        ode: ODEConfig = self.cfg.ode
        w = self.cfg.cfg.guidance_weight if guidance_weight is None else guidance_weight
        field = _GuidedField(self, e, context, w)
        grid = torch.tensor([0.0, 1.0], dtype=z0.dtype, device=z0.device)
        options = {"step_size": 1.0 / ode.n_steps} if ode.solver in ("euler", "midpoint", "rk4") else None
        traj = odeint(field, z0, grid, rtol=ode.rtol, atol=ode.atol, method=ode.solver, options=options)
        return traj[-1], field.nfe

    @contextmanager
    def _eval_mode(self) -> Iterator[None]:
        was_training = self.training
        self.eval()
        try:
            yield
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate(
        self,
        ctrl_lognorm: Tensor,
        ctrl_libsize: Tensor,
        context: Tensor,
        pert_nodes: Tensor,
        pert_modality: Tensor,
        pert_mask: Tensor,
        pert_dose: Optional[Tensor] = None,
        *,
        guidance_weight: Optional[float] = None,
        sample_counts: bool = False,
    ) -> Dict[str, Tensor]:
        """Push control cells through the learned flow of each perturbation.

        Shapes follow the collator: ``ctrl_lognorm`` (P, B, G), ``ctrl_libsize`` (P, B), ``context`` (P,),
        ``pert_*`` (P, K). Returns tensors shaped (P, B, .): ``z0``, ``z1``, ``rho``, ``mean_counts``
        (= l_0 * rho), ``lognorm`` (expected log-normalised expression) and, if asked, ``counts`` (NB samples).
        A group with no valid target gets e = 0, i.e. the null condition.
        """
        n_groups, b, _ = ctrl_lognorm.shape
        with self._eval_mode():
            ctx_cells = context.repeat_interleave(b)
            z0 = self.encode_latent(ctrl_lognorm, context[:, None].expand(n_groups, b)).reshape(n_groups * b, -1)
            e = self.perturb_encoder(pert_nodes, pert_modality, pert_mask, pert_dose).repeat_interleave(b, dim=0)
            z1, nfe = self.integrate(z0, e, ctx_cells, guidance_weight)
            log_rho = self.vae.decode_log_rho(z1, ctx_cells)
            mean_counts = ctrl_libsize.reshape(-1, 1).clamp_min(1.0) * log_rho.exp()
            out = {
                "z0": z0.reshape(n_groups, b, -1),
                "z1": z1.reshape(n_groups, b, -1),
                "rho": log_rho.exp().reshape(n_groups, b, -1),
                "mean_counts": mean_counts.reshape(n_groups, b, -1),
                "lognorm": self.vae.expected_lognorm(log_rho).reshape(n_groups, b, -1),
                "nfe": torch.tensor(float(nfe)),
            }
            if sample_counts:
                theta = self.vae.log_inverse_dispersion(ctx_cells).exp()
                out["counts"] = self.vae.sample_counts(mean_counts, theta).reshape(n_groups, b, -1)
        return out
