"""STEP 3 - ChurnGuard-Net: a multi-task FT-Transformer for tabular churn data.

  customer row --> Feature Tokenizer (every column becomes a 64-d token)
               --> [CLS] + tokens --> 3 Transformer encoder layers (self-attention)
               --> CLS vector --> Head 1: churn probability   (will they leave?)
                              --> Head 2: survival time bins  (WHEN will they leave?)
Reference: Gorishniy et al., "Revisiting Deep Learning Models for Tabular Data", NeurIPS 2021.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureTokenizer(nn.Module):
    """Numeric value x  -> x * w + b  (one learned vector per column).
    Category id      -> learned embedding.  Plus a learnable [CLS] token."""

    def __init__(self, n_num, cards, d):
        super().__init__()
        self.num_w = nn.Parameter(torch.randn(n_num, d) * 0.1)
        self.num_b = nn.Parameter(torch.zeros(n_num, d))
        self.cat_emb = nn.Embedding(sum(cards), d)
        offsets = torch.tensor([0] + cards[:-1]).cumsum(0)  # each column gets its own id range
        self.register_buffer("offsets", offsets)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.1)

    def forward(self, x_num, x_cat):
        num_tok = x_num.unsqueeze(-1) * self.num_w + self.num_b       # (B, n_num, d)
        cat_tok = self.cat_emb(x_cat + self.offsets)                    # (B, n_cat, d)
        cls = self.cls.expand(x_num.shape[0], -1, -1)                   # (B, 1, d)
        return torch.cat([cls, num_tok, cat_tok], dim=1)


class ChurnGuardNet(nn.Module):
    def __init__(self, n_num, cards, n_bins=12, d=64, n_layers=3, n_heads=4, dropout=0.15):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_num, cards, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.churn_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.time_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, n_bins))

    def forward(self, x_num, x_cat):
        h = self.encoder(self.tokenizer(x_num, x_cat))
        z = self.norm(h[:, 0])                     # the [CLS] token summarises the customer
        return self.churn_head(z).squeeze(-1), self.time_head(z)


def focal_loss(logits, y, alpha=0.7, gamma=2.0):
    """Focal loss (Lin et al. 2017): down-weights easy examples so the model
    focuses on the hard, minority churners. Handles class imbalance."""
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * y + (1 - p) * (1 - y)
    a_t = alpha * y + (1 - alpha) * (1 - y)
    return (a_t * (1 - p_t) ** gamma * ce).mean()


def survival_loss(time_logits, tbin, event):
    """DeepHit-style discrete-time likelihood with censoring.
    Churned customer in bin k  -> maximise P(T = k).
    Still-active customer at k -> we only know T >= k, maximise P(T >= k)."""
    log_p = F.log_softmax(time_logits, dim=-1)
    ll_event = log_p.gather(1, tbin[:, None]).squeeze(1)
    log_surv = torch.logcumsumexp(log_p.flip(-1), dim=-1).flip(-1)    # log P(T >= k)
    ll_cens = log_surv.gather(1, tbin[:, None]).squeeze(1)
    return -(event * ll_event + (1 - event) * ll_cens).mean()
