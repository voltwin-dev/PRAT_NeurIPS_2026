"""
Scaled Dot-Product Attention for Graph Neural Networks

Standard transformer-style attention mechanism adapted for graph structures.
"""

import torch
import torch.nn as nn
import numpy as np
from torch_geometric.utils import softmax


class ScaledDotProductGAT(nn.Module):
    """
    Scaled Dot-Product Attention for graphs.

    Implements standard transformer-style Q-K-V attention over graph edges,
    used as a baseline comparison for other attention mechanisms.
    """
    def __init__(self, in_features, out_features, heads=1, dropout=0.0, bias=True):
        super().__init__()
        self.heads = heads
        self.d_k = out_features
        self.out_features_total = out_features * heads
        self.scale = 1 / np.sqrt(self.d_k)
        self.W_q = nn.Linear(in_features, self.out_features_total, bias=bias)
        self.W_k = nn.Linear(in_features, self.out_features_total, bias=bias)
        self.W_v = nn.Linear(in_features, self.out_features_total, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.xavier_uniform_(self.W_v.weight)
        if self.W_q.bias is not None:
            nn.init.zeros_(self.W_q.bias)
        if self.W_k.bias is not None:
            nn.init.zeros_(self.W_k.bias)
        if self.W_v.bias is not None:
            nn.init.zeros_(self.W_v.bias)

    def forward(self, x, edge_index, return_attention=False):
        num_nodes = x.size(0)

        Q = self.W_q(x).view(num_nodes, self.heads, self.d_k)
        K = self.W_k(x).view(num_nodes, self.heads, self.d_k)
        V = self.W_v(x).view(num_nodes, self.heads, self.d_k)

        row, col = edge_index
        scores = (Q[col] * K[row]).sum(dim=-1) * self.scale
        alpha = softmax(scores, col, num_nodes=num_nodes)
        alpha = self.dropout(alpha)

        out = torch.zeros_like(V)
        out.index_add_(0, col, alpha.unsqueeze(-1) * V[row])

        if return_attention:
            return out.view(num_nodes, self.out_features_total), (alpha, edge_index)
        return out.view(num_nodes, self.out_features_total)
