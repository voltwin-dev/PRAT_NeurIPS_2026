"""
FAGCN (Frequency Adaptive Graph Convolution Network) Implementation

Reference: "Beyond Low-frequency Information in Graph Convolutional Networks" (AAAI 2021)
Paper: https://arxiv.org/abs/2101.00797
Official code: https://github.com/bdy9527/FAGCN

This implementation adapts FAGCN from DGL to PyTorch Geometric format for
compatibility with the PlainGNN framework. The official code is released under
the Apache License 2.0, a copy of which is in models/FAGCN_LICENSE.

Key Features:
    - Edge-level adaptive frequency filtering via learned gates
    - Low-pass and high-pass information aggregation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_remaining_self_loops, degree


class FAGCNConv(nn.Module):
    """
    FAGCN Convolution Layer for use within PlainGNN framework.

    Implements frequency-adaptive graph convolution where each edge learns
    to adaptively combine low-frequency (smoothing) and high-frequency
    (sharpening) signals through a gating mechanism.

    The gate function g(i,j) = tanh(a^T [h_i || h_j]) determines the mixing:
    - g > 0: low-pass filtering (neighbor aggregation)
    - g < 0: high-pass filtering (feature differentiation)

    Args:
        in_features: Input feature dimension
        out_features: Output feature dimension
        dropout: Dropout rate for edge attention (default: 0.0)
        cached: If True, cache degree normalization (default: True)
    """
    def __init__(self, in_features, out_features, dropout=0.0, cached=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.cached = cached

        # Linear transformation (if dimensions differ)
        if in_features != out_features:
            self.lin = nn.Linear(in_features, out_features, bias=False)
        else:
            self.lin = None

        # Gate for edge-level frequency adaptation
        # Takes concatenated source and destination features
        self.gate = nn.Linear(2 * out_features, 1, bias=False)

        # Cache for degree normalization
        self._cached_d = None
        self._cached_num_nodes = None

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize parameters with Xavier initialization."""
        if self.lin is not None:
            nn.init.xavier_normal_(self.lin.weight, gain=1.414)
        nn.init.xavier_normal_(self.gate.weight, gain=1.414)

        # Clear cache
        self._cached_d = None
        self._cached_num_nodes = None

    def _compute_degree_norm(self, edge_index, num_nodes, dtype, device):
        """
        Compute degree normalization D^{-1/2} for each node.

        Args:
            edge_index: Edge indices with self-loops (2, E)
            num_nodes: Number of nodes
            dtype: Data type
            device: Device

        Returns:
            d: Degree normalization vector (N,)
        """
        row = edge_index[0]
        deg = degree(row, num_nodes, dtype=dtype)
        d = deg.pow(-0.5)
        d[d == float('inf')] = 0
        return d

    def forward(self, x, edge_index):
        """
        Forward pass with frequency-adaptive aggregation.

        Args:
            x: Node features (N, in_features)
            edge_index: Edge indices (2, E)

        Returns:
            out: Updated node features (N, out_features)
        """
        num_nodes = x.size(0)

        # Add self-loops if not present
        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
        row, col = edge_index

        # Linear transformation if needed
        if self.lin is not None:
            h = self.lin(x)
        else:
            h = x

        # Compute or retrieve cached degree normalization
        if self.cached and self._cached_d is not None and self._cached_num_nodes == num_nodes:
            d = self._cached_d
        else:
            d = self._compute_degree_norm(edge_index, num_nodes, h.dtype, h.device)
            if self.cached:
                self._cached_d = d
                self._cached_num_nodes = num_nodes

        # Compute edge-level gates
        # Concatenate destination and source features for each edge
        h_cat = torch.cat([h[row], h[col]], dim=1)  # (E, 2 * out_features)
        g = torch.tanh(self.gate(h_cat)).squeeze(-1)  # (E,)

        # Apply degree normalization: e_ij = g_ij * d_i * d_j
        e = g * d[row] * d[col]

        # Apply dropout to edge weights
        if self.training:
            e = F.dropout(e, p=self.dropout, training=True)

        # Message passing: aggregate neighbor features weighted by edge values
        # out_i = sum_j e_ij * h_j
        out = torch.zeros_like(h)
        msg = e.unsqueeze(1) * h[col]  # (E, out_features)
        out.scatter_add_(0, row.unsqueeze(1).expand_as(msg), msg)

        return out

    def __repr__(self):
        return (f"{self.__class__.__name__}({self.in_features} -> {self.out_features}, "
                f"dropout={self.dropout})")
