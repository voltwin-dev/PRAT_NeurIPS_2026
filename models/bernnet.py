"""
BernNet: Learning Arbitrary Graph Spectral Filters via Bernstein Approximation

BernNet uses Bernstein polynomial basis to approximate arbitrary spectral filters,
enabling the learning of both low-pass and high-pass filters for heterophilic graphs.

Reference:
    He, M., Wei, Z., Huang, Z., & Xu, H. (2021).
    "BernNet: Learning Arbitrary Graph Spectral Filters via Bernstein Approximation."
    In Advances in Neural Information Processing Systems (NeurIPS).

Adapted from the official implementation: https://github.com/ivam-he/BernNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import get_laplacian, add_self_loops
from scipy.special import comb


class BernProp(MessagePassing):
    """
    Bernstein Polynomial Propagation Layer.

    Approximates spectral filters using Bernstein polynomial basis, which
    provides a flexible way to learn both low-pass and high-pass filters.

    Args:
        K: Order of the Bernstein polynomial (number of propagation steps)
    """
    def __init__(self, K, **kwargs):
        super(BernProp, self).__init__(aggr='add', **kwargs)

        self.K = K
        self.temp = Parameter(torch.Tensor(self.K + 1))
        self.reset_parameters()

    def reset_parameters(self):
        self.temp.data.fill_(1.0)

    def forward(self, x, edge_index, edge_weight=None):
        # Apply ReLU to ensure non-negative coefficients
        TEMP = F.relu(self.temp)

        # L = I - D^(-0.5) A D^(-0.5)
        edge_index1, norm1 = get_laplacian(
            edge_index, edge_weight, normalization='sym',
            dtype=x.dtype, num_nodes=x.size(self.node_dim)
        )

        # 2I - L (for computing (2I-L)^k)
        edge_index2, norm2 = add_self_loops(
            edge_index1, -norm1, fill_value=2., num_nodes=x.size(self.node_dim)
        )

        # Compute powers of (2I-L)
        tmp = []
        tmp.append(x)
        for i in range(self.K):
            x = self.propagate(edge_index2, x=x, norm=norm2, size=None)
            tmp.append(x)

        # Bernstein polynomial approximation
        out = (comb(self.K, 0) / (2 ** self.K)) * TEMP[0] * tmp[self.K]

        for i in range(self.K):
            x = tmp[self.K - i - 1]
            # Apply L^(i+1)
            x = self.propagate(edge_index1, x=x, norm=norm1, size=None)
            for j in range(i):
                x = self.propagate(edge_index1, x=x, norm=norm1, size=None)

            out = out + (comb(self.K, i + 1) / (2 ** self.K)) * TEMP[i + 1] * x

        return out

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j

    def __repr__(self):
        return '{}(K={})'.format(self.__class__.__name__, self.K)


class BernNet(nn.Module):
    """
    BernNet: Graph Neural Network with Bernstein Polynomial Spectral Filters.

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        K: Order of Bernstein polynomial (default: 10)
        dropout: Dropout rate for MLP layers (default: 0.5)
        dprate: Dropout rate for propagation layer (default: 0.5)
    """
    def __init__(self, nfeat, nhid, nclass, K=10, dropout=0.5, dprate=0.5):
        super(BernNet, self).__init__()
        self.lin1 = nn.Linear(nfeat, nhid)
        self.lin2 = nn.Linear(nhid, nclass)
        self.prop1 = BernProp(K)

        self.dprate = dprate
        self.dropout = dropout

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()
        self.prop1.reset_parameters()

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)

        if self.dprate > 0:
            x = F.dropout(x, p=self.dprate, training=self.training)

        x = self.prop1(x, edge_index)
        return x
