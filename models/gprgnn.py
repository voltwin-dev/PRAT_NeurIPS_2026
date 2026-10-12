"""
GPR-GNN: Generalized PageRank Graph Neural Network

GPR-GNN learns adaptive propagation weights using Generalized PageRank,
allowing it to handle both homophilic and heterophilic graphs.

Reference:
    Chien, E., Peng, J., Li, P., & Milenkovic, O. (2021).
    "Adaptive Universal Generalized PageRank Graph Neural Network."
    In International Conference on Learning Representations (ICLR).

Adapted from the official implementation: https://github.com/jianhao2016/GPRGNN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm
import numpy as np


class GPRProp(MessagePassing):
    """
    Generalized PageRank Propagation Layer.

    Learns adaptive weights for each propagation step, allowing the model
    to capture different frequency components of the graph signal.

    Args:
        K: Number of propagation steps
        alpha: Teleport probability (default: 0.1)
        Init: Initialization method ('SGC', 'PPR', 'NPPR', 'Random', 'WS')
        Gamma: Custom weights for 'WS' initialization
    """
    def __init__(self, K, alpha=0.1, Init='PPR', Gamma=None, **kwargs):
        super(GPRProp, self).__init__(aggr='add', **kwargs)
        self.K = K
        self.Init = Init
        self.alpha = alpha

        assert Init in ['SGC', 'PPR', 'NPPR', 'Random', 'WS']

        if Init == 'SGC':
            # SGC-like: only use K-th power
            TEMP = 0.0 * np.ones(K + 1)
            TEMP[-1] = 1.0
        elif Init == 'PPR':
            # PPR-like: exponentially decaying weights
            TEMP = alpha * (1 - alpha) ** np.arange(K + 1)
            TEMP[-1] = (1 - alpha) ** K
        elif Init == 'NPPR':
            # Negative PPR: increasing weights
            TEMP = (alpha) ** np.arange(K + 1)
            TEMP = TEMP / np.sum(np.abs(TEMP))
        elif Init == 'Random':
            # Random initialization
            bound = np.sqrt(3 / (K + 1))
            TEMP = np.random.uniform(-bound, bound, K + 1)
            TEMP = TEMP / np.sum(np.abs(TEMP))
        elif Init == 'WS':
            # Warm start with specified Gamma
            TEMP = Gamma

        self.temp = Parameter(torch.tensor(TEMP, dtype=torch.float32))

    def reset_parameters(self):
        torch.nn.init.zeros_(self.temp)
        for k in range(self.K + 1):
            self.temp.data[k] = self.alpha * (1 - self.alpha) ** k
        self.temp.data[-1] = (1 - self.alpha) ** self.K

    def forward(self, x, edge_index, edge_weight=None):
        edge_index, norm = gcn_norm(
            edge_index, edge_weight, num_nodes=x.size(0), dtype=x.dtype
        )

        hidden = x * self.temp[0]
        for k in range(self.K):
            x = self.propagate(edge_index, x=x, norm=norm)
            gamma = self.temp[k + 1]
            hidden = hidden + gamma * x

        return hidden

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j

    def __repr__(self):
        return '{}(K={}, alpha={})'.format(
            self.__class__.__name__, self.K, self.alpha
        )


class GPRGNN(nn.Module):
    """
    GPR-GNN: Generalized PageRank Graph Neural Network.

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        K: Number of propagation steps (default: 10)
        alpha: Teleport probability (default: 0.1)
        Init: Initialization method (default: 'PPR')
        dropout: Dropout rate for MLP layers (default: 0.5)
        dprate: Dropout rate for propagation layer (default: 0.5)
    """
    def __init__(self, nfeat, nhid, nclass, K=10, alpha=0.1, Init='PPR',
                 dropout=0.5, dprate=0.5):
        super(GPRGNN, self).__init__()
        self.lin1 = nn.Linear(nfeat, nhid)
        self.lin2 = nn.Linear(nhid, nclass)
        self.prop1 = GPRProp(K, alpha, Init)

        self.Init = Init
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
