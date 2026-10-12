"""
H2GCN: Heterophily-aware Graph Convolutional Network

H2GCN uses separate aggregation from 1-hop and 2-hop neighborhoods
to better handle heterophilic graphs.

Reference:
    Zhu, J., Yan, Y., Zhao, L., Heimann, M., Akoglu, L., & Koutra, D. (2020).
    "Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs."
    In Advances in Neural Information Processing Systems (NeurIPS).

Official code (TensorFlow): https://github.com/GemsLab/H2GCN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import degree


class H2GCN(nn.Module):
    """
    H2GCN: Heterophily-aware Graph Convolutional Network.

    Uses separate aggregation from different neighborhood hops:
    - A1: 1-hop neighbors (excluding self)
    - A2: 2-hop neighbors (excluding 1-hop and self)

    The final representation concatenates embeddings from all hops.

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        k: Number of propagation rounds (default: 2)
        dropout: Dropout rate (default: 0.5)
        use_relu: Whether to use ReLU activation (default: True)
    """

    def __init__(self, nfeat, nhid, nclass, k=2, dropout=0.5, use_relu=True):
        super(H2GCN, self).__init__()
        self.k = k
        self.dropout = dropout
        self.use_relu = use_relu
        self.act = F.relu if use_relu else lambda x: x

        # Embedding layer
        self.w_embed = nn.Parameter(
            torch.zeros(size=(nfeat, nhid)),
            requires_grad=True
        )

        # Classification layer
        # Output dimension: (2^(k+1) - 1) * nhid because we concatenate all rounds
        # Round 0: nhid
        # Round 1: 2 * nhid (from A1 and A2)
        # Round 2: 2 * nhid (from A1 and A2)
        # Total for k=2: nhid + 2*nhid + 2*nhid = 5*nhid (but this is geometric: 2^(k+1)-1)
        total_dim = (2 ** (k + 1) - 1) * nhid
        self.w_classify = nn.Parameter(
            torch.zeros(size=(total_dim, nclass)),
            requires_grad=True
        )

        # Cached adjacency matrices
        self._cached_a1 = None
        self._cached_a2 = None
        self._initialized = False

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.w_embed)
        nn.init.xavier_uniform_(self.w_classify)

    def _adj_norm(self, adj):
        """Symmetric normalization of adjacency matrix."""
        n = adj.size(0)
        device = adj.device

        # Compute degree
        d = torch.sparse.sum(adj, dim=1).to_dense()
        d_inv_sqrt = d.pow(-0.5)
        d_inv_sqrt[d_inv_sqrt == float('inf')] = 0
        d_inv_sqrt[torch.isnan(d_inv_sqrt)] = 0

        # Create diagonal matrix
        indices = torch.stack([torch.arange(n, device=device), torch.arange(n, device=device)])
        d_mat = torch.sparse_coo_tensor(indices, d_inv_sqrt, (n, n))

        # D^(-1/2) * A * D^(-1/2)
        adj_norm = torch.sparse.mm(d_mat, torch.sparse.mm(adj.to_dense(), d_mat.to_dense()))

        return adj_norm.to_sparse()

    def _indicator(self, sp_tensor):
        """Convert sparse tensor values to binary indicators."""
        csp = sp_tensor.coalesce()
        values = torch.where(csp.values() > 0,
                           torch.ones_like(csp.values()),
                           torch.zeros_like(csp.values()))
        return torch.sparse_coo_tensor(
            indices=csp.indices(),
            values=values,
            size=csp.size()
        )

    def _prepare_prop(self, edge_index, num_nodes, device):
        """Prepare A1 and A2 adjacency matrices."""
        self._initialized = True

        # Create identity matrix
        eye_indices = torch.stack([torch.arange(num_nodes, device=device),
                                   torch.arange(num_nodes, device=device)])
        sp_eye = torch.sparse_coo_tensor(
            indices=eye_indices,
            values=torch.ones(num_nodes, device=device),
            size=(num_nodes, num_nodes)
        )

        # edge_index already has self-loops
        adj_values = torch.ones(edge_index.size(1), device=device)
        adj = torch.sparse_coo_tensor(
            edge_index, adj_values, size=(num_nodes, num_nodes)
        ).coalesce()

        # A1 = indicator(A - I): 1-hop neighbors excluding self
        adj_minus_eye = adj.to_dense() - sp_eye.to_dense()
        a1_indices = (adj_minus_eye > 0).nonzero(as_tuple=False).t()
        if a1_indices.size(1) > 0:
            a1 = torch.sparse_coo_tensor(
                a1_indices,
                torch.ones(a1_indices.size(1), device=device),
                size=(num_nodes, num_nodes)
            )
        else:
            a1 = torch.sparse_coo_tensor(
                torch.zeros(2, 0, dtype=torch.long, device=device),
                torch.zeros(0, device=device),
                size=(num_nodes, num_nodes)
            )

        # A2 = indicator(A^2 - A - I): 2-hop neighbors excluding 1-hop and self
        adj_dense = adj.to_dense()
        adj_sq = torch.mm(adj_dense, adj_dense)
        a2_dense = adj_sq - adj_dense - sp_eye.to_dense()
        a2_indices = (a2_dense > 0).nonzero(as_tuple=False).t()
        if a2_indices.size(1) > 0:
            a2 = torch.sparse_coo_tensor(
                a2_indices,
                torch.ones(a2_indices.size(1), device=device),
                size=(num_nodes, num_nodes)
            )
        else:
            a2 = torch.sparse_coo_tensor(
                torch.zeros(2, 0, dtype=torch.long, device=device),
                torch.zeros(0, device=device),
                size=(num_nodes, num_nodes)
            )

        # Normalize A1 and A2
        self._cached_a1 = self._adj_norm(a1)
        self._cached_a2 = self._adj_norm(a2)

    def forward(self, data, return_attention=False, return_raw_scores=False):
        """
        Forward pass.

        Args:
            data: PyG Data object
            return_attention: Ignored (for API compatibility)
            return_raw_scores: Ignored (for API compatibility)

        Returns:
            out: Class probabilities (N, nclass)
        """
        x = data.x
        edge_index = data.edge_index
        device = x.device
        num_nodes = x.size(0)

        # Prepare adjacency matrices if needed
        if not self._initialized or self._cached_a1 is None:
            self._prepare_prop(edge_index, num_nodes, device)

        a1 = self._cached_a1
        a2 = self._cached_a2

        # H2GCN propagation
        # Round 0: embedding
        rs = [self.act(torch.mm(x, self.w_embed))]

        # Subsequent rounds: propagate through A1 and A2
        for i in range(self.k):
            r_last = rs[-1]
            r1 = torch.sparse.mm(a1, r_last)
            r2 = torch.sparse.mm(a2, r_last)
            rs.append(self.act(torch.cat([r1, r2], dim=1)))

        # Concatenate all representations
        r_final = torch.cat(rs, dim=1)
        r_final = F.dropout(r_final, self.dropout, training=self.training)

        # Classification
        out = torch.softmax(torch.mm(r_final, self.w_classify), dim=1)

        if return_attention:
            return out, []
        return out

    def get_regularization_loss(self):
        """Return regularization loss (none for H2GCN)."""
        return 0.0
