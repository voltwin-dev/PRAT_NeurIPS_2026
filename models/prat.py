"""
PRAT (Pseudo-Riemannian Attention Network) Layer

A graph attention mechanism using diagonal D matrix initialized from
graph signature eigenvalues for handling heterophilic graphs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.utils import softmax, to_undirected, coalesce, remove_self_loops
from torch_geometric.data import Data


def compute_graph_signature_eigenvalues(data: Data, use_train: bool = True) -> tuple:
    """Compute eigenvalues of the graph signature matrix.

    Args:
        data: PyG Data object with edge_index, y, train_mask, val_mask
        use_train: if True use the train split, else the whole graph

    Returns:
        eigenvalues: (num_classes,) sorted in descending order
        eigenvectors: (num_classes, num_classes)
        signature_matrix: (num_classes, num_classes) signature matrix
    """
    # Prepare base data
    y = data.y.cpu().numpy() if isinstance(data.y, torch.Tensor) else data.y
    edge_index = data.edge_index.clone()
    num_nodes = data.num_nodes

    # Convert to undirected and coalesce
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index = coalesce(edge_index, num_nodes=num_nodes)
    edge_source = edge_index[0].cpu().numpy()
    edge_target = edge_index[1].cpu().numpy()

    # Choose the node mask
    if use_train and hasattr(data, 'train_mask'):
        train_mask = data.train_mask.cpu().numpy() if isinstance(data.train_mask, torch.Tensor) else data.train_mask
        node_mask = train_mask

        # Fall back to all nodes if the mask is empty
        if not node_mask.any():
            node_mask = np.ones(num_nodes, dtype=bool)
    else:
        node_mask = np.ones(num_nodes, dtype=bool)

    # Index set of masked nodes
    masked_node_indices = set(np.where(node_mask)[0])

    # Labels of masked nodes
    masked_y = y[node_mask]
    labels = np.unique(y)
    num_classes = len(labels)

    # Map labels to contiguous indices (0, 1, 2, ...)
    label_to_idx = {label: idx for idx, label in enumerate(labels)}

    # Node counts (contiguous indices)
    node_counts = np.array([np.sum(masked_y == label) for label in labels])

    # Count edges whose endpoints are both masked nodes
    edge_counts = np.zeros((num_classes, num_classes))

    for i in range(len(edge_source)):
        src, tgt = edge_source[i], edge_target[i]

        # Only when both endpoints are masked
        if src in masked_node_indices and tgt in masked_node_indices:
            src_label = y[src]
            tgt_label = y[tgt]

            # Convert to contiguous indices
            src_idx = label_to_idx[src_label]
            tgt_idx = label_to_idx[tgt_label]

            edge_counts[src_idx, tgt_idx] += 1

    # Compute the signature matrix
    signature_matrix = np.zeros((num_classes, num_classes))
    for i in range(num_classes):
        for j in range(num_classes):
            if node_counts[i] > 0 and node_counts[j] > 0:
                signature_matrix[i, j] = edge_counts[i, j] / (node_counts[i] * node_counts[j])

    # Symmetrize
    signature_matrix = 0.5 * (signature_matrix + signature_matrix.T)

    # Eigenvalue decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(signature_matrix)

    # Sort by descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    return eigenvalues, eigenvectors, signature_matrix


class PRAT(nn.Module):
    """
    PRAT (Pseudo-Riemannian Attention Network) Layer

    A graph attention mechanism that uses a diagonal matrix D initialized
    from graph signature eigenvalues to capture class relationships.
    The attention scores are computed using a Pseudo-Riemannian metric.
    """
    def __init__(self, in_features, out_features, num_classes, heads=1, dropout=0.0, bias=True,
                 data=None, init_type='signature', init_scale=1.0, freeze_lambda=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_classes = num_classes
        self.d_k = num_classes
        self.out_features_total = out_features * heads
        self.heads = heads
        self.dropout = nn.Dropout(dropout)
        self.scale = 1 / np.sqrt(self.d_k)
        self.init_type = init_type
        self.init_scale = init_scale

        # Q projection: (in_features) -> (heads * num_classes)
        self.W_q = nn.Linear(in_features, heads * num_classes, bias=False)

        self.beta = nn.Parameter(torch.full((1, heads), np.sqrt(2.0)))

        # V projection: (in_features) -> (heads * out_features)
        self.W_v = nn.Linear(in_features, self.out_features_total, bias=bias)

        # D: diagonal (eigenvalues)
        self.D = nn.Parameter(torch.zeros(heads, num_classes))

        # Store the signature information
        self.signature_eigenvalues = None
        self.signature_matrix = None

        self.reset_parameters(data)

        # PRAT_fixed ablation: D (the paper's Lambda) stays at its initialization while W_q, W_v and
        # beta train, so the induced metric still adapts through the projection.
        if freeze_lambda:
            self.D.requires_grad_(False)

    def reset_parameters(self, data=None):
        for layer in [self.W_q, self.W_v]:
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

        with torch.no_grad():

            if self.init_type == 'signature' and data is not None:
                eigenvalues, eigenvectors, sig_mat = compute_graph_signature_eigenvalues(data)

                if np.std(eigenvalues) == 0:
                    normalized_lambda = eigenvalues
                else:
                    normalized_lambda = eigenvalues / np.std(eigenvalues)

                for h in range(self.heads):
                    self.D.data[h].copy_(torch.from_numpy(normalized_lambda / np.sqrt(self.d_k)).float())

            elif self.init_type == 'index':
                eigenvalues, eigenvectors, sig_mat = compute_graph_signature_eigenvalues(data)

                # Use sign of eigenvalues instead of their values
                sign = np.sign(eigenvalues)

                if np.std(sign) == 0:
                    normalized_sign = sign
                else:
                    normalized_sign = sign / np.std(sign)

                for h in range(self.heads):
                    self.D.data[h].copy_(torch.from_numpy(normalized_sign / np.sqrt(self.d_k)).float())

            elif self.init_type == 'ones':
                init_val = np.log(np.exp(1.0 / np.sqrt(self.d_k)) - 1.0)
                self.D.data.fill_(init_val)

    def forward(self, x, edge_index, return_attention=False, return_raw_scores=False):
        num_nodes = x.size(0)

        # Q projection: (N, heads, num_classes)
        Q = self.W_q(x).view(num_nodes, self.heads, self.d_k)

        # V projection: (N, heads, out_features)
        V = self.W_v(x).view(num_nodes, self.heads, self.out_features)

        if self.init_type == 'ones':
            D = F.softplus(self.D)
        else:
            D = self.D

        row, col = edge_index
        self_mask = (row == col)
        edge_mask = ~self_mask

        scores = torch.zeros(edge_index.size(1), self.heads, device=x.device)

        if edge_mask.any():
            Q_i = Q[col[edge_mask]]
            Q_j = Q[row[edge_mask]]
            diff = Q_i - Q_j
            scores[edge_mask] = torch.sum(D * diff * diff, dim=-1)

        if self_mask.any():
            Q_self = Q[col[self_mask]]
            beta_squared = self.beta.pow(2)
            scores[self_mask] = torch.sum(D * Q_self * Q_self, dim=-1) * beta_squared

        alpha = softmax(scores, col, num_nodes=num_nodes)
        alpha_out = self.dropout(alpha)

        out = torch.zeros_like(V)
        out.index_add_(0, col, alpha_out.unsqueeze(-1) * V[row])

        if return_attention:
            if return_raw_scores:
                return out.view(num_nodes, self.out_features_total), alpha, scores, edge_index
            return out.view(num_nodes, self.out_features_total), alpha, edge_index
        return out.view(num_nodes, self.out_features_total)
