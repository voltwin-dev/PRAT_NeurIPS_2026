"""
CPGNN (Compatibility-based Graph Neural Network) PyTorch Implementation

Reference: "Graph Neural Networks with Heterophily" (AAAI 2021)
Original code: https://github.com/GemsLab/CPGNN (TensorFlow)
This is a PyTorch reimplementation for fair comparison with other models.

Key features:
- Learnable compatibility matrix H (num_classes × num_classes)
- Handles both homophilic and heterophilic graphs
- Linear belief propagation for label smoothing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.utils import add_remaining_self_loops, degree, softmax, remove_self_loops
from torch_geometric.data import Data


import torch
import numpy as np
from torch_geometric.utils import to_scipy_sparse_matrix
import scipy.sparse as sp

def compute_compatibility_matrix(data, use_train: bool = True):
    """
    Vectorized implementation of H_init computation.
    """
    # 1. Prepare Labels and Mask
    y = data.y
    if isinstance(y, np.ndarray):
        y = torch.from_numpy(y)
    
    num_nodes = data.num_nodes
    num_classes = int(y.max()) + 1
    
    # Handle the train mask
    if use_train and hasattr(data, 'train_mask'):
        mask = data.train_mask
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask)
    else:
        mask = torch.ones(num_nodes, dtype=torch.bool)
        
    # Unify devices (needed on GPU)
    device = data.edge_index.device
    y = y.to(device)
    mask = mask.to(device)

    # 2. One-Hot Encoding (Masked)
    # Zero out labels of non-training nodes
    # shape: [num_nodes, num_classes]
    y_onehot = torch.zeros(num_nodes, num_classes, device=device)
    y_onehot[mask] = torch.nn.functional.one_hot(y[mask], num_classes).float()

    # 3. Compute the random-walk normalized adjacency
    # Build (D^-1 A) as a sparse matrix
    edge_index = data.edge_index
    deg = torch.bincount(edge_index[0], minlength=num_nodes).float()
    deg_inv = 1.0 / deg
    deg_inv[deg_inv == float('inf')] = 0
    
    # Row normalization values
    norm = deg_inv[edge_index[0]]
    
    # Create the PyTorch sparse matrix
    adj_sparse = torch.sparse_coo_tensor(
        edge_index, norm, (num_nodes, num_nodes)
    )

    # 4. Compute H via Matrix Multiplication (Vectorized!)
    # Logic: (Class x Node) @ (Node x Node) @ (Node x Class)
    # Formula: H_raw = Y_masked.T @ (D^-1 A) @ Y_masked
    
    # First propagate through the adjacency to get neighbor distributions (as in the node-H computation)
    # neighbor_dist: [num_nodes, num_classes]
    neighbor_dist = torch.sparse.mm(adj_sparse, y_onehot)
    
    # Aggregate per class (grouped by source-node class)
    # H_raw: [num_classes, num_classes]
    H = torch.mm(y_onehot.t(), neighbor_dist)

    # Convert H to numpy (Sinkhorn is simpler in numpy; torch would work too)
    H = H.cpu().numpy()

    # 5. Normalize by class counts (Source class count)
    # Weights are already summed by the matrix product above, so divide by the source-class counts
    class_counts = y_onehot.sum(dim=0).cpu().numpy() # [num_classes]
    
    # Divide rows by class counts (avoid division by zero)
    H = H / (class_counts[:, None] + 1e-10)

    # 6. Make Doubly Stochastic (Sinkhorn-Knopp)
    # Iterate identically to the original TensorFlow code
    for _ in range(100):
        # Row normalization
        row_sum = H.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1 # Prevent NaN
        H /= row_sum
        
        # Column normalization
        col_sum = H.sum(axis=0, keepdims=True)
        col_sum[col_sum == 0] = 1
        H /= col_sum

    # 7. Symmetrize (Docstring Step 3)
    H = 0.5 * (H + H.T)

    # 8. Center (Docstring Step 4)
    # Important for CPGNN's belief propagation
    H = H - (1.0 / num_classes)

    return H

class CPGNNConv(nn.Module):
    """
    CPGNN Convolution Layer with Compatibility Matrix.

    Uses Chebyshev-2 (2-hop) polynomial for prior belief estimation,
    then performs compatibility-based propagation.

    Args:
        in_features: Input feature dimension
        out_features: Output feature dimension (per head)
        num_classes: Number of classes
        heads: Number of attention heads (for parameter matching)
        dropout: Dropout rate
        propagation_steps: Number of belief propagation steps
        data: PyG Data object for compatibility matrix initialization
        reg_weight: Regularization weight for H matrix (default: 5e-4)
    """
    def __init__(self, in_features, out_features, num_classes, heads=1,
                 dropout=0.0, propagation_steps=2, data=None, reg_weight=5e-4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_classes = num_classes
        self.heads = heads
        self.out_features_total = out_features * heads
        self.propagation_steps = propagation_steps
        self.dropout = nn.Dropout(dropout)
        self.reg_weight = reg_weight

        # Chebyshev-2 polynomial for feature transformation (2-hop aggregation)
        # T_0(x) = x, T_1(x) = Â@x, T_2(x) = 2*Â@Â@x - x
        self.cheby_0 = nn.Linear(in_features, self.out_features_total)  # Self features
        self.cheby_1 = nn.Linear(in_features, self.out_features_total)  # 1-hop neighbors
        self.cheby_2 = nn.Linear(in_features, self.out_features_total)  # 2-hop neighbors

        # Compatibility matrix H: (num_classes, num_classes)
        # This is the key component that models class relationships
        self.H = nn.Parameter(torch.zeros(num_classes, num_classes))

        # Class embedding for belief initialization from Chebyshev features
        self.class_embed = nn.Linear(self.out_features_total, num_classes)

        self.reset_parameters(data)

    def get_regularization_loss(self):
        """
        Compute L1 regularization loss on H matrix row sums.
        Following original CPGNN implementation:
        L1 norm of row-sums encourages balanced label compatibility.

        Returns:
            loss: Scalar regularization loss
        """
        # Sum across columns (axis=1) to get row sums
        row_sums = self.H.sum(dim=1)  # (num_classes,)
        # Compute L1 norm of row sums
        reg_loss = torch.norm(row_sums, p=1)
        return self.reg_weight * reg_loss

    def reset_parameters(self, data=None):
        """Initialize parameters."""
        # Initialize Chebyshev-2 layers
        nn.init.xavier_uniform_(self.cheby_0.weight)
        if self.cheby_0.bias is not None:
            nn.init.zeros_(self.cheby_0.bias)

        nn.init.xavier_uniform_(self.cheby_1.weight)
        if self.cheby_1.bias is not None:
            nn.init.zeros_(self.cheby_1.bias)

        nn.init.xavier_uniform_(self.cheby_2.weight)
        if self.cheby_2.bias is not None:
            nn.init.zeros_(self.cheby_2.bias)

        # Initialize class embedding
        nn.init.xavier_uniform_(self.class_embed.weight)
        if self.class_embed.bias is not None:
            nn.init.zeros_(self.class_embed.bias)

        # Initialize compatibility matrix from data
        # Note: H should be centered (H_hat - 1/C) to match the belief propagation formulation
        if data is not None:
            try:
                H_init = compute_compatibility_matrix(data, use_train=True)
                self.H.data.copy_(torch.from_numpy(H_init).float())
            except Exception as e:
                print(f"Warning: Failed to initialize H from data: {e}")
                # Fallback: centered identity + small random noise (homophily assumption)
                # H_init = I - 1/C
                nn.init.eye_(self.H)
                self.H.data -= 1.0 / self.num_classes
                self.H.data += torch.randn_like(self.H) * 0.01
        else:
            # Default: centered identity matrix (assumes homophily)
            # H_init = I - 1/C
            nn.init.eye_(self.H)
            self.H.data -= 1.0 / self.num_classes

    def forward(self, x, edge_index):
        """
        Forward pass with Chebyshev-2 prior belief and compatibility propagation.

        Args:
            x: Node features (num_nodes, in_features)
            edge_index: Edge indices (2, num_edges)

        Returns:
            out: Post-belief probabilities (num_nodes, num_classes)
        """
        num_nodes = x.size(0)

        # Remove self-loops (CPGNN operates on adjacency without self-loops)
        # edge_index, _ = remove_self_loops(edge_index)

        # Step 1: Compute Chebyshev-2 polynomial features
        # Compute normalized adjacency for message passing
        row, col = edge_index
        edge_weight = torch.ones(edge_index.size(1), device=x.device)
        deg = degree(row, num_nodes, dtype=x.dtype)
        # Handle degree=0 nodes: use 1.0 to avoid division by zero
        # These nodes will have zero contribution from neighbors anyway
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        deg_inv_sqrt[torch.isnan(deg_inv_sqrt)] = 0
        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

        # T_0(x) = x (self features)
        T_0 = x

        # T_1(x) = Â @ x (1-hop aggregation)
        # For nodes with degree=0, T_1 will remain zero (no neighbors)
        T_1 = torch.zeros_like(x)
        T_1.index_add_(0, col, norm.view(-1, 1) * x[row])

        # T_2(x) = 2 * Â @ T_1 - T_0 (2-hop via Chebyshev recurrence)
        T_1_agg = torch.zeros_like(x)
        T_1_agg.index_add_(0, col, norm.view(-1, 1) * T_1[row])
        T_2 = 2 * T_1_agg - T_0

        # Combine Chebyshev terms with learnable weights
        x_cheby = self.cheby_0(T_0) + self.cheby_1(T_1) + self.cheby_2(T_2)
        x_cheby = F.relu(x_cheby)
        x_cheby = self.dropout(x_cheby)

        # Step 2: Compute prior beliefs from Chebyshev features
        logits = self.class_embed(x_cheby)  # (num_nodes, num_classes)
        prior_beliefs = F.softmax(logits, dim=1)  # (num_nodes, num_classes)

        # Step 3: Center prior beliefs (following original CPGNN implementation)
        # E_hat = prior_belief - (1 / num_classes)
        uniform_prior = 1.0 / self.num_classes
        E_hat = prior_beliefs - uniform_prior  # (num_nodes, num_classes)

        # Step 4: Compatibility-guided belief propagation
        # Initialize B_hat = E_hat
        B_hat = E_hat.clone()

        for step in range(self.propagation_steps):
            # Transform beliefs by compatibility matrix
            B_transformed = B_hat @ self.H  # (num_nodes, num_classes)

            # Aggregate transformed beliefs from neighbors
            B_neighbor = torch.zeros_like(B_hat)
            B_neighbor.index_add_(0, col, norm.view(-1, 1) * B_transformed[row])

            # Update beliefs: B_hat = E_hat + propagated_beliefs
            # (No learnable weight, direct propagation as in original CPGNN)
            B_hat = E_hat + B_neighbor
            B_hat = F.relu(B_hat)

        # Step 5: Denormalize beliefs (add uniform prior back)
        # post_belief = B_hat + (1 / num_classes)
        post_beliefs = B_hat + uniform_prior  # (num_nodes, num_classes)

        return post_beliefs
