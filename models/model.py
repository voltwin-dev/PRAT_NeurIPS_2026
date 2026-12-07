"""

GNN Models for Node Classification

Includes PRAT plus the 11 baselines reported in the paper:
- Standard GNNs: GCN, SAGE, GIN
- Attention-based: GAT, GATv2, ScaledDot (SDP)
- Heterophily-adapted: CPGNN, FAGCN, BernNet, GPR-GNN, H2GCN

(Geom-GCN baseline numbers in the paper are quoted from prior work and the
model is not re-implemented here.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, GATConv, GATv2Conv, SAGEConv, APPNP
from torch_geometric.utils import remove_self_loops

# Import custom layers from separate modules
from models.prat import PRAT, compute_graph_signature_eigenvalues
from models.scaled_dot import ScaledDotProductGAT
from models.cpgnn import CPGNNConv
from models.fagcn import FAGCNConv
from models.bernnet import BernNet
from models.gprgnn import GPRGNN
from models.h2gcn import H2GCN


class BaseGNN(nn.Module):
    """
    Base GNN class with encoder-decoder architecture pattern.

    Used only by PRATModel which requires this specific architecture.
    Other models (GCN, GAT, etc.) use conv-only architecture.

    Architecture:
        enc (nfeat -> nhid) -> convs (nhid -> nhid) x nlayers -> dec (nhid -> nclass)

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads (for attention-based models)
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5):
        super().__init__()
        self.drop_in = drop_in
        self.drop = drop
        self.nlayers = nlayers
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid

        self.enc = nn.Linear(nfeat, nhid)
        self.dec = nn.Linear(nhid, nclass)
        self.convs = nn.ModuleList()

    def _apply_activation(self, x):
        """Apply activation function after convolution. Override if needed."""
        return F.relu(x)

    def _handle_3d_tensor(self, x):
        """Handle 3D tensors from some conv layers."""
        if x.dim() == 3:
            x = x.mean(dim=1)
        return x

    def forward(self, data, return_attention=False, return_raw_scores=False):
        """
        Forward pass.

        Args:
            data: PyG Data object
            return_attention: If True, return attention weights (for supported models)
            return_raw_scores: If True, return raw attention scores

        Returns:
            logits: Class logits (N, nclass)
            attention_weights: (optional) List of attention weights per layer
        """
        X, edge_index = data.x, data.edge_index
        X = F.dropout(X, self.drop_in, training=self.training)
        X = F.relu(self.enc(X))

        attention_weights = []

        for i in range(self.nlayers):
            X_out = self.convs[i](X, edge_index)
            X = self._apply_activation(X_out)
            X = self._handle_3d_tensor(X)

        X = F.dropout(X, self.drop, training=self.training)

        if return_attention:
            return self.dec(X), attention_weights
        return self.dec(X)

    def get_regularization_loss(self):
        """Get regularization loss (override for models that need it)."""
        return torch.tensor(0.0, device=next(self.parameters()).device)


class PRATModel(BaseGNN):
    """
    PRAT: Pseudo-Riemannian Attention Network

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
        init_type: Initialization type for D matrix ('signature', 'ones', 'index')
        data: PyG Data object for signature-based initialization
        freeze_lambda: Keep D (the paper's Lambda) at its initialization (the PRAT_fixed ablation)
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4,
                 drop_in=0.5, drop=0.5, init_type='signature', data=None, freeze_lambda=False):
        super().__init__(nfeat, nhid, nclass, nlayers, heads, drop_in, drop)
        self.init_type = init_type

        out_dim = nhid // heads
        for i in range(nlayers):
            self.convs.append(
                PRAT(nhid, out_dim, nclass, heads=heads, init_type=init_type, data=data,
                     freeze_lambda=freeze_lambda)
            )

    def forward(self, data, return_attention=False, return_raw_scores=False):
        X, edge_index = data.x, data.edge_index
        X = F.dropout(X, self.drop_in, training=self.training)
        X = F.relu(self.enc(X))

        attention_weights = []

        for i in range(self.nlayers):
            if return_attention:
                if return_raw_scores:
                    X_out, alpha, raw_scores, edge_idx = self.convs[i](
                        X, edge_index, return_attention=True, return_raw_scores=True
                    )
                    attention_weights.append((alpha, raw_scores, edge_idx))
                else:
                    X_out, alpha, edge_idx = self.convs[i](X, edge_index, return_attention=True)
                    attention_weights.append((alpha, edge_idx))
            else:
                X_out = self.convs[i](X, edge_index)

            X = F.relu(X_out)
            X = self._handle_3d_tensor(X)

        X = F.dropout(X, self.drop, training=self.training)

        if return_attention:
            return self.dec(X), attention_weights
        return self.dec(X)


class ScaledDotModel(nn.Module):
    """
    Scaled Dot-Product Attention GNN

    Architecture with encoder/decoder (matches PRAT structure):
    - Encoder (linear): nfeat -> nhid
    - Conv layers: nhid -> nhid (nlayers)
    - Decoder (linear): nhid -> nclass

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5):
        super().__init__()
        self.drop_in = drop_in
        self.drop = drop
        self.nlayers = nlayers
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid

        # Encoder
        self.enc = nn.Linear(nfeat, nhid)

        # Conv layers (all nhid -> nhid)
        self.convs = nn.ModuleList()
        out_dim = nhid // heads
        for i in range(nlayers):
            self.convs.append(ScaledDotProductGAT(nhid, out_dim, heads=heads))

        # Decoder
        self.dec = nn.Linear(nhid, nclass)

    def forward(self, data, return_attention=False, return_raw_scores=False):
        X, edge_index = data.x, data.edge_index

        # Encoder
        X = F.dropout(X, p=self.drop_in, training=self.training)
        X = self.enc(X)
        X = F.relu(X)

        # Conv layers
        attention_weights = []
        for i in range(self.nlayers):
            X = F.dropout(X, p=self.drop, training=self.training)

            if return_attention:
                X, (alpha, edge_idx) = self.convs[i](X, edge_index, return_attention=True)
                attention_weights.append((alpha, edge_idx))
            else:
                X = self.convs[i](X, edge_index)

            X = F.relu(X)
            if X.dim() == 3:
                X = X.mean(dim=1)

        # Decoder
        X = F.dropout(X, p=self.drop, training=self.training)
        X = self.dec(X)

        if return_attention:
            return X, attention_weights
        return X

    def get_regularization_loss(self):
        return torch.tensor(0.0, device=next(self.parameters()).device)


class GATModel(nn.Module):
    """
    Graph Attention Network (GAT)

    Architecture with encoder/decoder (matches PRAT structure):
    - Encoder (linear): nfeat -> nhid
    - GAT layers: nhid -> nhid (nlayers)
    - Decoder (linear): nhid -> nclass

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5):
        super().__init__()
        self.drop_in = drop_in
        self.drop = drop
        self.nlayers = nlayers
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid

        # Encoder
        self.enc = nn.Linear(nfeat, nhid)

        # GAT layers (all nhid -> nhid)
        self.convs = nn.ModuleList()
        out_dim = nhid // heads
        for i in range(nlayers):
            self.convs.append(GATConv(nhid, out_dim, heads=heads, concat=True))

        # Decoder
        self.dec = nn.Linear(nhid, nclass)

    def forward(self, data, return_attention=False, return_raw_scores=False):
        X, edge_index = data.x, data.edge_index

        # Encoder
        X = F.dropout(X, p=self.drop_in, training=self.training)
        X = self.enc(X)
        X = F.relu(X)

        # GAT layers
        attention_weights = []
        for i in range(self.nlayers):
            X = F.dropout(X, p=self.drop, training=self.training)

            if return_attention:
                X, (edge_idx, alpha) = self.convs[i](X, edge_index, return_attention_weights=True)
                attention_weights.append((alpha, edge_idx))
            else:
                X = self.convs[i](X, edge_index)

            X = F.relu(X)

        # Decoder
        X = F.dropout(X, p=self.drop, training=self.training)
        X = self.dec(X)

        if return_attention:
            return X, attention_weights
        return X

    def get_regularization_loss(self):
        return torch.tensor(0.0, device=next(self.parameters()).device)


class GATv2Model(nn.Module):
    """
    Graph Attention Network v2 (GATv2)

    Architecture with encoder/decoder (matches PRAT structure):
    - Encoder (linear): nfeat -> nhid
    - GATv2 layers: nhid -> nhid (nlayers)
    - Decoder (linear): nhid -> nclass

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5):
        super().__init__()
        self.drop_in = drop_in
        self.drop = drop
        self.nlayers = nlayers
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid

        # Encoder
        self.enc = nn.Linear(nfeat, nhid)

        # GATv2 layers (all nhid -> nhid)
        self.convs = nn.ModuleList()
        out_dim = nhid // heads
        for i in range(nlayers):
            self.convs.append(GATv2Conv(nhid, out_dim, heads=heads, share_weights=True, concat=True))

        # Decoder
        self.dec = nn.Linear(nhid, nclass)

    def forward(self, data, return_attention=False, return_raw_scores=False):
        X, edge_index = data.x, data.edge_index

        # Encoder
        X = F.dropout(X, p=self.drop_in, training=self.training)
        X = self.enc(X)
        X = F.relu(X)

        # GATv2 layers
        attention_weights = []
        for i in range(self.nlayers):
            X = F.dropout(X, p=self.drop, training=self.training)

            if return_attention:
                X, (edge_idx, alpha) = self.convs[i](X, edge_index, return_attention_weights=True)
                attention_weights.append((alpha, edge_idx))
            else:
                X = self.convs[i](X, edge_index)

            X = F.relu(X)

        # Decoder
        X = F.dropout(X, p=self.drop, training=self.training)
        X = self.dec(X)

        if return_attention:
            return X, attention_weights
        return X

    def get_regularization_loss(self):
        return torch.tensor(0.0, device=next(self.parameters()).device)


class GCNModel(nn.Module):
    """
    Graph Convolutional Network (GCN)

    Conv-only architecture without separate encoder/decoder:
    - First conv: nfeat -> nhid
    - Middle convs: nhid -> nhid
    - Last conv: nhid -> nclass

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads (unused, for API compatibility)
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5):
        super().__init__()
        self.drop_in = drop_in
        self.drop = drop
        self.nlayers = nlayers
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid

        self.convs = nn.ModuleList()

        # First layer: nfeat -> nhid
        self.convs.append(GCNConv(nfeat, nhid))

        # Middle layers: nhid -> nhid
        for i in range(1, nlayers - 1):
            self.convs.append(GCNConv(nhid, nhid))

        # Last layer: nhid -> nclass (if nlayers > 1)
        if nlayers > 1:
            self.convs.append(GCNConv(nhid, nclass))

    def forward(self, data, return_attention=False, return_raw_scores=False):
        X, edge_index = data.x, data.edge_index

        for i in range(self.nlayers):
            X = self.convs[i](X, edge_index)

            # Apply activation and dropout for all but last layer
            if i < self.nlayers - 1:
                X = F.relu(X)
                X = F.dropout(X, p=self.drop, training=self.training)

        if return_attention:
            return X, []
        return X

    def get_regularization_loss(self):
        return torch.tensor(0.0, device=next(self.parameters()).device)


class SAGEModel(nn.Module):
    """
    GraphSAGE (Graph Sample and Aggregate)

    Conv-only architecture without separate encoder/decoder:
    - First conv: nfeat -> nhid
    - Middle convs: nhid -> nhid
    - Last conv: nhid -> nclass

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads (unused, for API compatibility)
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5):
        super().__init__()
        self.drop_in = drop_in
        self.drop = drop
        self.nlayers = nlayers
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid

        self.convs = nn.ModuleList()

        # First layer: nfeat -> nhid
        self.convs.append(SAGEConv(nfeat, nhid))

        # Middle layers: nhid -> nhid
        for i in range(1, nlayers - 1):
            self.convs.append(SAGEConv(nhid, nhid))

        # Last layer: nhid -> nclass (if nlayers > 1)
        if nlayers > 1:
            self.convs.append(SAGEConv(nhid, nclass))

    def forward(self, data, return_attention=False, return_raw_scores=False):
        X, edge_index = data.x, data.edge_index

        for i in range(self.nlayers):
            X = self.convs[i](X, edge_index)

            # Apply activation and dropout for all but last layer
            if i < self.nlayers - 1:
                X = F.relu(X)
                X = F.dropout(X, p=self.drop, training=self.training)

        if return_attention:
            return X, []
        return X

    def get_regularization_loss(self):
        return torch.tensor(0.0, device=next(self.parameters()).device)


class GINModel(nn.Module):
    """
    Graph Isomorphism Network (GIN)

    Conv-only architecture without separate encoder/decoder:
    - First conv: nfeat -> nhid
    - Middle convs: nhid -> nhid
    - Last conv: nhid -> nclass

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads (unused, for API compatibility)
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5):
        super().__init__()
        self.drop_in = drop_in
        self.drop = drop
        self.nlayers = nlayers
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid

        self.convs = nn.ModuleList()

        # First layer: nfeat -> nhid
        mlp1 = nn.Sequential(
            nn.Linear(nfeat, nhid),
            nn.ReLU(),
            nn.Linear(nhid, nhid)
        )
        self.convs.append(GINConv(mlp1, train_eps=True))

        # Middle layers: nhid -> nhid
        for i in range(1, nlayers - 1):
            mlp = nn.Sequential(
                nn.Linear(nhid, nhid),
                nn.ReLU(),
                nn.Linear(nhid, nhid)
            )
            self.convs.append(GINConv(mlp, train_eps=True))

        # Last layer: nhid -> nclass (if nlayers > 1)
        if nlayers > 1:
            mlp_last = nn.Sequential(
                nn.Linear(nhid, nhid),
                nn.ReLU(),
                nn.Linear(nhid, nclass)
            )
            self.convs.append(GINConv(mlp_last, train_eps=True))

    def forward(self, data, return_attention=False, return_raw_scores=False):
        X, edge_index = data.x, data.edge_index

        for i in range(self.nlayers):
            X = self.convs[i](X, edge_index)

            # Apply activation and dropout for all but last layer
            if i < self.nlayers - 1:
                X = F.relu(X)
                X = F.dropout(X, p=self.drop, training=self.training)

        if return_attention:
            return X, []
        return X

    def get_regularization_loss(self):
        return torch.tensor(0.0, device=next(self.parameters()).device)


class CPGNNModel(nn.Module):
    """
    Compatibility-based Graph Neural Network (CPGNN)

    Note: CPGNN has a different architecture - single conv layer with internal
    propagation steps, returns logits directly (no separate decoder).

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of propagation steps (not actual layers)
        heads: Number of attention heads
        drop_in: Input dropout rate
        drop: Dropout rate for conv layer
        data: PyG Data object for compatibility matrix initialization
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4,
                 drop_in=0.5, drop=0.5, data=None):
        super().__init__()
        self.drop_in = drop_in
        self.drop = drop
        self.nlayers = nlayers
        self.nclass = nclass
        self.heads = heads

        self.enc = nn.Linear(nfeat, nhid)
        self.dec = None  # CPGNN returns logits directly

        out_dim = nhid // heads
        self.convs = nn.ModuleList([
            CPGNNConv(nhid, out_dim, nclass, heads=heads,
                     dropout=drop, propagation_steps=nlayers, data=data)
        ])

    def forward(self, data, return_attention=False, return_raw_scores=False):
        X, edge_index = data.x, data.edge_index
        X = F.dropout(X, self.drop_in, training=self.training)
        X = F.relu(self.enc(X))

        logits = self.convs[0](X, edge_index)
        return logits

    def get_regularization_loss(self):
        """Get regularization loss from CPGNN layer."""
        return self.convs[0].get_regularization_loss()


class FAGCNModel(BaseGNN):
    """
    Frequency Adaptive Graph Convolutional Network (FAGCN)

    Uses residual connections with eps parameter as in the original paper:
    h = eps * raw + h (where raw is the initial hidden representation)

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Number of layers
        heads: Number of attention heads (used for dimension compatibility)
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate (also used for edge dropout)
        eps: Residual connection weight (default: 0.2)
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5, eps=0.2):
        super().__init__(nfeat, nhid, nclass, nlayers, heads, drop_in, drop)
        self.eps = eps

        for i in range(nlayers):
            self.convs.append(
                FAGCNConv(nhid, nhid, dropout=drop)
            )

    def forward(self, data, return_attention=False, return_raw_scores=False):
        """
        Forward pass with residual connections.

        Implements: h = eps * raw + conv(h) for each layer
        """
        X, edge_index = data.x, data.edge_index
        X = F.dropout(X, self.drop_in, training=self.training)
        X = F.relu(self.enc(X))

        # Store raw for residual connection (as in original FAGCN)
        raw = X

        for i in range(self.nlayers):
            X = self.convs[i](X, edge_index)
            # Residual connection: h = eps * raw + h
            X = self.eps * raw + X

        X = F.dropout(X, self.drop, training=self.training)

        if return_attention:
            return self.dec(X), []
        return self.dec(X)


class BernNetModel(nn.Module):
    """
    BernNet: Learning Arbitrary Graph Spectral Filters via Bernstein Approximation

    Uses Bernstein polynomial basis to approximate spectral filters, enabling
    learning of both low-pass and high-pass filters.

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Not used (for API compatibility)
        heads: Not used (for API compatibility)
        drop_in: Input dropout rate (used as dropout)
        drop: Hidden layer dropout rate (used as dprate)
        K: Order of Bernstein polynomial (default: 10)
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5,
                 K=10):
        super().__init__()
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid
        self.nlayers = nlayers
        self.drop_in = drop_in
        self.drop = drop

        self.model = BernNet(
            nfeat=nfeat,
            nhid=nhid,
            nclass=nclass,
            K=K,
            dropout=drop_in,
            dprate=drop
        )

    def forward(self, data, return_attention=False, return_raw_scores=False):
        logits = self.model(data)
        if return_attention:
            return logits, []
        return logits

    def get_regularization_loss(self):
        """Get regularization loss (not used by BernNet)."""
        return torch.tensor(0.0, device=next(self.parameters()).device)


class GPRGNNModel(nn.Module):
    """
    GPR-GNN: Generalized PageRank Graph Neural Network

    Learns adaptive propagation weights using Generalized PageRank.

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Not used (for API compatibility)
        heads: Not used (for API compatibility)
        drop_in: Input dropout rate (used as dropout)
        drop: Hidden layer dropout rate (used as dprate)
        K: Number of propagation steps (default: 10)
        alpha: Teleport probability (default: 0.1)
        Init: Initialization method (default: 'PPR')
    """
    def __init__(self, nfeat, nhid, nclass, nlayers, heads=4, drop_in=0.5, drop=0.5,
                 K=10, alpha=0.1, Init='PPR'):
        super().__init__()
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid
        self.nlayers = nlayers
        self.drop_in = drop_in
        self.drop = drop

        self.model = GPRGNN(
            nfeat=nfeat,
            nhid=nhid,
            nclass=nclass,
            K=K,
            alpha=alpha,
            Init=Init,
            dropout=drop_in,
            dprate=drop
        )

    def forward(self, data, return_attention=False, return_raw_scores=False):
        logits = self.model(data)
        if return_attention:
            return logits, []
        return logits

    def get_regularization_loss(self):
        """Get regularization loss (not used by GPRGNN)."""
        return torch.tensor(0.0, device=next(self.parameters()).device)


class H2GCNModel(nn.Module):
    """
    H2GCN: Heterophily-aware Graph Convolutional Network

    Uses separate aggregation from 1-hop and 2-hop neighborhoods.

    Args:
        nfeat: Input feature dimension
        nhid: Hidden dimension
        nclass: Number of output classes
        nlayers: Not used (for API compatibility)
        heads: Not used (for API compatibility)
        drop_in: Input dropout rate
        drop: Hidden layer dropout rate
        k: Number of propagation rounds (default: 2)
        use_relu: Whether to use ReLU activation (default: True)
    """
    def __init__(self, nfeat, nhid, nclass, nlayers=2, heads=4, drop_in=0.5, drop=0.5,
                 k=2, use_relu=True, data=None):
        super().__init__()
        self.nclass = nclass
        self.heads = heads
        self.nhid = nhid
        self.nlayers = nlayers
        self.drop_in = drop_in
        self.drop = drop

        self.model = H2GCN(
            nfeat=nfeat,
            nhid=nhid,
            nclass=nclass,
            k=k,
            dropout=drop,
            use_relu=use_relu
        )

    def forward(self, data, return_attention=False, return_raw_scores=False):
        out = self.model(data)
        if return_attention:
            return out, []
        return out

    def get_regularization_loss(self):
        """Get regularization loss."""
        return self.model.get_regularization_loss()



MODEL_CLASSES = {
    'PRAT': PRATModel,
    'ScaledDot': ScaledDotModel,
    'GAT': GATModel,
    'GATv2': GATv2Model,
    'GCN': GCNModel,
    'SAGE': SAGEModel,
    'GIN': GINModel,
    'CPGNN': CPGNNModel,
    'FAGCN': FAGCNModel,
    'BernNet': BernNetModel,
    'GPR-GNN': GPRGNNModel,
    'H2GCN': H2GCNModel,
}


def get_model_class(model_name):
    """Look up a model class by name.

    Args:
        model_name: Model identifier (e.g., 'PRAT', 'GAT', 'BernNet').
    Returns:
        The model class.
    Raises:
        ValueError: if model_name is not registered.
    """
    if model_name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_CLASSES.keys())}")
    return MODEL_CLASSES[model_name]
