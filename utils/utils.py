import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.utils import softmax, to_undirected, coalesce, remove_self_loops
from torch_geometric.data import Data


# ============== Training Function ==============
def train_and_evaluate(model, data, config, verbose=False, return_model=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    data = data.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])

    best_val_acc = 0
    best_test_acc = 0
    best_model_state = None
    patience_counter = 0

    for epoch in range(config['epochs']):
        model.train()
        optimizer.zero_grad()
        out = model(data)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])

        # Add CPGNN regularization loss if applicable
        if hasattr(model, 'get_regularization_loss'):
            reg_loss = model.get_regularization_loss()
            loss = loss + reg_loss

        loss.backward()
        optimizer.step()

        # Compute training accuracy for logging (uses the training-mode forward pass)
        train_pred = out.argmax(dim=1)
        train_acc = (train_pred[data.train_mask] == data.y[data.train_mask]).float().mean().item()

        model.eval()
        with torch.no_grad():
            out = model(data)
            pred = out.argmax(dim=1)

            val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
            test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_test_acc = test_acc
                if return_model:
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            # --- Verbose logging block ---
            if verbose and (epoch % 100 == 0):
                print(f"Epoch {epoch:04d}: Loss: {loss.item():.4f}, "
                      f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Test Acc: {test_acc:.4f}")

            if patience_counter >= config['patience']:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break

    if return_model and best_model_state is not None:
        model.load_state_dict(best_model_state)
        model = model.to(device)
        return best_test_acc, model

    return best_test_acc


def compute_graph_signature_matrix(data: Data) -> tuple:
    y = data.y.numpy() if isinstance(data.y, torch.Tensor) else data.y
    edge_index = data.edge_index
    num_nodes = data.num_nodes
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index = coalesce(edge_index, num_nodes=num_nodes)

    num_classes = len(np.unique(y))
    labels = np.unique(y)

    node_counts = {c: np.sum(y == c) for c in labels}

    edge_source = edge_index[0].numpy()
    edge_target = edge_index[1].numpy()

    edge_dict = np.zeros((num_classes, num_classes))
    for i in range(len(edge_source)):
        src_label = y[edge_source[i]]
        tgt_label = y[edge_target[i]]
        edge_dict[src_label, tgt_label] += 1

    sig_mat = np.zeros((num_classes, num_classes))
    for j in range(num_classes):
        for k in range(num_classes):
            if edge_dict[j, k] > 0 and node_counts[j] > 0 and node_counts[k] > 0:
                sig_mat[j, k] = edge_dict[j, k] / (node_counts[j] * node_counts[k])

    sig_mat = 0.5 * (sig_mat + sig_mat.T)

    eigenvalues = np.linalg.eigvalsh(sig_mat)
    eigenvalues = np.sort(eigenvalues)[::-1]

    signature = [
        np.sum(eigenvalues > 1e-8),
        np.sum(np.abs(eigenvalues) <= 1e-8),
        np.sum(eigenvalues < -1e-8)
    ]

    return sig_mat, eigenvalues, signature


# ============== Utility Functions ==============
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


def extract_D_metrics(model):
    """Extract the learned per-layer D metric from a PRAT model."""
    D_metrics = []

    if hasattr(model, 'convs'):
        for layer_idx, conv in enumerate(model.convs):
            if hasattr(conv, 'D'):
                D = conv.D.detach().cpu().numpy()
                D_metrics.append((layer_idx, D))

    return D_metrics


def create_random_split(n, train_ratio=0.6, valid_ratio=0.2, test_ratio=0.2, seed=None):
    if seed is not None:
        rng = np.random.RandomState(seed)
        indices = torch.from_numpy(rng.permutation(n))
    else:
        indices = torch.randperm(n)

    n_train = int(n * train_ratio)
    n_valid = int(n * valid_ratio)

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)

    train_mask[indices[:n_train]] = True
    val_mask[indices[n_train:n_train + n_valid]] = True
    test_mask[indices[n_train + n_valid:]] = True

    return train_mask, val_mask, test_mask
