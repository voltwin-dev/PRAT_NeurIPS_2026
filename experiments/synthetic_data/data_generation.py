"""
Synthetic Data Generation Module
=================================
Provides functions for generating synthetic heterophilic datasets with controllable
homophily and graph signature.
"""

import torch
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, coalesce
from typing import Optional, Tuple


def generate_synthetic_heterophilic_dataset_with_signature(
    n: int,
    m: int,
    num_classes: int,
    m1: int,
    m2: int,
    num_edges: int,
    homophily_ratio: float = 0.5,
    target_signature: Optional[Tuple[int, int, int]] = None,
    feature_noise_std: float = 0.0,
    seed: Optional[int] = None,
    max_matrix_attempts: int = 2000
) -> Tuple[Data, np.ndarray]:
    """
    Generate synthetic dataset with controllable homophily and graph signature.

    Args:
        n: Number of nodes
        m: Number of features
        num_classes: Number of classes
        m1: Base shared feature size
        m2: Class-specific feature size
        num_edges: Target number of edges
        homophily_ratio: Target homophily ratio (0.0 to 1.0)
        target_signature: Target eigenvalue signature as (n_pos, n_zero, n_neg)
        feature_noise_std: Standard deviation of Gaussian noise added to features
        seed: Random seed
        max_matrix_attempts: Maximum attempts to find valid edge count matrix

    Returns:
        Tuple of (Data, eigenvalues array)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    # --- 1. Label & Feature Generation ---
    perm = torch.randperm(m).tolist()
    base_shared_size = m1
    base_shared_coords = perm[:base_shared_size]
    current_pos = base_shared_size
    J_c_list = []

    for c in range(num_classes):
        drop_ratio = np.random.uniform(0, 0.2)
        num_drop = int(len(base_shared_coords) * drop_ratio)
        if num_drop > 0:
            drop_indices = np.random.choice(len(base_shared_coords), num_drop, replace=False)
            class_shared_coords = [coord for i, coord in enumerate(base_shared_coords) if i not in drop_indices]
        else:
            class_shared_coords = base_shared_coords.copy()
        base_unique_size = m2 - len(class_shared_coords)
        noise = int(m2 * np.random.uniform(0, 0.2))
        unique_size = base_unique_size + noise
        if current_pos + unique_size <= m:
            unique_coords = perm[current_pos:current_pos + unique_size]
            current_pos += unique_size
        else:
            unique_coords = perm[current_pos:]
            current_pos = m
        J_c = torch.tensor(class_shared_coords + unique_coords, dtype=torch.long)
        J_c_list.append(J_c)

    class_distribution = torch.ones(num_classes) / num_classes
    y = torch.multinomial(class_distribution, n, replacement=True)

    p_matrix = 0.3 + 0.4 * torch.rand(num_classes, m)
    p_matrix = p_matrix.clamp(0.05, 0.95)

    x = torch.zeros(n, m)
    for c in range(num_classes):
        class_mask = (y == c)
        n_c = class_mask.sum().item()
        if n_c == 0:
            continue
        J_c = J_c_list[c]
        for j in J_c:
            p_cj = p_matrix[c, j].item()
            x[class_mask, j] = torch.bernoulli(torch.full((n_c,), p_cj))

    if feature_noise_std > 0:
        x = x + torch.randn_like(x) * feature_noise_std

    y_original = y.clone()

    # --- 2. Edge Count Matrix Search ---
    class_nodes = [torch.where(y_original == c)[0] for c in range(num_classes)]
    class_counts = np.array([len(nodes) for nodes in class_nodes])
    valid_class_indices = [i for i, count in enumerate(class_counts) if count > 0]
    num_valid_classes = len(valid_class_indices)

    target_homo = int(num_edges * homophily_ratio)
    target_hetero = num_edges - target_homo

    found_matrix = False
    best_edge_counts = None
    final_eigenvalues = None

    for attempt in range(max_matrix_attempts):
        base_mat = np.random.rand(num_valid_classes, num_valid_classes)
        sym_mat = (base_mat + base_mat.T) / 2

        diag_mask = np.eye(num_valid_classes, dtype=bool)
        off_diag_mask = ~diag_mask

        current_diag_sum = np.sum(sym_mat[diag_mask])
        current_off_diag_sum = np.sum(sym_mat[off_diag_mask])

        if target_homo > 0:
            if current_diag_sum < 1e-9:
                sym_mat[diag_mask] = 1.0
                current_diag_sum = num_valid_classes
            sym_mat[diag_mask] *= (target_homo / current_diag_sum)
        else:
            sym_mat[diag_mask] = 0

        if target_hetero > 0:
            if current_off_diag_sum < 1e-9:
                base_off = np.random.rand(num_valid_classes, num_valid_classes)
                base_off = (base_off + base_off.T) / 2
                sym_mat[off_diag_mask] = base_off[off_diag_mask]
                current_off_diag_sum = np.sum(sym_mat[off_diag_mask])
            sym_mat[off_diag_mask] *= ((2 * target_hetero) / current_off_diag_sum)
        else:
            sym_mat[off_diag_mask] = 0

        edge_counts_int = np.rint(sym_mat).astype(int)

        for r in range(num_valid_classes):
            for c in range(r + 1, num_valid_classes):
                edge_counts_int[c, r] = edge_counts_int[r, c]

        current_sum = np.sum(np.triu(edge_counts_int))
        diff = num_edges - current_sum

        while diff != 0:
            r = np.random.randint(0, num_valid_classes)
            c = np.random.randint(r, num_valid_classes)

            if diff > 0:
                edge_counts_int[r, c] += 1
                edge_counts_int[c, r] += 1
                diff -= 1
            elif diff < 0:
                if edge_counts_int[r, c] > 0:
                    edge_counts_int[r, c] -= 1
                    edge_counts_int[c, r] -= 1
                    diff += 1

        # Compute signature
        counts_vec = class_counts[valid_class_indices]
        denom = np.outer(counts_vec, counts_vec)
        denom[denom == 0] = 1

        check_mat = edge_counts_int.astype(float).copy()
        np.fill_diagonal(check_mat, np.diag(check_mat) * 2)

        sig_mat_candidate = check_mat / denom
        evals = np.linalg.eigvalsh(sig_mat_candidate)
        evals = np.sort(evals)[::-1]  # Sort descending

        tol = 1e-8
        n_pos = np.sum(evals > tol)
        n_neg = np.sum(evals < -tol)
        n_zero = np.sum(np.abs(evals) <= tol)

        if target_signature is not None:
            if (n_pos, n_zero, n_neg) == target_signature:
                found_matrix = True
                best_edge_counts = edge_counts_int
                final_eigenvalues = evals
                break
        else:
            found_matrix = True
            best_edge_counts = edge_counts_int
            final_eigenvalues = evals
            break

    if not found_matrix:
        raise ValueError(f"Could not generate graph with signature {target_signature} at h={homophily_ratio}")

    # --- 3. Edge Sampling ---
    edge_list = []

    for r in range(num_valid_classes):
        for c in range(r, num_valid_classes):
            count = best_edge_counts[r, c]
            if count == 0:
                continue

            class_id_1 = valid_class_indices[r]
            class_id_2 = valid_class_indices[c]
            nodes_1 = class_nodes[class_id_1]
            nodes_2 = class_nodes[class_id_2]
            n1 = len(nodes_1)
            n2 = len(nodes_2)

            if r == c:
                max_edges = n1 * (n1 - 1) // 2
                if count > max_edges:
                    count = max_edges

                sampled_edges = set()
                while len(sampled_edges) < count:
                    batch_size = (count - len(sampled_edges)) * 2
                    idx = torch.randint(0, n1, (2, batch_size))
                    mask = idx[0] != idx[1]
                    valid_idx = idx[:, mask]
                    valid_idx, _ = torch.sort(valid_idx, dim=0)
                    pairs = list(zip(valid_idx[0].tolist(), valid_idx[1].tolist()))
                    sampled_edges.update(pairs)

                final_edges_list = list(sampled_edges)
                if len(final_edges_list) > count:
                    final_edges_list = final_edges_list[:count]

                if len(final_edges_list) > 0:
                    edges_np = np.array(final_edges_list).T
                    u = nodes_1[torch.from_numpy(edges_np[0]).long()]
                    v = nodes_1[torch.from_numpy(edges_np[1]).long()]
                    edge_list.append(torch.stack([u, v], dim=0))
            else:
                max_edges = n1 * n2
                if count > max_edges:
                    count = max_edges

                sampled_edges = set()
                while len(sampled_edges) < count:
                    batch_size = (count - len(sampled_edges)) * 2
                    idx1 = torch.randint(0, n1, (batch_size,))
                    idx2 = torch.randint(0, n2, (batch_size,))
                    pairs = list(zip(idx1.tolist(), idx2.tolist()))
                    sampled_edges.update(pairs)

                final_edges_list = list(sampled_edges)
                if len(final_edges_list) > count:
                    final_edges_list = final_edges_list[:count]

                if len(final_edges_list) > 0:
                    edges_np = np.array(final_edges_list).T
                    u = nodes_1[torch.from_numpy(edges_np[0]).long()]
                    v = nodes_2[torch.from_numpy(edges_np[1]).long()]
                    edge_list.append(torch.stack([u, v], dim=0))

    if len(edge_list) > 0:
        edge_index = torch.cat(edge_list, dim=1)
        edge_index = to_undirected(edge_index, num_nodes=n)
        edge_index = coalesce(edge_index, num_nodes=n)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    # Create masks
    indices = torch.randperm(n)
    n_train = int(n * 0.6)
    n_valid = int(n * 0.2)
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[indices[:n_train]] = True
    val_mask[indices[n_train:n_train + n_valid]] = True
    test_mask[indices[n_train + n_valid:]] = True

    data = Data(x=x, y=y, edge_index=edge_index, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
    data.num_classes = num_classes
    data.homophily_ratio = homophily_ratio

    return data, final_eigenvalues


def compute_homophily(data: Data) -> float:
    """Compute actual edge homophily (excluding self-loops)."""
    edge_index = data.edge_index
    y = data.y
    mask = edge_index[0] != edge_index[1]
    src = edge_index[0][mask]
    dst = edge_index[1][mask]
    same_label = (y[src] == y[dst]).float()
    return same_label.mean().item()
