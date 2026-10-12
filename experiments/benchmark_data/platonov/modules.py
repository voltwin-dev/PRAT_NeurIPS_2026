# Adapted from https://github.com/yandex-research/heterophilous-graphs
# (MIT License, Copyright (c) 2023-present Yandex Research). See LICENSE in this directory.
import numpy as np
import torch
from torch import nn
from dgl import ops
from dgl.nn.functional import edge_softmax


class ResidualModuleWrapper(nn.Module):
    def __init__(self, module, normalization, dim, **kwargs):
        super().__init__()
        self.normalization = normalization(dim)
        self.module = module(dim=dim, **kwargs)

    def forward(self, graph, x):
        x_res = self.normalization(x)
        x_res = self.module(graph, x_res)
        x = x + x_res

        return x


class FeedForwardModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, dropout, input_dim_multiplier=1, **kwargs):
        super().__init__()
        input_dim = int(dim * input_dim_multiplier)
        hidden_dim = int(dim * hidden_dim_multiplier)
        self.linear_1 = nn.Linear(in_features=input_dim, out_features=hidden_dim)
        self.dropout_1 = nn.Dropout(p=dropout)
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(in_features=hidden_dim, out_features=dim)
        self.dropout_2 = nn.Dropout(p=dropout)

    def forward(self, graph, x):
        x = self.linear_1(x)
        x = self.dropout_1(x)
        x = self.act(x)
        x = self.linear_2(x)
        x = self.dropout_2(x)

        return x


class GCNModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, dropout, **kwargs):
        super().__init__()
        self.feed_forward_module = FeedForwardModule(dim=dim,
                                                     hidden_dim_multiplier=hidden_dim_multiplier,
                                                     dropout=dropout)

    def forward(self, graph, x):
        degrees = graph.out_degrees().float()
        degree_edge_products = ops.u_mul_v(graph, degrees, degrees)
        norm_coefs = 1 / degree_edge_products ** 0.5

        x = ops.u_mul_e_sum(graph, x, norm_coefs)

        x = self.feed_forward_module(graph, x)

        return x


class SAGEModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, dropout, **kwargs):
        super().__init__()
        self.feed_forward_module = FeedForwardModule(dim=dim,
                                                     input_dim_multiplier=2,
                                                     hidden_dim_multiplier=hidden_dim_multiplier,
                                                     dropout=dropout)

    def forward(self, graph, x):
        message = ops.copy_u_mean(graph, x)
        x = torch.cat([x, message], axis=1)

        x = self.feed_forward_module(graph, x)

        return x


def _check_dim_and_num_heads_consistency(dim, num_heads):
    if dim % num_heads != 0:
        raise ValueError('Dimension mismatch: hidden_dim should be a multiple of num_heads.')


class GATModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, num_heads, dropout, **kwargs):
        super().__init__()

        _check_dim_and_num_heads_consistency(dim, num_heads)
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.input_linear = nn.Linear(in_features=dim, out_features=dim)

        self.attn_linear_u = nn.Linear(in_features=dim, out_features=num_heads)
        self.attn_linear_v = nn.Linear(in_features=dim, out_features=num_heads, bias=False)
        self.attn_act = nn.LeakyReLU(negative_slope=0.2)

        self.feed_forward_module = FeedForwardModule(dim=dim,
                                                     hidden_dim_multiplier=hidden_dim_multiplier,
                                                     dropout=dropout)

    def forward(self, graph, x):
        x = self.input_linear(x)

        attn_scores_u = self.attn_linear_u(x)
        attn_scores_v = self.attn_linear_v(x)
        attn_scores = ops.u_add_v(graph, attn_scores_u, attn_scores_v)
        attn_scores = self.attn_act(attn_scores)
        attn_probs = edge_softmax(graph, attn_scores)

        x = x.reshape(-1, self.head_dim, self.num_heads)
        x = ops.u_mul_e_sum(graph, x, attn_probs)
        x = x.reshape(-1, self.dim)

        x = self.feed_forward_module(graph, x)

        return x


class GATSepModule(nn.Module):
    def __init__(self, dim, hidden_dim_multiplier, num_heads, dropout, **kwargs):
        super().__init__()

        _check_dim_and_num_heads_consistency(dim, num_heads)
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.input_linear = nn.Linear(in_features=dim, out_features=dim)

        self.attn_linear_u = nn.Linear(in_features=dim, out_features=num_heads)
        self.attn_linear_v = nn.Linear(in_features=dim, out_features=num_heads, bias=False)
        self.attn_act = nn.LeakyReLU(negative_slope=0.2)

        self.feed_forward_module = FeedForwardModule(dim=dim,
                                                     input_dim_multiplier=2,
                                                     hidden_dim_multiplier=hidden_dim_multiplier,
                                                     dropout=dropout)

    def forward(self, graph, x):
        x = self.input_linear(x)

        attn_scores_u = self.attn_linear_u(x)
        attn_scores_v = self.attn_linear_v(x)
        attn_scores = ops.u_add_v(graph, attn_scores_u, attn_scores_v)
        attn_scores = self.attn_act(attn_scores)
        attn_probs = edge_softmax(graph, attn_scores)

        x = x.reshape(-1, self.head_dim, self.num_heads)
        message = ops.u_mul_e_sum(graph, x, attn_probs)
        x = x.reshape(-1, self.dim)
        message = message.reshape(-1, self.dim)
        x = torch.cat([x, message], axis=1)

        x = self.feed_forward_module(graph, x)

        return x


class TransformerAttentionModule(nn.Module):
    def __init__(self, dim, num_heads, dropout, **kwargs):
        super().__init__()

        _check_dim_and_num_heads_consistency(dim, num_heads)
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.attn_query = nn.Linear(in_features=dim, out_features=dim)
        self.attn_key = nn.Linear(in_features=dim, out_features=dim)
        self.attn_value = nn.Linear(in_features=dim, out_features=dim)

        self.output_linear = nn.Linear(in_features=dim, out_features=dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, graph, x):
        queries = self.attn_query(x)
        keys = self.attn_key(x)
        values = self.attn_value(x)

        queries = queries.reshape(-1, self.num_heads, self.head_dim)
        keys = keys.reshape(-1, self.num_heads, self.head_dim)
        values = values.reshape(-1, self.num_heads, self.head_dim)

        attn_scores = ops.u_dot_v(graph, queries, keys) / self.head_dim ** 0.5
        attn_probs = edge_softmax(graph, attn_scores)

        x = ops.u_mul_e_sum(graph, values, attn_probs)
        x = x.reshape(-1, self.dim)

        x = self.output_linear(x)
        x = self.dropout(x)

        return x


class TransformerAttentionSepModule(nn.Module):
    def __init__(self, dim, num_heads, dropout, **kwargs):
        super().__init__()

        _check_dim_and_num_heads_consistency(dim, num_heads)
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.attn_query = nn.Linear(in_features=dim, out_features=dim)
        self.attn_key = nn.Linear(in_features=dim, out_features=dim)
        self.attn_value = nn.Linear(in_features=dim, out_features=dim)

        self.output_linear = nn.Linear(in_features=dim * 2, out_features=dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, graph, x):
        queries = self.attn_query(x)
        keys = self.attn_key(x)
        values = self.attn_value(x)

        queries = queries.reshape(-1, self.num_heads, self.head_dim)
        keys = keys.reshape(-1, self.num_heads, self.head_dim)
        values = values.reshape(-1, self.num_heads, self.head_dim)

        attn_scores = ops.u_dot_v(graph, queries, keys) / self.head_dim ** 0.5
        attn_probs = edge_softmax(graph, attn_scores)

        message = ops.u_mul_e_sum(graph, values, attn_probs)
        message = message.reshape(-1, self.dim)
        x = torch.cat([x, message], axis=1)

        x = self.output_linear(x)
        x = self.dropout(x)

        return x


class PRATModule(nn.Module):
    """PRAT attention module, a faithful DGL port of the reference PyG implementation.

    Matches the official PRAT layer exactly:
      - W_q: bias=False
      - self.a: per-head (1, heads), init 2.0
      - D init: eigenvalues / std / sqrt(d_k)
      - attention dropout
      - init_type='ones' uses softplus(D)
    """
    def __init__(self, dim, hidden_dim_multiplier, num_heads, dropout,
                 num_classes=5, signature_eigenvalues=None,
                 init_type='signature', freeze_metric=False, init_seed=0,
                 **kwargs):
        super().__init__()

        _check_dim_and_num_heads_consistency(dim, num_heads)
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_classes = num_classes
        self.d_k = num_classes
        self.init_type = init_type
        # only read by the 'random' initialization control
        self.init_seed = init_seed

        # Q projection: bias=False (matches official)
        self.W_q = nn.Linear(dim, num_heads * num_classes, bias=False)
        # V projection: bias=True (matches official)
        self.W_v = nn.Linear(dim, dim, bias=True)

        # D matrix: (heads, num_classes)
        self.D = nn.Parameter(torch.zeros(num_heads, num_classes))
        # Self-loop scaling: per-head (1, heads), init 2.0 (matches official)
        self.a = nn.Parameter(torch.full((1, num_heads), 2.0))

        # Attention dropout (matches official)
        self.attn_dropout = nn.Dropout(p=dropout)

        # FeedForward (Platonov backbone — 2-layer MLP with GELU)
        self.feed_forward_module = FeedForwardModule(
            dim=dim, hidden_dim_multiplier=hidden_dim_multiplier, dropout=dropout
        )

        # Xavier init for projections (matches official)
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.xavier_uniform_(self.W_v.weight)
        nn.init.zeros_(self.W_v.bias)

        self._init_D(signature_eigenvalues)
        # PRAT_fixed ablation: freeze the metric D (the diagonal Lambda) at its
        # signature initialization while keeping W_q / W_v / self-loop scale
        # learnable. Matches the Table 5 PRAT_fixed variant.
        if freeze_metric:
            self.D.requires_grad_(False)

    def _init_D(self, eigenvalues):
        """Initialize the diagonal metric.

        Beyond the two variants of the paper ('signature', 'ones'), four
        controls separate the two pieces of information the signature carries,
        its sign pattern and its relative magnitudes:
          abs_pos : |lambda| under the positive-definite constraint
                    (informed magnitudes, no negative directions)
          flip    : -lambda (informed magnitudes, inverted sign pattern)
          sign    : sign(lambda) at the uniform magnitude of 'ones'
                    (sign pattern only, no magnitude information)
          random  : the same number of negative entries as the signature with
                    magnitudes drawn at the signature's scale (any indefinite
                    initialization of matching inertia)
        """
        with torch.no_grad():
            scale = 1.0 / np.sqrt(self.d_k)
            if eigenvalues is not None:
                std = np.std(eigenvalues)
                normalized = eigenvalues if std == 0 else eigenvalues / std

            if self.init_type == 'signature' and eigenvalues is not None:
                values = normalized * scale
            elif self.init_type == 'ones':
                # softplus(D) = scale for every entry
                self.D.data.fill_(float(np.log(np.expm1(scale))))
                return
            elif self.init_type == 'abs_pos' and eigenvalues is not None:
                # same softplus constraint as 'ones', informed magnitudes
                magnitudes = np.abs(normalized) * scale
                values = np.log(np.expm1(np.maximum(magnitudes, 1e-12)))
            elif self.init_type == 'flip' and eigenvalues is not None:
                values = -normalized * scale
            elif self.init_type == 'sign' and eigenvalues is not None:
                values = np.sign(normalized) * scale
            elif self.init_type == 'random' and eigenvalues is not None:
                rng = np.random.default_rng(self.init_seed)
                num_negative = int((normalized < 0).sum())
                signs = np.ones(self.d_k)
                signs[rng.permutation(self.d_k)[:num_negative]] = -1.0
                magnitudes = np.abs(rng.standard_normal(self.d_k))
                target = np.abs(normalized).mean()
                if magnitudes.mean() > 0:
                    magnitudes = magnitudes / magnitudes.mean() * target
                values = signs * magnitudes * scale
            else:
                return

            for h in range(self.num_heads):
                self.D.data[h].copy_(torch.from_numpy(
                    np.asarray(values, dtype=np.float64)
                ).float())

    def forward(self, graph, x):
        N = x.size(0)
        Q = self.W_q(x).reshape(N, self.num_heads, self.d_k)
        V = self.W_v(x).reshape(N, self.num_heads, self.head_dim)

        # Get effective D (softplus for 'ones' init, raw for 'signature')
        D = (torch.nn.functional.softplus(self.D)
             if self.init_type in ('ones', 'abs_pos') else self.D)

        # Pre-compute self-loop mask on edges
        src, dst = graph.edges()
        is_self_loop = (src == dst).unsqueeze(-1).to(x.device)  # (E, 1)

        # Store node data for message passing
        graph.ndata['Q'] = Q

        def edge_score_fn(edges):
            # Neighbor score: (Q_dst - Q_src)^T D (Q_dst - Q_src)
            diff = edges.dst['Q'] - edges.src['Q']  # (E, heads, d_k)
            scores = (D.unsqueeze(0) * diff * diff).sum(dim=-1)  # (E, heads)

            # Self-loop score: a * Q^T D Q
            self_scores = (D.unsqueeze(0) * edges.dst['Q'] * edges.dst['Q']).sum(dim=-1) * self.a
            scores = torch.where(is_self_loop, self_scores, scores)
            return {'score': scores}

        graph.apply_edges(edge_score_fn)

        # Softmax + dropout (matches official: alpha = softmax(scores); alpha = dropout(alpha))
        attn = edge_softmax(graph, graph.edata['score'])  # (E, heads)
        attn = self.attn_dropout(attn)
        attn = attn.unsqueeze(-1)  # (E, heads, 1)

        # Aggregate: weighted sum of V
        x = ops.u_mul_e_sum(graph, V, attn)  # (N, heads, head_dim)
        x = x.reshape(N, self.dim)

        # Clean up graph state
        del graph.ndata['Q']
        if 'score' in graph.edata:
            del graph.edata['score']

        # FeedForward (Platonov backbone)
        x = self.feed_forward_module(graph, x)
        return x
