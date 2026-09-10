"""Physiological Graph Neural Network for ELIXIR-P2B.

Self-contained GraphSAGE and GAT layers (no torch_geometric dependency) so the
model is reproducible on CPU-only Python 3.14 environments.

Input : node features (B, N, F), edge_index (2, E), action context (B, A)
Output: node embeddings (B, N, H), global physiological embedding (B, H)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    nn = object


ACTION_DIM = 6


if torch is not None:

    class GraphSAGELayer(nn.Module):
        """Mean-aggregator GraphSAGE layer."""

        def __init__(self, in_dim: int, out_dim: int):
            super().__init__()
            self.lin_self = nn.Linear(in_dim, out_dim)
            self.lin_neigh = nn.Linear(in_dim, out_dim)

        def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
            # x: (B, N, F), adj: (N, N) row-normalized
            neigh = torch.matmul(adj, x)  # (B, N, F) via broadcast over batch
            return self.lin_self(x) + self.lin_neigh(neigh)

    class GATLayer(nn.Module):
        """Single-head-per-slot graph attention layer."""

        def __init__(self, in_dim: int, out_dim: int, heads: int = 2, dropout: float = 0.1):
            super().__init__()
            self.heads = heads
            self.out_dim = out_dim
            self.lin = nn.Linear(in_dim, out_dim * heads)
            self.attn_src = nn.Parameter(torch.zeros(heads, out_dim))
            self.attn_dst = nn.Parameter(torch.zeros(heads, out_dim))
            nn.init.xavier_uniform_(self.attn_src)
            nn.init.xavier_uniform_(self.attn_dst)
            self.dropout = nn.Dropout(dropout)
            self.leaky = nn.LeakyReLU(0.2)

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # x: (B, N, F); mask: (N, N) adjacency (1 where edge exists)
            B, N, _ = x.shape
            h = self.lin(x).view(B, N, self.heads, self.out_dim)  # (B,N,Hd,O)
            src = (h * self.attn_src).sum(-1)  # (B,N,Hd)
            dst = (h * self.attn_dst).sum(-1)  # (B,N,Hd)
            # scores[b, i, j, head] = leaky(src[b,i,head] + dst[b,j,head])
            scores = self.leaky(src.unsqueeze(2) + dst.unsqueeze(1))  # (B,N,N,Hd)
            mask_b = mask.unsqueeze(0).unsqueeze(-1)  # (1,N,N,1)
            scores = scores.masked_fill(mask_b == 0, float("-inf"))
            attn = torch.softmax(scores, dim=2)  # over source j
            attn = self.dropout(attn)
            # aggregate: out[b,i,head] = sum_j attn[b,i,j,head] * h[b,j,head]
            out = torch.einsum("bijh,bjho->biho", attn, h)  # (B,N,Hd,O)
            return out.reshape(B, N, self.heads * self.out_dim)

    class PhysiologicalGNN(nn.Module):
        def __init__(
            self,
            node_feature_dim: int,
            num_nodes: int,
            hidden_dim: int = 64,
            layers: int = 2,
            gnn_type: str = "gat",
            heads: int = 2,
            dropout: float = 0.1,
            action_dim: int = ACTION_DIM,
        ):
            super().__init__()
            self.num_nodes = num_nodes
            self.gnn_type = gnn_type
            self.hidden_dim = hidden_dim
            in_dim = node_feature_dim + action_dim  # action broadcast onto every node

            self.blocks = nn.ModuleList()
            d = in_dim
            for _ in range(layers):
                if gnn_type == "sage":
                    self.blocks.append(GraphSAGELayer(d, hidden_dim))
                    d = hidden_dim
                else:
                    self.blocks.append(GATLayer(d, hidden_dim // heads, heads=heads, dropout=dropout))
                    d = hidden_dim
            self.act = nn.ReLU()
            self.global_proj = nn.Linear(hidden_dim, hidden_dim)

        def forward(
            self,
            node_feats: torch.Tensor,
            adj: torch.Tensor,
            adj_mask: torch.Tensor,
            action_oh: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # node_feats: (B, N, F), adj: (N,N) normalized, adj_mask: (N,N) binary
            B, N, _ = node_feats.shape
            a = action_oh.unsqueeze(1).expand(B, N, action_oh.shape[-1])
            x = torch.cat([node_feats, a], dim=-1)
            for i, block in enumerate(self.blocks):
                if self.gnn_type == "sage":
                    x = block(x, adj)
                else:
                    x = block(x, adj_mask)
                x = self.act(x)
            node_emb = x  # (B, N, H)
            global_emb = self.global_proj(node_emb.mean(dim=1))  # (B, H)
            return node_emb, global_emb

    def build_adjacency(edge_index: np.ndarray, num_nodes: int):
        """Return (adj_norm, adj_mask) tensors from a (2,E) edge index."""
        mask = torch.zeros(num_nodes, num_nodes)
        for s, d in edge_index.T:
            mask[int(d), int(s)] = 1.0  # message from s -> d (row=dst)
        deg = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        adj_norm = mask / deg
        return adj_norm, mask

else:  # pragma: no cover
    PhysiologicalGNN = None

    def build_adjacency(edge_index, num_nodes):
        return None, None
