"""Compact ST-GCN adaptation: self/inward/outward graphs, temporal convolutions.
Original architecture reference: https://github.com/yysijie/st-gcn
This is a small, independently implemented variant, not the original checkpoint layout.
"""
import torch
from torch import nn
from .data import LABELS

# MediaPipe's 33-node body topology (including coarse facial and hand points).
EDGES = [(0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10),
         (11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
         (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
         (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
         (27,29),(28,30),(29,31),(30,32),(27,31),(28,32)]


def adjacency():
    inward = torch.zeros(33, 33)
    for a, b in EDGES:
        inward[a, b] = 1
    matrices = [torch.eye(33), inward, inward.T]
    return torch.stack([a / a.sum(0, keepdim=True).clamp_min(1) for a in matrices])


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.graph = nn.Conv2d(cin, cout * 3, 1)
        self.temporal = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
            nn.BatchNorm2d(cout), nn.Dropout(0.25))
        self.residual = nn.Identity() if cin == cout and stride == 1 else nn.Conv2d(cin, cout, 1, (stride, 1))
        self.importance = nn.Parameter(torch.ones(3, 33, 33))

    def forward(self, x, a):
        z = self.graph(x)
        n, c, t, v = z.shape
        z = torch.einsum('nkctv,kvw->nctw', z.reshape(n, 3, c//3, t, v), a * self.importance)
        return torch.relu(self.temporal(z) + self.residual(x))


class STGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('adjacency', adjacency())
        self.blocks = nn.ModuleList([Block(5, 32), Block(32, 64, 2), Block(64, 64, 2)])
        self.classifier = nn.Linear(64, len(LABELS))

    def forward(self, x):
        for block in self.blocks:
            x = block(x, self.adjacency)
        return self.classifier(x.mean((2, 3)))
