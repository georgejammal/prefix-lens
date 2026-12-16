from types import SimpleNamespace
import torch, numpy as np
from torch.nn.functional import one_hot
from open_words import score_nouns

torch.manual_seed(83)
e = SimpleNamespace(device="cpu")
N, P, L, D, C = 40, 2, 7, 32, 12
X = torch.randn(N, P, L, D).bfloat16()
labels = torch.randint(0, C, (21, P))
M = torch.rand(C, D)
v, w = score_nouns(e, X, labels.tolist(), np.arange(len(labels)), M)
Y = X.float() - X[: len(labels)].float().mean(0)
a = (Y[: len(labels)] @ M.T).permute(0, 1, 3, 2).reshape(-1, L)
b = one_hot(labels, C).float()
t = (b - b.mean(2, True)).flatten()
K = a.T @ a
coeff = torch.linalg.solve(K + 0.01 * K.diag().mean() * torch.eye(L), a.T @ t)
direct = (Y * coeff[:, None]).sum(2)
assert torch.allclose(v, direct, atol=1e-6)
print("Pooling agrees with direct solution")
