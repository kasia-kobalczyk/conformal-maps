"""Training objectives.

Map: a soft nearest-neighbour (NCA) loss on cosine distance, with a kernel bandwidth drawn per
anchor, plus lambda times a penalty that keeps within-batch pairwise distances close to those of the
frozen pretrained encoder.

Classifier baseline: a linear sigmoid head on the encoder, trained end to end with binary
cross-entropy.
"""
import torch
from torch import nn


def cosine_distance_matrix(E):
    E = nn.functional.normalize(E, p=2, dim=1)
    return 1 - E @ E.T


class MapLoss(nn.Module):
    def __init__(self, lam):
        super().__init__()
        self.lam = lam

    def forward(self, model, inputs):
        emb = model(inputs["sentence_features"])["sentence_embedding"]
        y = torch.tensor(inputs["labels"], dtype=torch.float32, device=emb.device)
        D = cosine_distance_matrix(emb)

        # NCA with eta ~ LogUniform[0.1, 100], one draw per anchor, so the geometry is trained for a
        # range of kernel scales rather than one. The sum includes the anchor itself.
        eta = torch.pow(10.0, torch.rand(D.shape[0]) * 3 - 1).to(emb.device)[:, None]
        K = torch.exp(-eta * D)
        same = (y[:, None] == y[None, :]).float()
        p_same = (K * same).sum(1) / (K.sum(1) + 1e-16)
        nca = -torch.log(p_same + 1e-16).mean()

        # Distance-preservation penalty against the pretrained encoder, over all pairs in the batch.
        D0 = cosine_distance_matrix(inputs["original_embeddings"])
        penalty = (D - D0).pow(2).mean()
        return nca + self.lam * penalty


class PredictionHead(nn.Module):
    """Linear head with a sigmoid on top of the sentence embedding."""

    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())

    def forward(self, features):
        features["sentence_embedding"] = self.linear(features["sentence_embedding"]).squeeze(-1)
        return features


class BCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, model, inputs):
        p = model(inputs["sentence_features"])["sentence_embedding"].float()
        y = torch.as_tensor(inputs["labels"], dtype=torch.float32, device=p.device).reshape_as(p)
        return self.bce(p, y)
