"""Local positive-only pretraining using the existing compact two-context encoder."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import signature
from .model import Ranker, image_input
from .train import atomic_torch, seed


class InventoryRepresentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = Ranker(0).encoder
        self.terrain = nn.Sequential(nn.Conv2d(6,12,3,padding=1),nn.GroupNorm(3,12),nn.SiLU(),
                                     nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(48,24))

    @staticmethod
    def prepare_terrain(x):
        raw = x[:,:2]
        relative = (raw-raw[:,:,5:6,5:6]).clamp(-60,60)/20
        flow = torch.log1p(x[:,2:4].clamp_min(0))/10
        return torch.cat([relative,flow,x[:,4:]],dim=1)

    def forward(self, images, terrain):
        n = len(images)
        a,b = self.image(image_input(images).reshape(n*2,3,96,96)).reshape(n,2,24).unbind(dim=1)
        c = self.terrain(self.prepare_terrain(terrain))
        return a,b,c


def train_inventory(images, terrain, ids, path, corpus_sha, epochs=8):
    """Match two image views and terrain from each structure; no class negatives."""
    if len(ids)<8 or len(set(ids))!=len(ids) or len(images)!=len(ids) or len(terrain)!=len(ids):
        raise ValueError("Need at least eight distinct, aligned positive assets")
    torch.set_num_threads(2)
    seed(209)
    model = InventoryRepresentation()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    contract = signature({"corpus":corpus_sha,"ids":list(ids),"architecture":"inventory_transfer_v1","seed":209})
    path = Path(path)
    history = []
    if path.is_file():
        checkpoint = torch.load(path,map_location="cpu",weights_only=True)
        if checkpoint["contract"]!=contract:
            raise ValueError("Checkpoint training population changed; use a different path")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["loss"]
    x = torch.tensor(np.asarray(images))
    z = torch.tensor(np.asarray(terrain),dtype=torch.float32)
    for epoch in range(len(history),epochs):
        model.train()
        shuffled = np.random.default_rng(209+epoch).permutation(len(x))
        losses = []
        for indices in np.array_split(shuffled,max(1,len(shuffled)//8)):
            a,b,c = [F.normalize(e,dim=1) for e in model(x[indices],z[indices])]
            target = torch.arange(len(a))
            def alignment(l,r):
                pair = l @ r.T / .15
                return (F.cross_entropy(pair,target)+F.cross_entropy(pair.T,target))/2
            loss = (alignment(a,b)+alignment(a,c)+alignment(b,c))/3
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        atomic_torch(path,{"contract":contract,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                           "loss":history,"positive_assets":list(ids)})
    return model.eval(),history


@torch.inference_mode()
def encode(model, images, terrain):
    x = torch.tensor(np.asarray(images))
    z = torch.tensor(np.asarray(terrain),dtype=torch.float32)
    result=[]
    for i in range(0,len(x),16):
        a,b,c=model(x[i:i+16],z[i:i+16])
        result.append(torch.cat([a,b,c],dim=1).numpy())
    return np.concatenate(result)
