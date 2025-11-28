import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

import torch


@dataclass
class TrainConfig:
    out_dir: str = "./artifacts"
    block_size: int = 128
    batch_size: int = 64
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    max_steps: int = 1000
    eval_interval: int = 100
    eval_iters: int = 100
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    data_mode: str = "synth"
    data_file: str = ""
    n_recipes: int = 6000


def get_batch(data: torch.Tensor, cfg: TrainConfig):
    ix = torch.randint(0, data.size(0) - cfg.block_size - 1, (cfg.batch_size,))
    x = torch.stack([data[i : i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + cfg.block_size] for i in ix])
    return x.to(cfg.device), y.to(cfg.device)


@torch.no_grad()
def estimate_loss(model, train: torch.Tensor, val: torch.Tensor, cfg: TrainConfig) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for name, d in [("train", train), ("val", val)]:
        losses = []
        for _ in range(cfg.eval_iters):
            xb, yb = get_batch(d, cfg)
            _, l = model(xb, yb)
            losses.append(float(l.item()))
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def perplexity(loss: float) -> float:
    return float(math.exp(loss))


def save_artifacts(out_dir: Path, cfg: TrainConfig):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")