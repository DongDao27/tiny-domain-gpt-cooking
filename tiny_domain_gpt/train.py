import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from .data import synthesize_cooking_corpus
from .tokenizer import ByteTokenizer
from .tokenizer_bpe import BPETokenizer
from .model import TinyGPT
from .utils import TrainConfig, get_batch, estimate_loss, perplexity, save_artifacts


def maybe_quick(cfg: TrainConfig, quick: bool) -> TrainConfig:
    if not quick:
        return cfg
    # Vì sao: demo nhanh để kiểm tra pipeline
    cfg.n_recipes = min(1500, cfg.n_recipes)
    cfg.n_layer = 2
    cfg.n_head = 2
    cfg.n_embd = 128
    cfg.batch_size = 32
    cfg.max_steps = 200
    cfg.eval_interval = 50
    cfg.eval_iters = 50
    return cfg


def _build_text_and_tokenizer(cfg: TrainConfig, tokenizer_kind: str, vocab_size: int, out_dir: Path):
    # Vì sao: cho phép chọn byte (đơn giản) hoặc BPE (mượt TV hơn)
    if cfg.data_mode == "file" and cfg.data_file:
        raw_text = Path(cfg.data_file).read_text(encoding="utf-8")
    else:
        raw_text = synthesize_cooking_corpus(n_recipes=cfg.n_recipes, seed=cfg.seed)

    if tokenizer_kind == "bpe":
        tok = BPETokenizer.train_from_text(raw_text, vocab_size=vocab_size, lowercase=False)
        (out_dir / "tokenizer.json").write_text(tok.tokenizer.to_str(), encoding="utf-8")
        ids = tok.encode(raw_text)
        data = torch.tensor(ids, dtype=torch.long)
    else:
        tok = ByteTokenizer()
        (out_dir / "tokenizer.json").write_text(
            json.dumps({"type": "byte", "vocab_size": 256}, indent=2), encoding="utf-8"
        )
        data = torch.tensor(tok.encode(raw_text), dtype=torch.long)

    return raw_text, tok, data


def _compute_steps_per_epoch(train_data: torch.Tensor, cfg: TrainConfig) -> int:
    usable = max(int(train_data.size(0)) - cfg.block_size - 1, 0)
    steps = max(usable // cfg.batch_size, 1)
    return steps


def train_epochs(
    cfg: TrainConfig,
    epochs: int,
    tokenizer_kind: str,
    vocab_size: int,
    log_interval: int,
):
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, tok, data = _build_text_and_tokenizer(cfg, tokenizer_kind, vocab_size, out_dir)

    n = int(len(data) * 0.9)
    train_data, val_data = data[:n], data[n:]

    model = TinyGPT(
        vocab_size=tok.vocab_size,
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
    ).to(cfg.device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    save_artifacts(out_dir, cfg)

    steps_per_epoch = _compute_steps_per_epoch(train_data, cfg)
    logs = []
    global_step = 0

    print(
        f"==> epochs={epochs} | steps/epoch≈{steps_per_epoch} | tokenizer={tokenizer_kind} "
        f"| vocab_size={tok.vocab_size} | device={cfg.device}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        for step in range(1, steps_per_epoch + 1):
            xb, yb = get_batch(train_data, cfg)
            _, loss = model(xb, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            global_step += 1

            # === LOG GIỮA EPOCH ===
            if log_interval and (global_step % log_interval == 0):
                print(f"[epoch {epoch:02d} | step {global_step:06d}] loss {loss.item():.3f}")

        # Đánh giá cuối epoch
        evals = estimate_loss(model, train_data, val_data, cfg)
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "steps_per_epoch": steps_per_epoch,
            "train_loss": evals["train"],
            "val_loss": evals["val"],
            "train_ppl": perplexity(evals["train"]),
            "val_ppl": perplexity(evals["val"]),
        }
        logs.append(row)
        print(
            f"[epoch {epoch:02d} | step {global_step:06d}] "
            f"train {row['train_loss']:.3f} (ppl {row['train_ppl']:.1f}) | "
            f"val {row['val_loss']:.3f} (ppl {row['val_ppl']:.1f})"
        )

        # checkpoint mỗi epoch
        torch.save(
            {"model": model.state_dict(), "cfg": {**dict(cfg.__dict__), "tokenizer": tokenizer_kind, "vocab_size": tok.vocab_size}},
            out_dir / f"checkpoint_epoch{epoch}.pt",
        )

    # Lưu cuối cùng
    torch.save(
        {"model": model.state_dict(), "cfg": {**dict(cfg.__dict__), "tokenizer": tokenizer_kind, "vocab_size": tok.vocab_size}},
        out_dir / "tinygpt_final.pt",
    )

    # CSV log
    import csv

    with (out_dir / "training_log.csv").open("w", newline="") as f:
        fields = ["epoch", "global_step", "steps_per_epoch", "train_loss", "val_loss", "train_ppl", "val_ppl"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in logs:
            w.writerow(r)

    if logs:
        print("\n=== Quantitative Results (last epoch) ===")
        print(json.dumps(logs[-1], indent=2))
        print(f"Artifacts: {out_dir.resolve()}")


def train_steps(
    cfg: TrainConfig,
    max_steps: int,
    tokenizer_kind: str,
    vocab_size: int,
    log_interval: int,
):
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, tok, data = _build_text_and_tokenizer(cfg, tokenizer_kind, vocab_size, out_dir)

    n = int(len(data) * 0.9)
    train_data, val_data = data[:n], data[n:]

    model = TinyGPT(
        vocab_size=tok.vocab_size,
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
    ).to(cfg.device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    save_artifacts(out_dir, cfg)

    logs = []

    print(
        f"==> max_steps={max_steps} | tokenizer={tokenizer_kind} "
        f"| vocab_size={tok.vocab_size} | device={cfg.device}"
    )

    for step in range(1, max_steps + 1):
        xb, yb = get_batch(train_data, cfg)
        _, loss = model(xb, yb)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        # === LOG GIỮA QUÁ TRÌNH ===
        if log_interval and (step % log_interval == 0):
            print(f"[step {step:06d}] loss {loss.item():.3f}")

        if step % cfg.eval_interval == 0 or step == 1:
            evals = estimate_loss(model, train_data, val_data, cfg)
            row = {
                "epoch": None,
                "global_step": step,
                "steps_per_epoch": None,
                "train_loss": evals["train"],
                "val_loss": evals["val"],
                "train_ppl": perplexity(evals["train"]),
                "val_ppl": perplexity(evals["val"]),
            }
            logs.append(row)
            print(
                f"[step {step:06d}] train {row['train_loss']:.3f} (ppl {row['train_ppl']:.1f}) | "
                f"val {row['val_loss']:.3f} (ppl {row['val_ppl']:.1f})"
            )
            torch.save(
                {"model": model.state_dict(), "cfg": {**dict(cfg.__dict__), "tokenizer": tokenizer_kind, "vocab_size": tok.vocab_size}},
                out_dir / f"checkpoint_step{step}.pt",
            )

    torch.save(
        {"model": model.state_dict(), "cfg": {**dict(cfg.__dict__), "tokenizer": tokenizer_kind, "vocab_size": tok.vocab_size}},
        out_dir / "tinygpt_final.pt",
    )

    # CSV
    import csv

    with (out_dir / "training_log.csv").open("w", newline="") as f:
        fields = ["epoch", "global_step", "steps_per_epoch", "train_loss", "val_loss", "train_ppl", "val_ppl"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in logs:
            w.writerow(r)

    if logs:
        print("\n=== Quantitative Results (last eval) ===")
        print(json.dumps(logs[-1], indent=2))
        print(f"Artifacts: {out_dir.resolve()}")


def build_argparser():
    ap = argparse.ArgumentParser(description="Tiny Domain GPT (Cooking)")
    ap.add_argument("--out_dir", type=str, default="./artifacts")
    ap.add_argument("--data_mode", type=str, choices=["synth", "file"], default="synth")
    ap.add_argument("--data_file", type=str, default="")
    ap.add_argument("--n_recipes", type=int, default=6000)
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=None, help="Số epoch (ví dụ 3..10). Nếu set, bỏ qua --max_steps.")
    ap.add_argument("--eval_interval", type=int, default=100)
    ap.add_argument("--eval_iters", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tokenizer", type=str, choices=["byte", "bpe"], default="bpe")
    ap.add_argument("--vocab_size", type=int, default=8000, help="Chỉ dùng cho BPE.")
    ap.add_argument("--log_interval", type=int, default=200, help="In loss mỗi N bước trong khi train")
    # sampling args (giữ cho tương thích)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument(
        "--prompts",
        type=str,
        nargs="*",
        default=[
            "Recipe: Quick weeknight",
            "How to braise beef",
            "Definition: Emulsion",
            "Q: How to salt eggplant",
            "Guide: Mise en place",
        ],
    )
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=200)
    ap.add_argument("--top_p", type=float, default=0.95)
    return ap


def main():
    ap = build_argparser()
    args = ap.parse_args()

    cfg = TrainConfig(
        out_dir=args.out_dir,
        data_mode=args.data_mode,
        data_file=args.data_file,
        n_recipes=args.n_recipes,
        block_size=args.block_size,
        batch_size=args.batch_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        device=args.device,
        seed=args.seed,
    )
    cfg = maybe_quick(cfg, args.quick)

    if args.train:
        if args.epochs is not None:
            if args.epochs < 1:
                raise ValueError("--epochs phải >= 1")
            train_epochs(
                cfg=cfg,
                epochs=args.epochs,
                tokenizer_kind=args.tokenizer,
                vocab_size=args.vocab_size,
                log_interval=args.log_interval,
            )
        else:
            train_steps(
                cfg=cfg,
                max_steps=cfg.max_steps,
                tokenizer_kind=args.tokenizer,
                vocab_size=args.vocab_size,
                log_interval=args.log_interval,
            )
    else:
        print("Use --train với --epochs (3..10) hoặc --max_steps. Thêm --log_interval để in loss giữa chừng.")


if __name__ == "__main__":
    main()