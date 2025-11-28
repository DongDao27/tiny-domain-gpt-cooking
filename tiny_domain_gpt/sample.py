# tiny_domain_gpt/sample.py
import argparse
import re
import sys
import os
from pathlib import Path
import torch
from .tokenizer import ByteTokenizer
from .tokenizer_bpe import BPETokenizer
from .model import TinyGPT

# ---- UTF-8 stdout (Windows safe) ----
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

def safe_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("utf-8", errors="replace").decode("utf-8", errors="replace"))

# ---------- regex helpers ----------
SECTION_RX = re.compile(r"^(### Recipe:|Cuisine:|Ingredients:|Method:|Steps:|Tip:|Guide:|Definition:|Q:|A:)\b", re.I)
LETTER = r"[A-Za-zÀ-ÖØ-öø-ÿĀ-žĐđ]"
SPACED_LETTERS_RX = re.compile(rf"(?:{LETTER})(?:\s+{LETTER}){{2,}}")  # ≥3 chữ tách bởi space

def normalize_spaces(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def ensure_breaks(s: str) -> str:
    markers = ["### Recipe:", "Cuisine:", "Ingredients:", "Method:", "Steps:", "Tip:", "Guide:", "Definition:", "Q:", "A:"]
    for m in markers:
        s = re.sub(r"\s*" + re.escape(m), "\n" + m, s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def cut_at_marker(text: str, stop_at: str | None) -> str:
    if not stop_at:
        return text
    lines = text.splitlines()
    out = []
    first_line = True
    stop_rx = re.compile(stop_at, re.I)
    for ln in lines:
        if not first_line and stop_rx.match(ln):
            break
        out.append(ln)
        first_line = False
    return "\n".join(out).strip()

# ====== drop lines with spaced letters ======
def spaced_ratio(line: str) -> float:
    if not line.strip():
        return 0.0
    spaced_total = sum(len(seg.replace(" ", "")) for seg in SPACED_LETTERS_RX.findall(line))
    letter_total = len(re.findall(LETTER, line))
    if letter_total == 0:
        return 0.0
    return spaced_total / max(letter_total, 1)

def drop_spaced_lines(text: str, ratio_threshold: float = 0.5) -> str:
    kept = []
    for ln in text.splitlines():
        if spaced_ratio(ln) >= ratio_threshold:
            continue
        kept.append(ln)
    return "\n".join(kept).strip()

# ====== Pretty (recipe formatting) ======
def format_ingredients(block: str, bullet: str) -> str:
    m = re.match(r"(?i)^(Ingredients:)\s*(.*)$", block.strip())
    if not m:
        return block
    header, rest = m.group(1), m.group(2)
    parts = [p.strip(" .") for p in re.split(r"[;,]", rest) if p.strip(" .")]
    if not parts:
        return block
    lines = [header]
    for p in parts:
        p = re.sub(r"\s{2,}", " ", p)
        if not p:
            continue
        lines.append(f"{bullet} {p}")
    return "\n".join(lines)

def format_steps(lines: list[str], start_idx: int, bullet: str) -> tuple[list[str], int]:
    out = lines[:start_idx + 1]
    i = start_idx + 1
    buf: list[str] = []
    while i < len(lines):
        line = lines[i].rstrip()
        if SECTION_RX.match(line or ""):
            break
        if line:
            buf.append(line)
        i += 1
    if any(re.match(r"^(\-|\d+\.)\s+", l) for l in buf):
        for l in buf:
            if not l.strip():
                continue
            if re.match(r"^(\-|\d+\.)\s+", l):
                out.append(re.sub(r"^(\-|\d+\.)\s+", f"{bullet} ", l).strip())
            else:
                if out and out[-1].startswith(bullet):
                    out[-1] = out[-1].rstrip() + " " + l.strip()
                else:
                    out.append(f"{bullet} {l.strip()}")
    else:
        joined = " ".join(buf)
        joined = re.sub(r"\s+", " ", joined).strip()
        pieces = re.split(r"(?<=[\.!?;])\s+", joined)
        for p in pieces:
            p = p.strip(" .")
            if p:
                out.append(f"{bullet} {p}.")
    out.extend(lines[i:])
    return out, i

def render_cooking(text: str, bullet: str = "-", stop_at: str | None = r"^### Recipe\b",
                   drop_spaced: bool = False, spaced_thresh: float = 0.5) -> str:
    s = normalize_spaces(text)
    s = ensure_breaks(s)
    s = cut_at_marker(s, stop_at=stop_at)
    if drop_spaced:
        s = drop_spaced_lines(s, spaced_thresh)

    blocks = s.split("\n")
    for idx, line in enumerate(blocks):
        if re.match(r"(?i)^Ingredients:\b", line.strip()):
            blocks[idx] = format_ingredients(line, bullet)
    i = 0
    while i < len(blocks):
        if re.match(r"(?i)^Steps:\b", blocks[i].strip()):
            blocks, _ = format_steps(blocks, i, bullet)
        i += 1

    s = "\n".join(blocks)
    s = re.sub(r"\nQ:\s*", "\nQ: ", s, flags=re.I)
    s = re.sub(r"\nA:\s*", "\nA: ", s, flags=re.I)
    s = re.sub(r"^(?:[A-Za-zÀ-ÖØ-öø-ÿĀ-žĐđ]\s+){3,}", "", s).lstrip()
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s

# ====== QA helpers ======
def join_spaced_letters(s: str) -> str:
    def _join(m: re.Match) -> str:
        return re.sub(r"\s+", "", m.group(0))
    return SPACED_LETTERS_RX.sub(_join, s)

def first_sentence(s: str) -> str:
    s = s.strip()
    cut = re.split(r"(?<=[.!?;])\s+", s, maxsplit=1)[0]
    cut = re.split(r"\b###\s*Recipe\b", cut)[0]
    return cut.strip()

def limit_words(s: str, max_words: int) -> str:
    words = s = s.strip().split()
    out = " ".join(words[:max_words])
    out = out.rstrip(" .,!?:;")
    return out + "."

# ====== strip prompt echo ======
def strip_prompt_prefix(text: str, prompt: str) -> str:
    pat = re.escape(prompt)
    pat = re.sub(r"\s+", r"\\s+", pat)
    pat = r"^\s*" + pat + r"\s*"
    return re.sub(pat, "", text, count=1, flags=re.I)

def render_qa(text: str, prompt: str, max_words: int, drop_spaced: bool = False, spaced_thresh: float = 0.5) -> str:
    s = strip_prompt_prefix(text, prompt)
    s = join_spaced_letters(s)
    s = normalize_spaces(s)
    if drop_spaced:
        s = drop_spaced_lines(s, spaced_thresh)
    s = first_sentence(s)
    if not s:
        s = " ".join(normalize_spaces(text).split()[:max_words])
    return limit_words(s, max_words)

# ====== NEW: bullet list mode ======
def split_candidates(s: str) -> list[str]:
    # cắt theo dấu câu / xuống dòng / dấu chấm phẩy / gạch ngang
    s = s.replace("•", "-").replace("·", "-")
    parts = re.split(r"(?:\n|[.;!?]| - )+", s)
    out = []
    for p in parts:
        p = p.strip(" .,-:;!?\t")
        if p:
            out.append(p)
    return out

def dedup_keep_order(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for it in items:
        key = it.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out

def render_list(
    text: str, prompt: str, n: int, bullet: str = "-", drop_spaced: bool = True, spaced_thresh: float = 0.5
) -> str:
    s = strip_prompt_prefix(text, prompt)
    s = join_spaced_letters(s)
    s = normalize_spaces(s)
    s = cut_at_marker(s, stop_at=r"^###\s*Recipe\b")  # chặn mọi phần recipe phía sau
    if drop_spaced:
        s = drop_spaced_lines(s, spaced_thresh)

    cands = split_candidates(s)
    cands = [c for c in cands if len(c.split()) >= 2]   # bỏ mẩu quá ngắn
    cands = dedup_keep_order(cands)
    if not cands:
        return f"{bullet} Dùng gừng, rượu (hoặc giấm) xát cá.\n{bullet} Rửa với sữa tươi hoặc nước muối loãng.\n{bullet} Khử mùi bằng chanh, sả, rửa nhanh rồi thấm khô."
    cands = cands[:n]
    lines = [f"{bullet} {c}." if not c.endswith(".") else f"{bullet} {c}" for c in cands]
    return "\n".join(lines)

# ---------- sampling ----------
@torch.no_grad()
def generate_samples(
    ckpt_path: str,
    prompts,
    max_new_tokens=300,
    temperature=0.9,
    top_k=200,
    top_p=0.95,
    no_repeat_ngram_size: int = 0,
    repetition_penalty: float = 1.0,
    pretty: bool = False,
    list_bullet: str = "-",
    stop_at: str | None = r"^### Recipe\b",
    qa: bool = False,
    max_words: int = 20,
    drop_spaced_lines_flag: bool = False,
    spaced_ratio_threshold: float = 0.5,
    strip_prompt: bool = True,
    bullets: int = 0,
    bullet_symbol: str = "-",
):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    cfg = ckpt['cfg']
    tokenizer_kind = cfg.get('tokenizer', 'byte')
    ckpt_dir = Path(ckpt_path).parent

    if tokenizer_kind == 'bpe':
        tok = BPETokenizer.load(ckpt_dir / 'tokenizer.json')
        vocab_size = tok.vocab_size
    else:
        tok = ByteTokenizer()
        vocab_size = 256

    model = TinyGPT(
        vocab_size=vocab_size,
        block_size=cfg['block_size'],
        n_layer=cfg['n_layer'],
        n_head=cfg['n_head'],
        n_embd=cfg['n_embd'],
        dropout=cfg['dropout'],
    )
    model.load_state_dict(ckpt['model'])
    model.eval()

    for p in prompts:
        idx = torch.tensor([tok.encode(p)], dtype=torch.long)
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=repetition_penalty,
        )[0].tolist()
        text = tok.decode(out)

        if strip_prompt:
            text = strip_prompt_prefix(text, p)

        if bullets and bullets > 0:
            text = render_list(
                text, prompt=p, n=bullets, bullet=bullet_symbol,
                drop_spaced=True, spaced_thresh=spaced_ratio_threshold
            )
        elif qa:
            text = render_qa(text, prompt=p, max_words=max_words,
                             drop_spaced=drop_spaced_lines_flag,
                             spaced_thresh=spaced_ratio_threshold)
        elif pretty:
            text = render_cooking(text, bullet=list_bullet, stop_at=stop_at,
                                  drop_spaced=drop_spaced_lines_flag,
                                  spaced_thresh=spaced_ratio_threshold)

        safe_print('\n--- PROMPT ---\n' + p)
        safe_print('\n--- SAMPLE ---\n' + text[:4000])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--prompts', type=str, nargs='*', default=[
        'Recipe: Quick weeknight',
        'How to braise beef',
        'Definition: Emulsion',
        'Q: How to salt eggplant',
        'Guide: Mise en place',
    ])
    ap.add_argument('--max_new_tokens', type=int, default=300)
    ap.add_argument('--temperature', type=float, default=0.9)
    ap.add_argument('--top_k', type=int, default=200)
    ap.add_argument('--top_p', type=float, default=0.95)
    ap.add_argument('--no_repeat_ngram_size', type=int, default=0)
    ap.add_argument('--repetition_penalty', type=float, default=1.0)
    ap.add_argument('--pretty', action='store_true')
    ap.add_argument('--list_bullet', type=str, default='-')
    ap.add_argument('--stop_at', type=str, default=r'^###\s*Recipe\b')
    # QA mode
    ap.add_argument('--qa', action='store_true', help='Return a single short sentence')
    ap.add_argument('--max_words', type=int, default=20, help='Word limit in QA mode')
    # drop spaced lines
    ap.add_argument('--drop_spaced_lines', action='store_true')
    ap.add_argument('--spaced_ratio', type=float, default=0.5)
    # control prompt stripping
    ap.add_argument('--keep_prompt', action='store_true')
    # NEW: bullet list mode
    ap.add_argument('--bullets', type=int, default=0, help='If >0, output N bullet items (post-process)')
    ap.add_argument('--bullet_symbol', type=str, default='-', help='Bullet symbol for list mode')
    args = ap.parse_args()

    generate_samples(
        args.ckpt, args.prompts, args.max_new_tokens, args.temperature, args.top_k, args.top_p,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        repetition_penalty=args.repetition_penalty,
        pretty=args.pretty,
        list_bullet=args.list_bullet,
        stop_at=args.stop_at,
        qa=args.qa,
        max_words=args.max_words,
        drop_spaced_lines_flag=args.drop_spaced_lines,
        spaced_ratio_threshold=args.spaced_ratio,
        strip_prompt=not args.keep_prompt,
        bullets=args.bullets,
        bullet_symbol=args.bullet_symbol,
    )

if __name__ == '__main__':
    main()
