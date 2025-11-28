# Tiny Domain GPT (Cooking)

## Setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

## Train
python -m tiny_domain_gpt.train --train --epochs 3 --out_dir .\artifacts_fast `
  --tokenizer bpe --vocab_size 8000 --n_recipes 6000 --batch_size 128 --block_size 256

## Sample
python -m tiny_domain_gpt.sample --ckpt .\artifacts_fast\tinygpt_final.pt `
  --prompts "Recipe: Weeknight tomato basil pasta" "Definition: Deglazing"
