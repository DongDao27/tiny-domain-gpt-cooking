# tiny_domain_gpt/data.py
import random
import textwrap
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset

from .tokenizer import ByteTokenizer


class SequenceDataset(Dataset):
    """Overlapping windows for next-token prediction."""
    def __init__(self, data: torch.Tensor, block_size: int):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return self.data.size(0) - self.block_size

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + 1 + self.block_size]
        return x, y


def synthesize_cooking_corpus(n_recipes: int = 6000, seed: int = 42) -> str:
    """Richer corpus: titles + ingredients + steps + Q/A + definitions + guides."""
    rng = random.Random(seed)
    cuisines = [
        "Italian","Vietnamese","Mexican","Indian","Japanese","French","Greek",
        "Thai","Moroccan","Spanish","Turkish","Ethiopian","Korean","American","Chinese"
    ]
    mains = ["chicken","tofu","beef","pork","shrimp","salmon","eggplant","mushroom","lentil","chickpea"]
    carbs = ["pasta","rice","noodles","bread","couscous","quinoa","tortilla","polenta","risotto","udon"]
    vegs = ["tomato","onion","garlic","bell pepper","spinach","carrot","broccoli","zucchini","basil","cilantro"]
    spices = ["cumin","chili","turmeric","paprika","oregano","rosemary","thyme","black pepper","salt","ginger"]
    methods = ["saute","braise","roast","grill","steam","stir-fry","poach","pressure-cook","slow-cook","air-fry","bake","sear"]
    notes = [
        "Serve warm.","Garnish with herbs.","Adjust salt to taste.","Rest 5 minutes before slicing.",
        "Add lemon juice at the end.","Top with toasted seeds.","Use low-sodium stock.",
        "For heat, add more chili.","Finish with butter.","Let it simmer gently."
    ]
    tips = [
        "Tip: Bloom spices in oil for deeper flavor.",
        "Tip: Salt proteins early for better texture.",
        "Tip: Reserve pasta water for emulsifying sauces.",
        "Tip: Cut vegetables uniformly for even cooking.",
        "Tip: Toast spices before grinding.",
        "Tip: Deglaze with wine to capture fond.",
        "Tip: Rest meat to retain juices.",
        "Tip: Use a thermometer for accuracy.",
        "Tip: Balance acidity with sweetness.",
        "Tip: Taste often and adjust."
    ]
    guides = [
        "Guide: Mise en place means prepping all ingredients before cooking.",
        "Guide: Searing drives Maillard reactions for complexity.",
        "Guide: Simmering keeps small bubbles below boiling.",
        "Guide: Braising sear-then-simmers tough cuts to tenderness.",
        "Guide: Deglazing dissolves browned fond into sauce.",
        "Guide: Emulsions are stable mixtures like vinaigrettes."
    ]

    lines = []
    for i in range(n_recipes):
        cuisine = rng.choice(cuisines)
        main = rng.choice(mains)
        carb = rng.choice(carbs)
        veg_list = rng.sample(vegs, k=rng.randint(3, 6))
        spice_list = rng.sample(spices, k=rng.randint(3, 5))
        method = rng.choice(methods)
        note = rng.choice(notes)
        tip = rng.choice(tips)
        guide = rng.choice(guides)

        title = f"{cuisine} {main} with {carb} and {veg_list[0]}"
        ingredients = ", ".join([main, carb] + veg_list + spice_list + ["olive oil", "water"])
        steps = [
            f"Prep: dice {', '.join(veg_list)}.",
            f"Heat pan, add olive oil, {method} {main} until lightly browned.",
            "Add aromatics and spices; cook until fragrant.",
            f"Stir in {carb} and water or stock; simmer until tender.",
            "Season and adjust; stir occasionally to avoid sticking.",
            note
        ]

        rec = textwrap.dedent(f"""
        ### Recipe: {title}
        Cuisine: {cuisine}
        Ingredients: {ingredients}
        Method: {method}
        Steps:
        - {steps[0]}
        - {steps[1]}
        - {steps[2]}
        - {steps[3]}
        - {steps[4]}
        - {steps[5]}
        {tip}
        {guide}
        """).strip()
        lines.append(rec)

        if i % 7 == 0:
            lines.append(f"Q: How to prevent {carb} from clumping?\nA: Stir well and thin sauce with reserved cooking water.")
        if i % 13 == 0:
            lines.append("Definition: Umami — savory taste, boosted by mushrooms, tomatoes, fermented sauces.")

    return "\n\n".join(lines)


def load_tokenized_data(text: str) -> torch.Tensor:
    tok = ByteTokenizer()
    return torch.tensor(tok.encode(text), dtype=torch.long)
