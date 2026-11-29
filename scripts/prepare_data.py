from datasets import load_dataset, load_from_disk
from pathlib import Path
import sentencepiece as spm

DATA_PATH = Path().resolve() / "data"
DATA_PATH.mkdir(exist_ok=True)


# download data
# multi30k = load_dataset("bentrevett/multi30k")
# multi30k.save_to_disk(DATA_PATH / "multi30k")
# wmt14 = load_dataset("wmt/wmt14", "fr-en")
# wmt14.save_to_disk(DATA_PATH / "wmt14")


ds = load_from_disk(DATA_PATH / "multi30k")

TOKENIZER_PATH = DATA_PATH / "multi30k" / "tokenizer"
TOKENIZER_PATH.mkdir(parents=True, exist_ok=True)

# prepare for tokenizer
for lang in ["en", "de"]:
    with open(TOKENIZER_PATH / f"train.{lang}", "w", encoding="utf-8") as f:
        for ex in ds["train"]:
            f.write(ex[lang].strip() + "\n")

# train tokenizer
spm.SentencePieceTrainer.train(
    input=[TOKENIZER_PATH / "train.en", TOKENIZER_PATH / "train.de"],
    model_prefix=TOKENIZER_PATH / "bpe",
    vocab_size=8000,
    model_type="bpe",
    pad_id=0, bos_id=1, eos_id=2, unk_id=3,
)
