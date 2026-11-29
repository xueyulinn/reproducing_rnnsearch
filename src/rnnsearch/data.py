import sentencepiece as spm
from datasets import load_from_disk
from pathlib import Path
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch

DATA_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "multi30k"
TOKENIZER_PATH = DATA_PATH / "tokenizer"
PAD = 0
BOS, EOS = 1, 2

ds = load_from_disk(DATA_PATH)

sp = spm.SentencePieceProcessor(model_file=f"{TOKENIZER_PATH}/bpe.model")


def collate(batch):
    ''' 
    provide padding for batch samples
    outputs tensor shape (B, T) T is the length of the longest sequence
    '''
    src_len = torch.tensor([len(x) for x in batch])
    src = [torch.tensor([BOS] + sp.encode(x["en"]) + [EOS]) for x in batch]
    tar = [torch.tensor([BOS] + sp.encode(x["de"]) + [EOS]) for x in batch]
    return pad_sequence(src, batch_first=True, padding_value=PAD), src_len, pad_sequence(tar, batch_first=True,
                                                                                         padding_value=PAD)


def load_data(batch_size=80):
    return DataLoader(ds["train"], batch_size=batch_size, collate_fn=collate), sp.get_piece_size()
