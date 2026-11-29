from datasets import load_dataset

multi30k = load_dataset("bentrevett/multi30k")
multi30k.save_to_disk("data/multi30k")
wmt14 = load_dataset("wmt/wmt14", "fr-en")
wmt14.save_to_disk("data/wmt14")
