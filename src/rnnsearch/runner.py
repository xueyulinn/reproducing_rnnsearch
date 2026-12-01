from rnnsearch import data, model, engine
import torch
import torch.nn.functional as F


def get_device():
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    return device


def run(attention=False):
    tr_dataloader, vocab = data.load_data()
    device = get_device()
    rnn_enc_dec = model.RNNEncDec(vocab, attention=True).to(device)
    # print(sum(p.numel() for p in rnn_enc_dec.parameters()))
    epochs = 2
    history = {"tr_loss": [], "tst_loss": []}
    loss_fn = F.cross_entropy
    optimizer = torch.optim.SGD(rnn_enc_dec.parameters(), lr=1e-3)
    for e in range(epochs):
        tr_loss = engine.train(rnn_enc_dec, tr_dataloader,
                               loss_fn, optimizer, device, 0)
        history["tr_loss"].append(tr_loss)
        print(f"epoch {e}, token loss {tr_loss}")


run()
