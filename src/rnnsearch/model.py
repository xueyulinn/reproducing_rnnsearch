import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, num_embed, embed_dim, hidden_layer):
        super().__init__()
        self.embedding = nn.Embedding(num_embed, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_layer, batch_first=True)

    def forward(self, x, x_len):
        x = self.embedding(x)  # (B, T, emb)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, x_len.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(x)  # (L, B, H_out)
        return h.squeeze(0)
