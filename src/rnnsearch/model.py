import torch.nn as nn
import torch


class Encoder(nn.Module):
    ''' 
    Takes (B, T) batch samples and outputs (B, H_out) (C in the paper)
    '''

    def __init__(self, num_embed, embed_dim=256, hidden_layer=512):
        super().__init__()
        self.embedding = nn.Embedding(num_embed, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_layer, batch_first=True)

    def forward(self, src, src_len):
        src = self.embedding(src)  # (B, T, emb)
        packed = nn.utils.rnn.pack_padded_sequence(
            src, src_len.cpu(), batch_first=True, enforce_sorted=False)  # (real_toekn, emb)
        _, h = self.rnn(packed)  # (Layer, B, H_out)
        return h.squeeze(0)  # (B, H_out)


class Decoder(nn.Module):
    def __init__(self, num_embed, embed_dim=256, hidden_layer=512):
        super().__init__()
        self.emb = nn.Embedding(num_embed, embed_dim, padding_idx=0)
        self.cell = nn.GRUCell(embed_dim + hidden_layer, hidden_layer)
        self.out = nn.Linear(embed_dim + hidden_layer +
                             hidden_layer, num_embed)

    def step(self, y_prev, c, s_prev):
        e = self.emb(y_prev)  # (B, emd)
        s = self.cell(torch.cat((e, c), dim=-1), s_prev)  # (B, h_out)
        logits = self.out(torch.cat((e, s, c), dim=-1))
        return logits, s

    def forward(self, dec_in, c):
        s = c  # S_0 = C
        all_logits = []
        for t in range((dec_in.size(1))):
            # get all y_prevs (B,)
            logits, s = self.step(dec_in[:, t], c, s)
            all_logits.append(logits)
        return torch.stack(all_logits, dim=1)  # (B, T, num_emb)


class RNNEncDec(nn.Module):
    def __init__(self, num_embed, embed_dim=256, hidden_layer=512):
        super().__init__()
        self.enc = Encoder(num_embed, embed_dim, hidden_layer)
        self.dec = Decoder(num_embed, embed_dim, hidden_layer)

    def forward(self, src, src_len, dec_in):
        return self.dec(dec_in, self.enc(src, src_len))
