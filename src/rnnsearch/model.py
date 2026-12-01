import torch.nn as nn
import torch


class Encoder(nn.Module):
    ''' 
    Takes (B, T) batch samples and outputs (B, H_out) (C in the paper)
    '''

    def __init__(self, num_embed, embed_dim=256, hidden_layer=512, attention=False):
        super().__init__()
        self.attention = attention
        self.embedding = nn.Embedding(num_embed, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_layer,
                          batch_first=True, bidirectional=self.attention)

    def forward(self, src, src_len):
        '''
        For attention returns hiddens at each step
        returns final hidden at last step otherwise
        '''
        src = self.embedding(src)  # (B, T, emb)
        packed = nn.utils.rnn.pack_padded_sequence(
            src, src_len.cpu(), batch_first=True, enforce_sorted=False)  # (real_toekn, emb)
        out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=src.size(1))
        return out if self.attention else h.squeeze(0)  # (B, H_out)


class Decoder(nn.Module):
    def __init__(self, num_embed, embed_dim=256, hidden_layer=512, attention=False):
        super().__init__()
        self.attention = attention
        self.ctx_dim = 2 * hidden_layer if attention else hidden_layer
        self.emb = nn.Embedding(num_embed, embed_dim, padding_idx=0)
        self.cell = nn.GRUCell(embed_dim + self.ctx_dim, hidden_layer)
        self.out = nn.Linear(embed_dim + hidden_layer +
                             self.ctx_dim, num_embed)
        self.alignment = Alignment() if self.attention else None
        self.downsample = nn.Sequential(
            nn.Linear(hidden_layer, hidden_layer),
            nn.Tanh()
        ) if self.attention else None
        self.hidden = hidden_layer

    def step(self, y_prev, c, s_prev):
        '''
        Produces probability distribution for y_t
        '''
        e = self.emb(y_prev)  # (B, emd)
        # s_t
        s = self.cell(torch.cat((e, c), dim=-1), s_prev)  # (B, h_out)
        # y_t = g(y_prev, s_t, c)
        logits = self.out(torch.cat((e, s, c), dim=-1))
        return logits, s

    def forward(self, dec_in, c, mask=None):
        '''
        params: c (B, T, H_out) for attention and (B, H_out) for non-attention 
        '''

        # init S_0, the hidden state for decoder
        # c (B, T, 2H_out) for attention, S_0 is the first tokens' <-h states
        # it has seen the whole source setence
        s = self.downsample(c[:, 0, self.hidden:]) if self.attention else c
        all_logits = []
        for t in range(dec_in.size(1)):
            if self.attention:
                c_t, _ = self.alignment(c, s)
            else:
                c_t = c
            logits, s = self.step(dec_in[:, t], c_t, s)
            all_logits.append(logits)
        return torch.stack(all_logits, dim=1)


class Alignment(nn.Module):
    '''
    Produces C_t for attention
    '''

    def __init__(self, hidden_layer=512, alignment_hidden_layer=512):
        super().__init__()
        self.W = nn.Linear(
            # (B, alignment)
            2 * hidden_layer, alignment_hidden_layer, bias=False)
        # (B, T, alignment)
        self.U = nn.Linear(hidden_layer, alignment_hidden_layer)
        self.v = nn.Linear(alignment_hidden_layer, 1, bias=False)
        self.non_linear = nn.Tanh()

    def forward(self, hiddens, s_prev):
        '''
        params: hiddens (B,T,2H_out), s_prev (B, H_out)
        '''
        e = self.v(self.non_linear(
            # (B, T, alignment)
            self.W(hiddens) + self.U(s_prev).unsqueeze(1)))  # (B, T, 1)
        # weight for each hidden state
        alpha = torch.softmax(e.squeeze(-1), dim=-1)  # (B, T)
        # C_i = alpha_i,j * hj
        c_t = torch.bmm(alpha.unsqueeze(1), hiddens).squeeze(
            1)  # (B, 2H_out)
        return c_t, alpha


class RNNEncDec(nn.Module):
    def __init__(self, num_embed, embed_dim=256, hidden_layer=512, attention=False):
        super().__init__()
        self.enc = Encoder(num_embed, embed_dim, hidden_layer, attention)
        self.dec = Decoder(num_embed, embed_dim, hidden_layer, attention)

    def forward(self, src, src_len, dec_in):
        return self.dec(dec_in, self.enc(src, src_len))
