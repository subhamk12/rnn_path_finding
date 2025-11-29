import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import re
import random
from collections import Counter


class Vocabulary:
    def __init__(self, freq_threshold=1):
        self.itos = {0: "<pad>", 1: "<unk>", 2: "<sos>", 3: "<eos>"}
        self.stoi = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}
        self.freq_threshold = freq_threshold
        self.vocab_size = 4

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4
        for sentence in sentence_list:
            for token in sentence:
                frequencies[token] += 1
        for token, freq in frequencies.items():
            if freq >= self.freq_threshold:
                self.stoi[token] = idx
                self.itos[idx] = token
                idx += 1
        self.vocab_size = idx

    def numericalize(self, text):
        return [self.stoi.get(token, self.stoi["<unk>"]) for token in text]


class EncoderRNN(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, n_layers, dropout):
        super().__init__()
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.RNN(
            emb_dim, hid_dim, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lengths):
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lengths,
            batch_first=True,
            enforce_sorted=False
        )
        packed_outputs, hidden = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs, batch_first=True
        )
        return outputs, hidden


class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.attn = nn.Linear(hid_dim * 2, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs, mask=None):
        if hidden.dim() == 3:
            hidden = hidden[-1]
        src_len = encoder_outputs.size(1)
        hidden_rep = hidden.unsqueeze(1).repeat(1, src_len, 1)
        energy = torch.tanh(
            self.attn(torch.cat((hidden_rep, encoder_outputs), dim=2))
        )
        scores = self.v(energy).squeeze(2)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e10)
        return torch.softmax(scores, dim=1)


class DecoderRNN(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, n_layers, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.RNN(
            emb_dim + hid_dim, hid_dim,
            n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.fc_out = nn.Linear(hid_dim * 2 + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs, mask=None):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        attn_weights = self.attention(hidden[-1], encoder_outputs, mask)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)
        rnn_input = torch.cat((embedded, context), dim=2)
        output, hidden = self.rnn(rnn_input, hidden)
        output = output.squeeze(1)
        context = context.squeeze(1)
        embedded = embedded.squeeze(1)
        pred = self.fc_out(torch.cat((output, context, embedded), dim=1))
        return pred, hidden


class Seq2Seq_RNN(nn.Module):
    def __init__(self, encoder, decoder, device, pad_idx):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.pad_idx = pad_idx

    def forward(self, src, trg, src_lengths, teacher_forcing_ratio=0.5):
        batch_size, trg_len = trg.shape
        vocab_size = self.decoder.output_dim
        outputs = torch.zeros(batch_size, trg_len, vocab_size).to(self.device)
        encoder_outputs, hidden = self.encoder(src, src_lengths)
        mask = (src == self.pad_idx)
        input = trg[:, 0]
        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden, encoder_outputs, mask)
            outputs[:, t] = output
            teacher_force = np.random.rand() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[:, t] if teacher_force else top1
        return outputs


def predict_path(model, input_sequence, vocab, device, max_len=50):
    model.eval()
    numerical = vocab.numericalize(input_sequence)
    src = torch.LongTensor(numerical).unsqueeze(0).to(device)
    src_lengths = [len(numerical)]

    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src, src_lengths)

    mask = (src == vocab.stoi["<pad>"])
    trg_indices = [vocab.stoi["<sos>"]]

    for _ in range(max_len):
        trg_tensor = torch.LongTensor([trg_indices[-1]]).to(device)
        with torch.no_grad():
            output, hidden = model.decoder(trg_tensor, hidden, encoder_outputs, mask)
        pred = output.argmax(1).item()
        trg_indices.append(pred)
        if pred == vocab.stoi["<eos>"]:
            break

    return [
        vocab.itos[i]
        for i in trg_indices
        if vocab.itos[i] not in ["<sos>", "<eos>", "<pad>", "<unk>"]
    ]


