"""Portable expression of the study's attention control. deep.py sets attention to batch-first.
The validating loader reads the three class definitions and provides look_back and T.
"""
from torch import nn

class TransformerEncoder(nn.Module):
    def __init__(self, d, h, heads, p):
        super().__init__()
        self.mha = nn.MultiheadAttention(d, heads)
        self.layernorm1 = nn.LayerNorm(d)
        self.dropout1 = nn.Dropout(p)
        self.dense1, self.dense2 = nn.Linear(d, h), nn.Linear(h, d)
        self.layernorm2 = nn.LayerNorm(d)
        self.dropout2 = nn.Dropout(p)

    def forward(self, x):
        residual = self.layernorm1(x + self.dropout1(self.mha(x, x, x)[0]))
        return self.layernorm2(residual + self.dropout2(self.dense2(self.dense1(residual))))

class TransformerDecoder(nn.Module):
    def __init__(self, d, h, heads, p):
        super().__init__()
        self.mha1, self.mha2 = nn.MultiheadAttention(d, heads), nn.MultiheadAttention(d, heads)
        for i in range(1,4):
            setattr(self, f'layernorm{i}', nn.LayerNorm(d))
        for i in range(1,4):
            setattr(self, f'dropout{i}', nn.Dropout(p))
        self.dense1, self.dense2 = nn.Linear(d,h), nn.Linear(h,d)
        self.layernorm4, self.dropout4 = nn.LayerNorm(d), nn.Dropout(p)

    def forward(self, x, memory):
        x = self.layernorm1(x + self.dropout1(self.mha1(x,x,x)[0]))
        x = self.layernorm2(x + self.dropout2(self.mha2(x,memory,memory)[0]))
        for norm, drop in [(self.layernorm3,self.dropout3),(self.layernorm4,self.dropout4)]:
            x = norm(x + drop(self.dense2(self.dense1(x))))
        return x

class Transformer(nn.Module):
    def __init__(self, variables, d, h, heads, p, depth, horizon):
        super().__init__()
        self.embedding = nn.Linear(variables,d)
        args = (d,h,heads,p)
        self.transformer_encoder = nn.ModuleList(TransformerEncoder(*args) for _ in range(depth))
        self.transformer_decoder = nn.ModuleList(TransformerDecoder(*args) for _ in range(depth))
        self.final_layer = nn.Linear(d * look_back,horizon)

    def forward(self, t):
        m = self.embedding(t)
        for block in self.transformer_encoder:
            m = block(m)
        x = self.embedding(t)
        for block in self.transformer_decoder:
            x = block(x,m)
        return self.final_layer(x.flatten(1))
