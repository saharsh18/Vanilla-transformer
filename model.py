import torch
import torch.nn as nn
from embedding import InputEmbeddings,PositionalEncodings
from block import Block

class Transformer(nn.Module):
    def __init__(self, d_model:int,vocab_size:int,num_heads:int,d_ff:int,num_layers:int,context_length:int,dropout:float=0.1):
        super().__init__()
        self.input_embedding=InputEmbeddings(d_model,vocab_size)
        self.positional_encoding=PositionalEncodings(d_model,context_length,dropout)
        self.layers=nn.ModuleList([Block(d_model,num_heads,d_ff,dropout) for i in range(num_layers)])
        self.norm=nn.LayerNorm(d_model)
        self.output_layer=nn.Linear(d_model,vocab_size)## output layer to project the final hidden state to vocab size for classification
        self.dropout=nn.Dropout(p=dropout)

    def forward(self,x,mask=None):
        x=self.input_embedding(x)## (batch_size,seq_len,d_model)
        x=self.positional_encoding(x)## (batch_size,seq_len,d_model)
        for layer in self.layers:
            x=layer(x,mask)## (batch_size,seq_len,d_model)
        x=self.norm(x)## (batch_size,seq_len,d_model)
        output=self.output_layer(x)
        return output  