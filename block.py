import torch 
import torch.nn as nn
from attention import MultiHeadAttention
from feed_forward import feedforward

class Block(nn.Module):
    def __init__(self,d_model:int,num_heads:int,d_ff:int,dropout:float=0.1):
        super().__init__()
        self.attention=MultiHeadAttention(d_model,num_heads,dropout)
        self.feed_forward=feedforward(d_model,d_ff,dropout)
        self.norm1=nn.LayerNorm(d_model)
        self.norm2=nn.LayerNorm(d_model)
        self.dropout=nn.Dropout(p=dropout)

    def forward(self,x,mask=None):
        ##prenorm
        norm_x=self.norm1(x)
        attention=self.attention(norm_x,norm_x,norm_x,mask)## (batch_size,seq_len,d_model)   

        x=x+self.dropout(attention)## residual connection
        norm_x=self.norm2(x)
        feed_forward=self.feed_forward(norm_x)## (batch_size,seq_len,d_model)
        x=x+self.dropout(feed_forward)## residual connection
        return x