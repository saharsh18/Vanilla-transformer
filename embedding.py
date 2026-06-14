import torch
import torch.nn as nn
import torch.optim as optim
import math

class InputEmbeddings(nn.Module):
    def __init__(self, d_model:int,vocab_size:int):
        super().__init__()
        self.d_model=d_model
        self.vocab_size=vocab_size
        self.embedding=nn.Embedding(vocab_size,d_model)
    
    def forward(self,x):
        return self.embedding(x)*math.sqrt(self.d_model) ## scaling by sqrt of d_model to minimiz variance
    
class PositionalEncodings(nn.Module):
    def __init__(self,d_model:int,context_length:int,dropout:float=0.3):
        super().__init__()
        self.d_model=d_model
        self.context_length=context_length
        self.dropout=nn.Dropout(p=dropout)

        pe=torch.zeros(context_length,d_model)
        position=torch.arange(0,context_length).unsqueeze(1)## important to unsqueeze to make it a column vector for broadcasting
        div=torch.exp(torch.arange(0,d_model,2).float()*-math.log(10000.0)/d_model) ## formula for positional encoding
        pe[0:,0::2]= torch.sin(position*div)
        pe[0:,1::2]=torch.cos(position*div)
        pe=pe.unsqueeze(0) ## add batch dimension
        self.register_buffer('pe', pe) ## register buffer to make sure it is not a parameter but still part of the model

    def forward(self,x):
        x=x +self.pe[:,:x.size(1),:]## only till x.size(1) to handle variable sequence lengths
        ## x is of size(batch,seq_len,d_model) and pe is of size(1,context_length,d_model) so we need to slice pe to match the seq_len
        return self.dropout(x)## dropout to prevent overfitting and improve generalization