import torch
import torch.nn as nn

class feedforward(nn.Module):
    def __init__(self,d_model:int,d_ff:int,dropout:float=0.1):
        super().__init__()
        self.d_model=d_model
        self.d_ff=d_ff
        
        self.net=nn.Sequential(nn.Linear(d_model,d_ff),nn.GELU(),nn.Dropout(dropout),nn.Linear(d_ff,d_model))## GELU is a smooth approximation of ReLU and is used in transformers
    
    def forward(self,x):  ## x is of size (batch,seq_len,d_model)
        return self.net(x)