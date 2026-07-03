import torch
import torch.nn as nn
import torch.optim as optim
import math
class MultiHeadAttention(nn.Module):
    def __init__(self,d_model:int, num_heads:int,dropout:float):
        super().__init__()
        self.d_model=d_model
        self.num_heads=num_heads
        self.dropout=dropout
        assert d_model%num_heads==0, "d_model must be divisible by num_heads"
        self.d_k= d_model//num_heads

        ## Define the linear layers for query, key, value and output
        self.W_Q=nn.Linear(d_model,d_model)
        self.W_K=nn.Linear(d_model,d_model)   
        self.W_V=nn.Linear(d_model,d_model)## even for multihead attention we need to project the input to d_model dimension for each head and then split it into num_heads heads

        self.W_O=nn.Linear(d_model,d_model)
        self.dropout=nn.Dropout(p=dropout)

    def forward(self,q,k,v,mask=None):
        batch_size=q.size(0)

        Q=self.W_Q(q)## (batch_size,seq_len,d_model)
        K=self.W_K(k)
        V=self.W_V(v)

        ## split into num_heads
        Q=Q.view(batch_size,-1,self.num_heads,self.d_k).transpose(1,2)## (batch_size,num_heads,seq_len,d_k),, initially Q is of size (batch_size,seq_len,d_model) and we want to split it into num_heads heads, so we reshape it to (batch_size,seq_len,num_heads,d_k) and then transpose to (batch_size,num_heads,seq_len,d_k)K
        K=K.view(batch_size,-1,self.num_heads,self.d_k).transpose(1,2)
        V=V.view(batch_size,-1,self.num_heads,self.d_k).transpose(1,2)

        score=torch.matmul(Q,K.transpose(-2,-1))/math.sqrt(self.d_k)## only transpose the last 2 dimensions and the matmul is caaried out for each head separately, so the output is of size (batch_size,num_heads,seq_len,seq_len)
        if mask is not None:
            score=score.masked_fill(mask==0,1e-8)

        attention=torch.softmax(score,dim=-1)## softmax along the last dimension to get the attention weights
        attention=self.dropout(attention)## dropout to prevent overfitting and improve generalization
        output=torch.matmul(attention,V)## (batch_size,num_heads,seq_len,d_k

        output=output.transpose(1,2).contiguous().view(batch_size,-1,self.d_model)

        output=self.W_O(output)## (batch_size,seq_len,d_model)
        return output