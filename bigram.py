import torch
import torch.nn as nn
from torch.nn import functional as f

#Hyperparameters
batch_size=32   #how many indeperndnt seq will be processed in parallel
block_size=8    #what will be the  max content length of prediction
max_iters=3000
eval_interval=300
learing_rate=1e-2
device='cuda' if torch.cuda.is_available() else 'cpu'
eval_iters=200
n_embd=32

#------------------------------------------------------------

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt','r',encoding='utf-8')as file:
    text=file.read()

#here are all the charecters that occur in the text
chars=sorted(list(set(text)))
vocab_size=len(chars)

#creating mappijng from char to int
stoi={ch:i for i,ch in enumerate(chars)}
itos={i:ch for i,ch in enumerate(chars)}
encode=lambda s:[stoi[c] for c in s]           # encoder: take a string, output a list of integers
decode=lambda l:''.join ([itos[i]for i in l])  # decoder: take a list of integers, output a string

#train and test splits 
data=torch.tensor(encode(text),dtype=torch.long)
n=int(0.9*len(data))# first 90% will be train, rest val
train_data=data[:n]
val_data=data[n:]

#data loading
def get_batch(split):
    # generate small batch of data with input x and target y
    data=train_data if split=='train' else val_data
    ix=torch.randint(len(data)-block_size,(batch_size,))
    x=torch.stack([data[i:i+block_size]for i in ix])
    y=torch.stack([data[i+1:i+block_size+1]for i in ix])
    x,y=x.to(device),y.to(device)
    return x,y

@torch.no_grad()
def estimate_loss():
    out={}
    model.eval()
    for split in ['train','val']:
        losses=torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y=get_batch(split)
            logits,loss=model(X,Y)
            losses[k]=loss.item()
        out[split]=losses.mean()
    model.train()
    return out

#super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table=nn.Embedding(vocab_size,n_embd)
        self.position=nn.Embedding(block_size,n_embd)
        self.lm_head=nn.Linear(n_embd,vocab_size)

    def forward(self,idx,target=None):
        # idx and targets are both (B,T) tensor of integers
        B,T=idx.shape
        tok_emb=self.token_embedding_table(idx) #(B,T,C)
        pos_emb=self.position(torch.arange(T,device=device)) #(T,c)
        x=tok_emb+pos_emb
        logits=self.lm_head(x) #(B,T,vocab size)
        if target is None: 
            loss=None
        else:
            B,T,C=logits.shape
            logits=logits.view(B*T,C)
            target=target.view(B*T)
            loss=f.cross_entropy(logits,target)

        return logits,loss
        
    def generate(self,idx,max_new_token): 
        # idx is (B, T) array of indices in the current context
        for _ in range (max_new_token):
            # get the predictions
            idx_cond=idx[:,-block_size:]
            logits,loss=self(idx_cond)
            # focus only on the last time step
            logits=logits[:,-1,:]#becomes (B,C)
            # apply softmax to get probabilities
            probs=f.softmax(logits,dim=-1)#(B,C)
            # sample from the distribution
            idx_nxt=torch.multinomial(probs,num_samples=1) # (B,1)
            # append sampled index to the running sequence
            idx=torch.cat((idx,idx_nxt),dim=1) #(B,T+1)
        return idx
    
model=BigramLanguageModel()
m=model.to(device)

#create PyTorch optim
optimizer=torch.optim.AdamW(model.parameters(),lr=learing_rate)

for iters in range (max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iters % eval_interval==0:
        loss=estimate_loss()
        print(f"step {iters}:train loss{loss['train']:.4f},val loss{loss['val']:.4f}")

    #sample a batch of data
    xb,yb=get_batch('train')

    # evaluate the loss
    logits,loss=model(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
context=torch.zeros((1,1),dtype=torch.long,device=device)
print(decode(m.generate(context,max_new_token=5000)[0].tolist()))
