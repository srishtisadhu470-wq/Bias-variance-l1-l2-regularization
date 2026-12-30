import random
import numpy as np
import pandas as pd

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

def sigmoid(z):
    prob=np.empty_like(z,dtype=float)
    pos=z>=0
    prob[pos]=1.0/(1.0 + np.exp(-z[pos])) # it will take out those no. from z which are positive
    prob[~pos] = np.exp(z[~pos]) / (1.0 + np.exp(z[~pos])) # this is for the negative ones
    return prob

def Dataset(samples=1000, informative=4, irrelevant=15, correlated=2, corr_noise=0.1, signal_strength=1.5,seed=42,bias=0.0):
    if correlated>0 and informative == 0:
        raise ValueError("informative features are missing")
    set_seed(seed)

    #informative features

    x_inf=np.random.randn(samples,informative)
    true_w = np.array([random.choice([-1.0, 1.0]) for _ in range(informative)])
    true_w=true_w*signal_strength
    logits = x_inf @ true_w + bias # logits will contain one calculated score per sample
    probabilities = sigmoid(logits)
    # labels
    y = (np.random.rand(samples) < probabilities).astype(int) # creating labels

    #correlated features

    src=[random.randrange(informative) for _ in range(correlated)] # getting the indices of the informative columns
    x_cor=np.empty((samples,correlated))
    for k,j in enumerate(src):
        x_cor[:,k]=(x_inf[:,j]+corr_noise*np.random.randn(samples))
    x_irr=np.random.randn(samples,irrelevant)
    x=np.hstack((x_inf,x_cor,x_irr))

    # naming columns

    names=([f"info_{i}"for i in range(informative)]+[f"corr_{k}_of_info_{j}" for k,j in enumerate(src)]+[f"irr_{i}"for i in range(irrelevant)])  
    kinds = (["informative"] * informative + ["correlated"] * correlated + ["irrelevant"] * irrelevant)

    # framing the data using Pandas

    df=pd.DataFrame(x,index=np.arange(1,samples+1),columns=names)
    df["label"]=y
    info={"feature_name":names, "feature_type":np.array(kinds),"true_weights":true_w, "correlated_source":src}
    return df,info
