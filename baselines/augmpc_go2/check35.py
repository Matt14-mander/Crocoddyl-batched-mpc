"""Check actor expansion against the original outputs including previous action."""
import torch
from sac3 import configure
from curriculum35 import transfer
from pathlib import Path


class Shape:
    def __init__(self,n):
        self.n=n

    def actions_dim(self): return self.n
    def obs_dim(self): return 42+self.n


if __name__=="__main__":
    root=Path(".cache/a3_aug/aug_mpc")
    old,new=[configure(Shape(d),root,17)._agent for d in (3,10)]
    transfer(new,old.state_dict())
    x=torch.randn(128,52)
    with torch.no_grad():
        a=old.actor(x[:,list(range(44))+[47]])
        b=new.actor(x)
        for v,w in zip(a,b):
            torch.testing.assert_close(v,w[:,[0,1,5]],rtol=1e-5,atol=1e-6)
            print("max absolute error",(v-w[:,[0,1,5]]).abs().max().item())
