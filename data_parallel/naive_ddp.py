import torch
import torch.nn as nn
import torch.distributed as dist

class NaiveDDP(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
         
        # broadcast parameters from rank 0 to all other rank
        for param in self.module.parameters():
            dist.broadcast(param.data, src = 0)

        for p in self.module.parameters():
            if p.requires_grad:
                """ registers a backward hook: allows you to modify the gradients calculated during backward pass"""
                p.register_post_accumulate_grad_hook(self._all_reduce_hook())

    def _all_reduce_hook(self):
        def hook(grad):
            dist.all_reduce(grad, op=dist.ReduceOp.AVG)
        return hook
    
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)