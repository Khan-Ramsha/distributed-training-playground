import os
import torch
import torch.distributed as dist

def initialize_distributed(rank, world_size):
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12357")
    backend = "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
    
    if backend == "nccl":
        if torch.cuda.device_count() < world_size:
            raise RuntimeError(f"Need {world_size} GPUs, found {torch.cuda.device_count()}")
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(backend, rank=rank, world_size=world_size, device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group(backend, rank=rank, world_size=world_size)
    
    return device

def cleanup_distributed():
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()