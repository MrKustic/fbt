"""Opt-in real TR smoke under one Slurm task with torchrun."""
import os

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from fbt_kv.pretrained import build_model
from fbt_kv.train import optimizer_for
from test_temporal import config


@pytest.mark.cuda
@pytest.mark.parametrize("variant", ["T0", "T6"])
def test_temporal_cuda(variant):
    if os.getenv("FBT_REAL_TR_GPU") != "1" or not os.getenv("SLURM_JOB_ID"):
        pytest.skip("Set FBT_REAL_TR_GPU=1 in a Slurm GPU allocation")
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    cfg = config(variant, "assets.path=" + os.environ["FBT_TR_ASSETS"])
    distributed = int(os.getenv("WORLD_SIZE", 1)) > 1
    if distributed:
        dist.init_process_group("nccl", device_id=device)
    try:
        model = build_model(cfg).to(device).train()
        wrapped = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False) if distributed else model
        optimizer = optimizer_for(model, cfg.training, device)
        weights = model.llama.model.layers[0].self_attn.q_proj.weight
        initial = weights.detach().clone()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(3):
            ids = torch.randint(0, 49152, (1, 2049), device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss, _ = wrapped(ids[:, :-1], ids[:, 1:], torch.ones_like(ids[:, 1:], dtype=torch.bool),
                                  K=cfg.training.fixed_k)
            assert torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is not None for p in model.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        assert not torch.equal(initial, weights)
        if variant == "T6":
            assert model.tr.matrix.norm() > 0 and model.tr.r_b.norm() > 0
        print(variant, "peak bytes", torch.cuda.max_memory_allocated(device))
    finally:
        if distributed:
            dist.destroy_process_group()
