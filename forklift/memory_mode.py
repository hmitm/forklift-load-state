"""Activation recomputation at 448 pixels for architectures other than ResNet-50."""

import contextlib

import torch
from torch.utils.checkpoint import checkpoint


@contextlib.contextmanager
def scratch_buffers(stage):
    """Keep a recomputation from updating running buffers a second time."""
    original = []
    try:
        for module in stage.modules():
            for key, value in list(module._buffers.items()):
                if value is not None:
                    original.append((module, key, value))
                    module._buffers[key] = value.clone()
        yield
    finally:
        for module, key, value in original:
            module._buffers[key] = value


def wrap(stage):
    call = stage.forward

    def forward(*args, **kwargs):
        if not stage.training or not torch.is_grad_enabled():
            return call(*args, **kwargs)
        return checkpoint(call, *args, use_reentrant=False, preserve_rng_state=True,
                          context_fn=lambda: (contextlib.nullcontext(), scratch_buffers(stage)),
                          **kwargs)

    stage.forward = forward


def enable(model, name):
    if name == "densenet121":
        blocks = [b for n, b in model.features.named_children() if n.startswith("denseblock")]
    elif name == "efficientnet_v2_s":
        blocks = list(model.features)[1:7]
    elif name == "regnet_y_8gf":
        blocks = list(model.trunk_output)
    elif name == "fastvit_sa24":
        blocks = [model.stem, *model.stages]
    else:
        raise ValueError("Unsupported architecture for activation recomputation")
    for block in blocks:
        wrap(block)
