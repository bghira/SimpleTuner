"""Facts reported by a managed trainer process about its own rank."""

import os
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RankObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    rank: int = Field(ge=0, lt=65536)
    world_size: int = Field(ge=1, le=65536)
    local_rank: int = Field(ge=0, lt=65536)
    device: str = Field(min_length=1, max_length=40)
    gpu_model: str | None = Field(default=None, max_length=128)
    visible_device: str | None = Field(default=None, max_length=128)
    resume: Literal["pending", "fresh", "loaded"] = "pending"
    checkpoint: str | None = Field(default=None, min_length=1, max_length=255, pattern=r"^[^/\\\x00-\x1f]+$")
    resume_step: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_observation(self) -> Self:
        if self.rank >= self.world_size or self.local_rank >= self.world_size:
            raise ValueError("Rank outside process group")
        if self.resume == "loaded" and (self.checkpoint is None or self.resume_step is None):
            raise ValueError("A loaded checkpoint requires its name and step")
        if self.resume != "loaded" and (self.checkpoint is not None or self.resume_step is not None):
            raise ValueError("Unexpected checkpoint details")
        return self

    @classmethod
    def observe(cls, accelerator, resume="pending", checkpoint=None, step=None):
        import torch

        device = accelerator.device
        gpu_model = visible_device = None
        if device.type == "cuda":
            index = device.index if device.index is not None else torch.cuda.current_device()
            gpu_model = torch.cuda.get_device_name(index)
            mask = os.environ.get("CUDA_VISIBLE_DEVICES")
            visible_device = mask.split(",")[index].strip() if mask else str(index)
        return cls(
            rank=accelerator.process_index,
            world_size=accelerator.num_processes,
            local_rank=accelerator.local_process_index,
            device=str(device),
            gpu_model=gpu_model,
            visible_device=visible_device,
            resume=resume,
            checkpoint=Path(checkpoint).name if checkpoint is not None else None,
            resume_step=step,
        )
