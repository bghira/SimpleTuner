# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from diffusers.modular_pipelines.modular_pipeline import ModularPipelineBlocks, PipelineState
from diffusers.modular_pipelines.modular_pipeline_utils import ComponentSpec, InputParam, OutputParam
from diffusers.utils import logging
from diffusers.utils.torch_utils import randn_tensor

from .image import MiniMaxH3ImageScheduler, pdd_head_for_sigma
from .modular_pipeline import MiniMaxH3ModularPipeline, MiniMaxH3Ref2VAModularPipeline
from .packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MiniMaxH3PackedSequence,
    build_packed_sequence,
    build_row_timesteps,
    patchify_video_latents,
)
from .packing_ref2va import MiniMaxH3PreparedReference, build_ref2va_packed_sequence
from .scheduler import MiniMaxH3Scheduler

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def _layout_inputs() -> list[InputParam]:
    r"""What both packed layouts are built from, beyond the conditioning of the task itself."""
    return [
        InputParam(
            name="text_token_tags",
            type_hint=torch.Tensor,
            required=True,
            description="The per-row modality tag of every row of `prompt_embeds`.",
        ),
        InputParam(name="num_latent_frames", type_hint=int, required=True, description="Number of video latent frames."),
        InputParam(name="latent_height", type_hint=int, required=True, description="Height of the video latents."),
        InputParam(name="latent_width", type_hint=int, required=True, description="Width of the video latents."),
        InputParam(
            name="num_audio_latents",
            type_hint=int,
            required=True,
            description="Number of audio latents per channel.",
        ),
    ]


def _layout_outputs() -> list[OutputParam]:
    r"""The row layout of the packed sequence, shared by the two tasks."""
    return [
        OutputParam(
            "layout",
            type_hint=MiniMaxH3PackedSequence,
            description="The structural description of the packed sequence.",
        ),
        OutputParam(
            "position_ids",
            type_hint=torch.Tensor,
            description="The `(t, h, w)` rotary coordinate of every row, in float64.",
        ),
        OutputParam("token_tags", type_hint=torch.Tensor, description="The modality tag of every row."),
        OutputParam(
            "video_indices",
            type_hint=torch.Tensor,
            description="Sequence positions of the video rows, conditioning rows first.",
        ),
        OutputParam(
            "audio_indices",
            type_hint=torch.Tensor,
            description="Sequence positions of the audio rows, reference rows first.",
        ),
        OutputParam("text_indices", type_hint=torch.Tensor, description="Sequence positions of the text rows."),
        OutputParam(
            "num_condition_video_rows",
            type_hint=int,
            description="How many leading video rows are conditioning rows rather than generated rows.",
        ),
        OutputParam(
            "num_condition_audio_rows",
            type_hint=int,
            description="How many leading audio rows are reference rows rather than generated rows.",
        ),
        OutputParam(
            "negative_layout",
            type_hint=MiniMaxH3PackedSequence,
            description="Optional negative-branch packed layout for real CFG.",
        ),
        OutputParam(
            "negative_position_ids",
            type_hint=torch.Tensor,
            description="Optional negative-branch rotary coordinates.",
        ),
        OutputParam(
            "negative_token_tags",
            type_hint=torch.Tensor,
            description="Optional negative-branch modality tags.",
        ),
        OutputParam(
            "negative_video_indices",
            type_hint=torch.Tensor,
            description="Optional negative-branch video row positions.",
        ),
        OutputParam(
            "negative_audio_indices",
            type_hint=torch.Tensor,
            description="Optional negative-branch audio row positions.",
        ),
        OutputParam(
            "negative_text_indices",
            type_hint=torch.Tensor,
            description="Optional negative-branch text row positions.",
        ),
    ]


def _single_text_token_tags(text_token_tags: torch.Tensor, name: str) -> torch.Tensor:
    if text_token_tags.ndim == 2 and text_token_tags.shape[0] == 1:
        text_token_tags = text_token_tags[0]
    if text_token_tags.ndim != 1:
        raise ValueError(f"MiniMax-H3 `{name}` must be 1-D, or batched with one row, got {tuple(text_token_tags.shape)}.")
    return text_token_tags


def _set_layout_state(block_state, layout: MiniMaxH3PackedSequence, device: torch.device, prefix: str = "") -> None:
    setattr(block_state, f"{prefix}layout", layout)
    setattr(block_state, f"{prefix}position_ids", layout.position_ids.to(device))
    setattr(block_state, f"{prefix}token_tags", layout.token_tags.to(device))
    setattr(block_state, f"{prefix}video_indices", layout.video_indices.to(device))
    setattr(block_state, f"{prefix}audio_indices", layout.audio_indices.to(device))
    setattr(block_state, f"{prefix}text_indices", layout.text_indices.to(device))
    if not prefix:
        block_state.num_condition_video_rows = layout.num_condition_video_rows
        block_state.num_condition_audio_rows = layout.num_condition_audio_rows


def _clear_negative_layout_state(block_state) -> None:
    for name in (
        "layout",
        "position_ids",
        "token_tags",
        "video_indices",
        "audio_indices",
        "text_indices",
    ):
        setattr(block_state, f"negative_{name}", None)


class MiniMaxH3PrepareLayoutStep(ModularPipelineBlocks):
    model_name = "minimax-h3"

    @property
    def description(self) -> str:
        return (
            "Builds the packed layout of a `t2va` / `fl2va` request — `[text | keyframe conditions | target audio | "
            "target video]` — and its fp64 rotary grid. MiniMax-H3 runs full self-attention over this one sequence, "
            "so the layout is what every later block addresses rows through."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            *_layout_inputs(),
            InputParam(
                name="negative_text_token_tags",
                type_hint=torch.Tensor,
                description="Optional negative-branch text tags for real CFG.",
            ),
            InputParam(
                name="keyframe_anchors",
                type_hint=tuple,
                default=(),
                description="Which end of the video every keyframe is anchored to, in packed order.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return _layout_outputs()

    @torch.no_grad()
    def __call__(self, components: MiniMaxH3ModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        text_token_tags = _single_text_token_tags(block_state.text_token_tags, "text_token_tags")

        layout = build_packed_sequence(
            text_token_tags,
            block_state.num_latent_frames,
            block_state.latent_height,
            block_state.latent_width,
            block_state.num_audio_latents,
            components.patch_size,
            block_state.keyframe_anchors,
        )
        _set_layout_state(block_state, layout, components._execution_device)
        negative_text_token_tags = getattr(block_state, "negative_text_token_tags", None)
        if negative_text_token_tags is not None:
            negative_text_token_tags = _single_text_token_tags(negative_text_token_tags, "negative_text_token_tags")
            negative_layout = build_packed_sequence(
                negative_text_token_tags,
                block_state.num_latent_frames,
                block_state.latent_height,
                block_state.latent_width,
                block_state.num_audio_latents,
                components.patch_size,
                block_state.keyframe_anchors,
            )
            _set_layout_state(block_state, negative_layout, components._execution_device, prefix="negative_")
        else:
            _clear_negative_layout_state(block_state)

        self.set_block_state(state, block_state)
        return components, state


class MiniMaxH3Ref2VAPrepareLayoutStep(ModularPipelineBlocks):
    model_name = "minimax-h3-ref2va"

    @property
    def description(self) -> str:
        return (
            "Builds the packed layout of a `ref2va` request — `[text | reference blocks | target audio | target "
            "video]` — and its fp64 rotary grid. The reference order advances the shared audio/video rotary clock, so "
            "it is part of the layout rather than a detail of the presentation."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            *_layout_inputs(),
            InputParam(
                name="negative_text_token_tags",
                type_hint=torch.Tensor,
                description="Optional negative-branch text tags for real CFG.",
            ),
            InputParam(
                name="prepared_references",
                type_hint=list[MiniMaxH3PreparedReference],
                required=True,
                description="The prepared references, in packed order, with their latent geometry filled in.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return _layout_outputs()

    @torch.no_grad()
    def __call__(self, components: MiniMaxH3Ref2VAModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        text_token_tags = _single_text_token_tags(block_state.text_token_tags, "text_token_tags")

        layout = build_ref2va_packed_sequence(
            text_token_tags,
            block_state.prepared_references,
            block_state.num_latent_frames,
            block_state.latent_height,
            block_state.latent_width,
            block_state.num_audio_latents,
            components.patch_size,
        )
        _set_layout_state(block_state, layout, components._execution_device)
        negative_text_token_tags = getattr(block_state, "negative_text_token_tags", None)
        if negative_text_token_tags is not None:
            negative_text_token_tags = _single_text_token_tags(negative_text_token_tags, "negative_text_token_tags")
            negative_layout = build_ref2va_packed_sequence(
                negative_text_token_tags,
                block_state.prepared_references,
                block_state.num_latent_frames,
                block_state.latent_height,
                block_state.latent_width,
                block_state.num_audio_latents,
                components.patch_size,
            )
            _set_layout_state(block_state, negative_layout, components._execution_device, prefix="negative_")
        else:
            _clear_negative_layout_state(block_state)

        self.set_block_state(state, block_state)
        return components, state


class MiniMaxH3PrepareLatentsStep(ModularPipelineBlocks):
    model_name = "minimax-h3"

    @property
    def description(self) -> str:
        return (
            "Draws the initial noise of the generated rows and prepends the conditioning rows. MiniMax-H3 draws the "
            "video noise as a latent tensor and patchifies it afterwards, then the audio noise directly in row "
            "layout — both off the request's generator, after the conditioning noise of the encoder step."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(name="num_latent_frames", type_hint=int, required=True, description="Number of video latent frames."),
            InputParam(name="latent_height", type_hint=int, required=True, description="Height of the video latents."),
            InputParam(name="latent_width", type_hint=int, required=True, description="Width of the video latents."),
            InputParam(
                name="num_audio_latents",
                type_hint=int,
                required=True,
                description="Number of audio latents per channel.",
            ),
            InputParam.template(
                "generator",
                description=("The generator of the request. The video noise is drawn from it first, then the audio noise."),
            ),
            InputParam(
                name="latents",
                type_hint=torch.Tensor,
                description=(
                    "Pre-generated video noise of shape `(1, 24, num_latent_frames, latent_height, latent_width)`, "
                    "used instead of the draw."
                ),
            ),
            InputParam(
                name="audio_latents",
                type_hint=torch.Tensor,
                description="Pre-generated audio noise of shape `(2, 32, num_audio_latents)`.",
            ),
            InputParam(
                name="condition_latents",
                type_hint=torch.Tensor,
                description="The video conditioning rows to prepend, or None for a request that has none.",
            ),
            InputParam(
                name="audio_condition_latents",
                type_hint=torch.Tensor,
                description="The audio conditioning rows to prepend, or None for a request that has none.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "latents",
                type_hint=torch.Tensor,
                description="The video rows of the packed sequence, conditioning rows first.",
            ),
            OutputParam(
                "audio_latents",
                type_hint=torch.Tensor,
                description="The channel-major audio rows of the packed sequence, reference rows first.",
            ),
        ]

    @staticmethod
    def prepare_latents(
        components,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        device: torch.device,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        audio_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        Draw the initial noise of both modalities and pack it into transformer rows.

        A request draws every stream from the one generator it is given, and the order is part of what that generator
        reproduces: the conditioning noise of the keyframes or references first (one draw per condition, in
        [`~modular_pipelines.minimax_h3.packing.keyframe_condition_noise`]), then the video noise here, as a latent tensor
        that is patchified afterwards, then the audio noise, directly in row layout. Passing `latents` or
        `audio_latents` skips its draw and shifts the ones after it.

        Args:
            num_latent_frames (`int`): Number of video latent frames.
            latent_height (`int`): Latent height.
            latent_width (`int`): Latent width.
            num_audio_latents (`int`): Number of audio latents per channel.
            device (`torch.device`): The device the rows are drawn on.
            generator (`torch.Generator`, *optional*): The generator of the request.
            latents (`torch.Tensor`, *optional*):
                Pre-generated video noise of shape `(1, latent_channels, num_latent_frames, latent_height,
                latent_width)`, used instead of the draw.
            audio_latents (`torch.Tensor`, *optional*):
                Pre-generated audio noise of shape `(2, audio_latent_channels, num_audio_latents)`.

        Returns:
            `tuple[torch.Tensor, torch.Tensor]`: the video rows and the channel-major audio rows.
        """
        if latents is None:
            latents = randn_tensor(
                (1, components.vae_latent_channels, num_latent_frames, latent_height, latent_width),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
        video_rows = patchify_video_latents(latents.to(torch.float32), components.patch_size)

        if audio_latents is None:
            audio_rows = randn_tensor(
                (num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS, components.audio_latent_channels),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
        else:
            audio_rows = audio_latents.to(torch.float32).permute(0, 2, 1).reshape(-1, components.audio_latent_channels)
        return video_rows.to(device), audio_rows.to(device)

    @torch.no_grad()
    def __call__(self, components: MiniMaxH3ModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)

        latents, audio_latents = self.prepare_latents(
            components,
            block_state.num_latent_frames,
            block_state.latent_height,
            block_state.latent_width,
            block_state.num_audio_latents,
            components._execution_device,
            block_state.generator,
            block_state.latents,
            block_state.audio_latents,
        )
        if block_state.condition_latents is not None:
            latents = torch.cat([block_state.condition_latents, latents])
        if block_state.audio_condition_latents is not None:
            audio_latents = torch.cat([block_state.audio_condition_latents, audio_latents])
        block_state.latents, block_state.audio_latents = latents, audio_latents

        self.set_block_state(state, block_state)
        return components, state


class MiniMaxH3SetTimestepsStep(ModularPipelineBlocks):
    model_name = "minimax-h3"

    @property
    def description(self) -> str:
        return (
            "Initializes the two schedules — `shift = 12.0` for video, `shift = 3.0` for audio — and stages the "
            "row-to-timestep plan of every step. One forward serves every modality and every noise level at once: "
            "the generated rows step down their own schedule while the conditioning rows stay pinned at their "
            "noise-augmentation level, and that assignment is static per step."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("scheduler", MiniMaxH3Scheduler),
            ComponentSpec("audio_scheduler", MiniMaxH3Scheduler),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("num_inference_steps", required=True),
            InputParam(
                name="layout",
                type_hint=MiniMaxH3PackedSequence,
                required=True,
                description="The structural description of the packed sequence.",
            ),
            InputParam(
                name="negative_layout",
                type_hint=MiniMaxH3PackedSequence,
                description="Optional negative-branch structural description for real CFG.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam("timesteps", type_hint=torch.Tensor, description="Timesteps of the video schedule."),
            OutputParam("audio_timesteps", type_hint=torch.Tensor, description="Timesteps of the audio schedule."),
            OutputParam("pdd_step_indices", type_hint=list, description="Image PDD output head for each sampling step."),
            OutputParam(
                "row_timestep_plan",
                type_hint=list,
                description=(
                    "One `(timestep, timestep_indices)` pair per step: the distinct timesteps of the sequence and the "
                    "index of every row into them."
                ),
            ),
            OutputParam(
                "negative_row_timestep_plan",
                type_hint=list,
                description="Optional row-to-timestep plan for the negative branch.",
            ),
        ]

    @torch.no_grad()
    def __call__(self, components: MiniMaxH3ModularPipeline, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        device = components._execution_device

        components.scheduler.set_timesteps(block_state.num_inference_steps, device=device)
        block_state.timesteps = components.scheduler.timesteps
        from simpletuner.helpers.distillation.anyflow2.scheduler import NativeAnyFlow2EulerScheduler

        block_state.pdd_step_indices = (
            components.scheduler.pdd_step_indices if isinstance(components.scheduler, MiniMaxH3ImageScheduler) else None
        )
        if isinstance(components.scheduler, NativeAnyFlow2EulerScheduler):
            block_state.pdd_step_indices = [pdd_head_for_sigma(sigma) for sigma in components.scheduler.sigmas[:-1].tolist()]
        if components.audio_scheduler is not None:
            components.audio_scheduler.set_timesteps(block_state.num_inference_steps, device=device)
            block_state.audio_timesteps = components.audio_scheduler.timesteps
        else:
            block_state.audio_timesteps = block_state.timesteps

        block_state.row_timestep_plan = [
            tuple(
                tensor.to(device)
                for tensor in build_row_timesteps(
                    block_state.layout,
                    float(timestep),
                    float(audio_timestep),
                    max(float(timestep), MINIMAX_H3_KEYFRAME_NOISE_AUG),
                    1.0,
                )
            )
            for timestep, audio_timestep in zip(block_state.timesteps, block_state.audio_timesteps)
        ]
        negative_layout = getattr(block_state, "negative_layout", None)
        if negative_layout is not None:
            block_state.negative_row_timestep_plan = [
                tuple(
                    tensor.to(device)
                    for tensor in build_row_timesteps(
                        negative_layout,
                        float(timestep),
                        float(audio_timestep),
                        max(float(timestep), MINIMAX_H3_KEYFRAME_NOISE_AUG),
                        1.0,
                    )
                )
                for timestep, audio_timestep in zip(block_state.timesteps, block_state.audio_timesteps)
            ]
        else:
            block_state.negative_row_timestep_plan = None

        self.set_block_state(state, block_state)
        return components, state
