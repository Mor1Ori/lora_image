"""Public API contracts. No model or CUDA imports in the HTTP process."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from scripts.base_models import BaseModelId, StoredBaseModelId
from scripts.style_adapters import Style

Status = Literal["queued", "running", "succeeded", "failed", "interrupted"]
ImageKind = Literal["baseline", "half", "lora", "ink", "background"]


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False)

    prompt: str = Field(min_length=1, max_length=500)
    base_model: BaseModelId = "sd15"
    batch: str = Field(default="", max_length=64)
    negative_prompt: str = Field(default="low quality, blurry, distorted, watermark, text", max_length=500)
    mode: Literal["baseline", "lora", "pair", "triplet", "styles", "ghibli_compare"] = "pair"
    style: Style = "ghibli"
    seed: int = Field(default=42, ge=0, le=4294967295)
    steps: int = Field(default=20, ge=2, le=100)
    guidance_scale: float = Field(default=7.5, ge=1, le=20)
    lora_scale: float = Field(default=1.0, ge=0, le=1.5)
    ink_scale: float = Field(default=1.0, gt=0, le=1.5)

    def can_enhance(self, kind: ImageKind) -> bool:
        if self.mode == "baseline" or kind == "baseline":
            return False
        scale = self.ink_scale if kind == "ink" else self.lora_scale
        return scale >= 0.1

    @model_validator(mode="before")
    @classmethod
    def accept_saved_text_params(cls, data):
        # Never let a resubmitted response override the current model's prompt policy.
        if cls is GenerationRequest and isinstance(data, dict) and "prompt_policy" in data:
            data = {key: value for key, value in data.items() if key != "prompt_policy"}
        # Saved text-only jobs may have a null placeholder in the historical schema.
        if isinstance(data, dict) and "reference_strength" in data and data["reference_strength"] is None:
            return {key: value for key, value in data.items() if key != "reference_strength"}
        return data

    @model_validator(mode="after")
    def check_strength(self) -> GenerationRequest:
        if self.mode == "ghibli_compare" and self.style != "ghibli":
            raise ValueError("ghibli_compare uses both Ghibli adapters. Omit style.")
        if self.mode == "styles" and (self.lora_scale != 1.0 or self.style != "ghibli"):
            raise ValueError("styles uses both styles. Use ink_scale for ink strength.")
        if self.mode != "styles" and self.ink_scale != 1.0:
            raise ValueError("ink_scale is only used in styles mode")
        if self.mode == "triplet" and self.lora_scale != 1.0:
            raise ValueError("triplet mode uses fixed strengths 0, 0.5 and 1")
        if self.mode == "baseline":
            if "lora_scale" in self.model_fields_set and self.lora_scale != 0:
                raise ValueError("baseline mode requires lora_scale=0 or no lora_scale")
            self.lora_scale = 0.0
        elif self.lora_scale == 0:
            raise ValueError("Use baseline mode for zero strength")
        return self


class Generation(GenerationRequest):
    """Stored parameters also support historical img2img experiments."""
    base_model: StoredBaseModelId = "sd15"
    prompt_policy: Literal["original", "style_v1", "style_v2"] = "original"
    reference_strength: float | None = Field(default=None, ge=0.1, le=0.9)

    @model_validator(mode="after")
    def check_legacy_reference(self) -> Generation:
        if self.reference_strength is not None:
            supported = self.mode == "ghibli_compare" or (self.mode == "pair" and self.style == "ink") or (
                self.mode in ("pair", "triplet") and self.style == "background"
            )
            if not supported:
                raise ValueError("基线图重绘支持吉卜力背景或水墨的两图对照，以及原吉卜力对照和背景三档对照")
            if int(self.steps * self.reference_strength) < 1:
                raise ValueError("重绘步数不足 1 步，请提高步数或重绘幅度")
        return self


class ImageResult(BaseModel):
    url: str
    file: str
    sha256: str
    seconds: float
    peak_cuda_allocated_bytes: int
    peak_cuda_reserved_bytes: int
    stats: dict[str, float | int | bool]
    clip_cosine: float | None = None
    scale: float | None = None


class Result(BaseModel):
    model: dict[str, str | int]
    images: dict[ImageKind, ImageResult]
    mean_abs_pixel_diff: float | None = None
    metrics: dict[str, dict[str, float]] | None = None
    metric_version: str | None = None
    half_metrics: dict[str, dict[str, float]] | None = None
    ink_metrics: dict[str, dict[str, float]] | None = None
    background_metrics: dict[str, dict[str, float]] | None = None
    clip_model: dict[str, str | int] | None = None
    clip_error: str | None = None


class Job(BaseModel):
    id: str
    parent_id: str | None
    status: Status
    params: Generation
    created_at: str
    started_at: str | None
    finished_at: str | None
    stage: str | None
    progress: int
    error: str | None
    result: Result | None


class JobPage(BaseModel):
    items: list[Job]
    total: int
