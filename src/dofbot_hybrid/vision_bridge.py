"""리본 YOLO v10 재질 인식 및 Test 2(미지 물체) 로컬 VLM 2단 분류 브리지.

실행 환경: Mac Python 3.12 (ultralytics, 선택적으로 transformers/torch MPS).
검출 위치는 cm, VLM 크롭은 픽셀, 추론 지연은 ms 단위다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, List, Literal, Optional

from .config import MODELS_DIR, default_yolo_weights, load_json_config, load_task_spec
from .material_classifier import (
    MATERIAL_LABEL_PROMPT,
    CropImage as CropImage,
    InvalidCropError as InvalidCropError,
    LocalVLMClassifier as LocalVLMClassifier,
    MaterialJudge as MaterialJudge,
    MaterialLabel as MaterialLabel,
    MaterialSource as MaterialSource,
    VLMResult as VLMResult,
    _parse_label as _parse_label,
)
from .object_card import VLM_POLICIES, VLMPolicy, build_vlm_classifier
from .qwen_material_classifier import QwenMaterialClassifier as QwenMaterialClassifier

if TYPE_CHECKING:
    from PIL import Image
    from transformers import SmolVLMForConditionalGeneration, SmolVLMProcessor

SMOLVLM2_MODEL_ID: Final = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SMOLVLM2_PROMPT: Final = MATERIAL_LABEL_PROMPT


@dataclass(frozen=True)
class DetectedObject:
    """판 위 검출 물체 요약(로봇 좌표 cm)."""

    track_id: int
    material: str  # "paper" | "vinyl" | "plastic" | "other"
    confidence: float
    x_cm: float
    y_cm: float
    width_cm: float
    length_cm: float
    height_cm: float
    source: str  # "yolo_v10" | "local_vlm" | "remote_vlm"
    posture: str = "unknown"  # "standing" | "lying" | "inverted" | "mound" | "flat" | "flat_pouch"(넓은 납작 봉지) | "unknown"
    grasp_yaw_deg: float = 0.0
    known_object: str = ""  # Task1 규격으로 확인한 신규 물체 이름(configs/task_spec.json task1_known_objects), 없으면 ""
    kind: str = ""  # 종류+자세 모델의 물체 종류. 빈 값은 기존 재질·이름 기반 동작을 유지한다.


class SmolVLM2Classifier(LocalVLMClassifier):
    """캐시 전용 SmolVLM2. 기본은 MPS이며 자동 CPU 대체는 하지 않는다."""

    judge_id: str = "smolvlm2"
    supports_wrist_views: bool = False
    supports_token_scores: bool = False

    def __init__(
        self,
        model_id_or_path: str | Path = SMOLVLM2_MODEL_ID,
        *,
        device: Literal["mps", "cpu"] = "mps",
    ) -> None:
        super().__init__()
        self.model_id_or_path = str(model_id_or_path)
        self.device = device
        self._backend: tuple[SmolVLMProcessor, SmolVLMForConditionalGeneration] | None = None

    def load(self) -> None:
        """로컬 가중치·프로세서를 한 번 로드한다. 캐시 누락이나 장치 오류는 전파한다."""
        if self._backend is not None:
            return

        import torch
        from transformers import SmolVLMForConditionalGeneration, SmolVLMProcessor

        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS를 사용할 수 없습니다. CPU 사용은 device='cpu'로 지정하세요.")
        dtype = torch.float16 if self.device == "mps" else torch.float32
        processor = SmolVLMProcessor.from_pretrained(self.model_id_or_path, local_files_only=True)
        model = SmolVLMForConditionalGeneration.from_pretrained(
            self.model_id_or_path, local_files_only=True, dtype=dtype, use_safetensors=True,
        ).to(self.device).eval()
        self._backend = (processor, model)

    def classify_crop(self, image_bgr: CropImage, hint: str = "") -> VLMResult:
        """단일 크롭 판정을 반환한다. 지연은 최초 모델 로드 시간을 제외한다."""
        self.load()
        return super().classify_crop(image_bgr, hint)

    def _predict(self, image: Image.Image, hint: str) -> tuple[str, float | None]:
        """생성된 토큰만 디코딩하고 비특수 토큰의 확률 기하평균을 산출한다."""
        import torch

        if self._backend is None:
            raise RuntimeError("SmolVLM2 가중치가 로드되지 않았습니다.")
        processor, model = self._backend
        prompt = SMOLVLM2_PROMPT if not hint else f"Context: {hint}\n{SMOLVLM2_PROMPT}"
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt},
        ]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        # 이미 잘라낸 물체 전체를 한 번에 본다. 작은 크롭을 2048px로 키워 타일 분할하지 않는다.
        inputs = processor(images=[image], text=text, do_image_splitting=False,
                           return_tensors="pt").to(self.device, model.dtype)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=8,
                return_dict_in_generate=True, output_scores=True,
            )
            tokens = generated.sequences[0, inputs.input_ids.shape[1]:]
            special = set(processor.tokenizer.all_special_ids)
            token_ids = tokens.tolist()
            visible_steps = [i for i, token_id in enumerate(token_ids) if token_id not in special]
            confidence = None
            if visible_steps:
                scores = torch.cat([generated.scores[i] for i in visible_steps]).float()
                selected = tokens[visible_steps].unsqueeze(1)
                confidence = scores.log_softmax(dim=-1).gather(1, selected).mean().exp().item()
            raw = processor.tokenizer.decode(token_ids, skip_special_tokens=True)
            if self.device == "mps":
                torch.mps.synchronize()
        return raw, confidence


class VisionBridge:
    """YOLO v10 기본 모델 + live_map JSON 파서 + 선택 VLM 2단 보강."""

    def __init__(
        self,
        yolo_weights: Optional[Path] = None,
        vlm_classifier: Optional[MaterialJudge] = None,
        vlm_conf_threshold: float | None = None,
        vlm_policy: VLMPolicy | None = None,
        vlm_backend: str | None = None,
        clip_model: str | None = None,
    ):
        self.yolo_weights = Path(yolo_weights or default_yolo_weights())
        self.vlm_classifier: Optional[MaterialJudge] = vlm_classifier
        if vlm_conf_threshold is None:
            vlm_conf_threshold = float(load_json_config("vision.json")["vlm_yolo_conf_threshold"])
        self.vlm_conf_threshold = vlm_conf_threshold
        # 재질 VLM 결합 정책(legacy|card|consensus). 미지정이면 vision.json(기본 legacy)을 따른다.
        if vlm_policy is None:
            vlm_policy = load_json_config("vision.json")["vlm_policy"]
        if vlm_policy not in VLM_POLICIES:
            raise ValueError(f"알 수 없는 VLM 결합 정책: {vlm_policy!r} (가능: {list(VLM_POLICIES)})")
        self.vlm_policy: VLMPolicy = vlm_policy
        self.vlm_backend: str | None = vlm_backend
        self.clip_model: str | None = clip_model
        self._model = None
        self._task_spec = load_task_spec()

    def ensure_vlm_classifier(self) -> MaterialJudge:
        """정책에 맞는 재질 판정기를 지연 생성한다. 가중치 로드는 첫 판정 또는 `load()`에서 한다."""
        if self.vlm_classifier is None:
            model_directory = load_json_config("vision.json")["vlm_model_directory"]
            self.vlm_classifier = build_vlm_classifier(
                self.vlm_policy,
                MODELS_DIR / model_directory,
                backend=self.vlm_backend,
                clip_model=self.clip_model,
            )
        return self.vlm_classifier

    def classify_with_fallback(
        self,
        image_bgr: CropImage,
        yolo_label: MaterialLabel,
        yolo_confidence: float,
        *,
        test2: bool = False,
        hint: str = "",
    ) -> VLMResult:
        """Test 2 또는 YOLO 저신뢰·미지 라벨이면 기본 Qwen으로 재판정한다.

        YOLO 경로 지연 0은 새 추론이 없음을 뜻한다. VLM 장애는 숨기지 않는다.
        """
        if (self.vlm_policy != "open_world_logit" and not test2 and yolo_label != "other"
                and self.vlm_conf_threshold <= yolo_confidence <= 1):
            return VLMResult(yolo_label, None, yolo_confidence, 0.0, "yolo_v10")
        return self.ensure_vlm_classifier().classify_crop(image_bgr, hint)

    def load_yolo(self):
        """YOLO v10 가중치를 지연 로드한다."""
        if self._model is None:
            if not self.yolo_weights.is_file():
                raise FileNotFoundError(f"YOLO 모델 없음: {self.yolo_weights}")
            from ultralytics import YOLO

            self._model = YOLO(str(self.yolo_weights))
        return self._model

    @staticmethod
    def parse_live_map(latest_json_path: Path) -> List[DetectedObject]:
        """`latest.json` 스냅샷에서 유효 물체 목록을 읽는다."""
        data = json.loads(Path(latest_json_path).read_text(encoding="utf-8"))
        out: List[DetectedObject] = []
        for idx, obj in enumerate(data.get("objects", [])):
            mat = str(obj.get("material", "other"))
            if mat not in ("paper", "vinyl", "plastic", "other"):
                continue
            w = float(obj.get("width_cm") or obj.get("w_cm") or 5.0)
            l = float(obj.get("length_cm") or obj.get("l_cm") or 5.0)
            h = float(obj.get("height_cm") or 5.0)
            x_val = obj["x_cm"] if "x_cm" in obj else obj["x"]
            y_val = obj["y_cm"] if "y_cm" in obj else obj["y"]
            out.append(
                DetectedObject(
                    track_id=int(obj.get("track_id", idx)),
                    material=mat,
                    confidence=float(obj.get("confidence", obj.get("conf", 0.0))),
                    x_cm=float(x_val),
                    y_cm=float(y_val),
                    width_cm=w,
                    length_cm=l,
                    height_cm=h,
                    source=str(data.get("source", "yolo_v10")),
                    posture=str(obj.get("posture", "unknown")),
                    grasp_yaw_deg=float(obj.get("grasp_yaw_deg", 0.0)),
                    known_object=str(obj.get("known_object") or ""),
                    kind=str(obj.get("kind") or ""),
                )
            )
        return out

    def task_prompt_for(self, material: str) -> str:
        """SmolVLA용 표준 자연어 지시문을 반환한다."""
        objs = self._task_spec["small_set_objects"]
        if material not in objs:
            raise ValueError(f"알 수 없는 재질: {material}")
        return str(objs[material]["prompt_en"])
