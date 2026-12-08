"""M4 Pro MPS용 SmolVLA / ACT 추론 래퍼 + 안전 게이트 연동.

`lerobot 0.6.1` 또는 `0.7.0` 환경에서 학습된 체크포인트를 불러오고,
SmolVLA 카메라 키(`top -> camera1`, `wrist -> camera2`) 매핑 및 `safety.check_pose()`
안전 게이트를 통과한 관절 명령만 반환한다.
실행 환경: Mac Python 3.12 (MPS).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from .safety import Obstacle, SafetyReport, check_pose, check_segment


def _ensure_smolvla_compat() -> None:
    """`lerobot 0.6.1` + `transformers 5.x` + 비-smolvla venv 호환 패치(멱등).

    1. `num2words` 미설치 venv에서 `SmolVLMProcessor.__init__`가 실패하지 않도록
       최소 폴백을 채운다(SmolVLA는 `processor.tokenizer`만 사용).
    2. `transformers 5.x`의 `DynamicCache.crop(tokens_to_remove)`은 양수를 거부하므로,
       `lerobot 0.6.1` `VLAFlowMatching.denoise_step`의 `crop(prefix_len)` 호출이
       prefix 이후로 늘어난 self-attention 캐시 층만 `[:prefix_len]`로 되돌리도록 보정한다.
    """
    try:
        import transformers.models.smolvlm.processing_smolvlm as _smolvlm_proc

        if getattr(_smolvlm_proc, "num2words", None) is None:
            _smolvlm_proc.num2words = lambda n, **kw: str(n)
    except ImportError:
        pass

    try:
        from transformers.cache_utils import DynamicCache

        if not getattr(DynamicCache.crop, "_dofbot_compat_patched", False):
            _orig_crop = DynamicCache.crop

            def _compat_crop(self: Any, max_length_or_neg: int) -> None:
                if max_length_or_neg > 0 and hasattr(self, "layers"):
                    for layer in self.layers:
                        if (
                            getattr(layer, "is_initialized", False)
                            and layer.get_seq_length() > max_length_or_neg
                        ):
                            layer.keys = layer.keys[..., :max_length_or_neg, :]
                            layer.values = layer.values[..., :max_length_or_neg, :]
                    return None
                return _orig_crop(self, max_length_or_neg)

            _compat_crop._dofbot_compat_patched = True  # type: ignore[attr-defined]
            DynamicCache.crop = _compat_crop  # type: ignore[method-assign]
    except ImportError:
        pass


def _to_chw_float_tensor(image: Any) -> Any:
    """PIL Image / numpy 배열 / torch Tensor를 `(3, H, W)` float32 `[0, 1]` Tensor로 정규화한다."""
    import numpy as np
    import torch

    is_hwc_hint = False
    if isinstance(image, torch.Tensor):
        t = image.detach()
    else:
        if hasattr(image, "convert") and hasattr(image, "size"):  # PIL.Image.Image
            image = np.asarray(image.convert("RGB"), dtype=np.uint8)
            is_hwc_hint = True
        arr = np.asarray(image)
        if arr.ndim in (3, 4) and arr.shape[-1] in (1, 3, 4):
            is_hwc_hint = True
        if not arr.flags.writeable or not arr.flags.c_contiguous:
            arr = np.array(arr, copy=True, order="C")
        t = torch.from_numpy(arr)

    if t.ndim == 4:
        if t.shape[0] != 1:
            raise ValueError(f"배치 크기 1만 지원합니다: {tuple(t.shape)}")
        t = t.squeeze(0)
    if t.ndim != 3:
        raise ValueError(f"이미지는 3차원 (C,H,W) 또는 (H,W,C)여야 합니다: {tuple(t.shape)}")

    # 채널 위치 판별: (H, W, 3) -> (3, H, W)
    if (is_hwc_hint and t.shape[-1] == 3) or (t.shape[0] != 3 and t.shape[-1] == 3):
        t = t.permute(2, 0, 1)
    elif t.shape[0] != 3:
        raise ValueError(f"RGB 3채널 이미지가 필요합니다: {tuple(t.shape)}")

    if not t.is_floating_point():
        t = t.to(dtype=torch.float32) / 255.0
    else:
        t = t.to(dtype=torch.float32)
    return t


@dataclass(frozen=True)
class PolicyActionResult:
    """VLA 추론 결과 + 안전 게이트 판정."""

    raw_action_deg: Tuple[float, ...]
    safe: bool
    safety_report: SafetyReport


class VLARunner:
    """학습된 ACT / SmolVLA 체크포인트를 M4 Pro MPS에서 추론한다."""

    RENAME_MAP = {
        "observation.images.top": "observation.images.camera1",
        "observation.images.wrist": "observation.images.camera2",
    }

    def __init__(
        self,
        ckpt_dir: Path,
        *,
        device: str = "mps",
        profile: str = "conservative",
        policy_type: str = "auto",
    ):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = device
        self.profile = profile
        self.policy_type = policy_type
        self._config: Any = None
        self._policy: Any = None
        self._pre: Any = None
        self._post: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._policy is not None

    @property
    def config(self) -> Any:
        return self._config

    @property
    def n_action_steps(self) -> Optional[int]:
        return getattr(self._config, "n_action_steps", None) if self._config is not None else None

    @property
    def chunk_size(self) -> Optional[int]:
        return getattr(self._config, "chunk_size", None) if self._config is not None else None

    @property
    def action_queue_len(self) -> int:
        queues = getattr(self._policy, "_queues", None)
        if isinstance(queues, dict) and "action" in queues:
            return len(queues["action"])
        return 0

    def load(self) -> None:
        """체크포인트와 전/후처리기를 로드한다(`lerobot 0.6.1` / `0.7.0` 호환)."""
        if not self.ckpt_dir.exists():
            raise FileNotFoundError(f"체크포인트 없음: {self.ckpt_dir}")
        import torch

        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS 장치를 사용할 수 없습니다.")

        _ensure_smolvla_compat()
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        cfg = PreTrainedConfig.from_pretrained(str(self.ckpt_dir))
        cfg.device = self.device
        self._config = cfg
        self._policy = (
            get_policy_class(cfg.type)
            .from_pretrained(str(self.ckpt_dir), config=cfg)
            .to(self.device)
            .eval()
        )
        self._pre, self._post = make_pre_post_processors(
            cfg,
            pretrained_path=str(self.ckpt_dir),
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )

    def reset(self) -> None:
        if self._policy is not None:
            self._policy.reset()

    def _should_rename_cameras(self, use_rename_map: Optional[bool]) -> bool:
        if use_rename_map is not None:
            return bool(use_rename_map)
        cfg = self._config
        if cfg is not None:
            feats = getattr(cfg, "input_features", None) or {}
            if "observation.images.camera1" in feats and "observation.images.top" not in feats:
                return True
            if "observation.images.top" in feats:
                return False
            return getattr(cfg, "type", "") == "smolvla"
        return self.policy_type != "act"

    def _build_obs(
        self,
        *,
        state_deg: Sequence[float],
        top_image: Any,
        wrist_image: Any,
        task_prompt: str,
        use_rename_map: Optional[bool] = None,
    ) -> Dict[str, Any]:
        import torch

        if len(state_deg) < 6:
            raise ValueError(f"6축 관절 상태가 필요합니다(입력 길이: {len(state_deg)})")

        rename = self._should_rename_cameras(use_rename_map)
        top_key = self.RENAME_MAP["observation.images.top"] if rename else "observation.images.top"
        wrist_key = self.RENAME_MAP["observation.images.wrist"] if rename else "observation.images.wrist"
        return {
            "observation.state": torch.tensor([float(v) for v in state_deg[:6]], dtype=torch.float32),
            top_key: _to_chw_float_tensor(top_image),
            wrist_key: _to_chw_float_tensor(wrist_image),
            "task": task_prompt,
        }

    def infer_action(
        self,
        *,
        state_deg: Sequence[float],
        top_image: Any,
        wrist_image: Any,
        task_prompt: str,
        use_rename_map: Optional[bool] = None,
    ) -> Tuple[float, ...]:
        """단일 관측으로부터 다음 6축 행동(deg)을 추론한다(안전 게이트 미적용)."""
        if self._policy is None:
            self.load()
        import torch

        obs = self._build_obs(
            state_deg=state_deg,
            top_image=top_image,
            wrist_image=wrist_image,
            task_prompt=task_prompt,
            use_rename_map=use_rename_map,
        )
        with torch.inference_mode():
            batch = self._pre(obs)
            raw = self._post(self._policy.select_action(batch))
            return tuple(round(float(v), 3) for v in raw.flatten()[:6])

    def predict_chunk(
        self,
        *,
        state_deg: Sequence[float],
        top_image: Any,
        wrist_image: Any,
        task_prompt: str,
        use_rename_map: Optional[bool] = None,
    ) -> Tuple[Tuple[float, ...], ...]:
        """단일 관측으로부터 전체 action chunk(`(chunk_size, 6)`)를 추론한다."""
        if self._policy is None:
            self.load()
        import torch

        obs = self._build_obs(
            state_deg=state_deg,
            top_image=top_image,
            wrist_image=wrist_image,
            task_prompt=task_prompt,
            use_rename_map=use_rename_map,
        )
        with torch.inference_mode():
            batch = self._pre(obs)
            chunk = self._post(self._policy.predict_action_chunk(batch))
            if chunk.ndim == 3:
                chunk = chunk[0]
            return tuple(tuple(round(float(v), 3) for v in row[:6]) for row in chunk)

    def step(
        self,
        *,
        state_deg: Sequence[float],
        top_image: Any,
        wrist_image: Any,
        task_prompt: str,
        neighbors: Sequence[Obstacle] = (),
        use_rename_map: Optional[bool] = None,
    ) -> PolicyActionResult:
        """단일 관측으로부터 다음 6축 행동을 추론하고 안전 게이트를 통과시킨다."""
        act = self.infer_action(
            state_deg=state_deg,
            top_image=top_image,
            wrist_image=wrist_image,
            task_prompt=task_prompt,
            use_rename_map=use_rename_map,
        )

        # 안전 게이트: 목표 자세와 현재->목표 짧은 구간 모두 검사
        rep_pose = check_pose(act, neighbors=neighbors, profile=self.profile)
        if not rep_pose.ok:
            return PolicyActionResult(act, False, rep_pose)
        rep_seg = check_segment(state_deg[:6], act, neighbors=neighbors, steps=11, profile=self.profile)
        return PolicyActionResult(act, rep_seg.ok, rep_seg)
