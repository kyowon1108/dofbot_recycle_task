"""VLA 학습용 카메라 흔들림·모션블러·조명·관절 상태 노이즈(Variation / Domain Randomization) 모듈.

설계 근거:
1. 온라인 증강 (`AUG_PRESETS`): `lerobot 0.6.1/0.7.0`의 `ImageTransformsConfig`와 호환되는
   `RandomAffine`, `RandomPerspective`, `MotionBlur`, `GaussianNoise`, `ColorJitter`,
   `GammaCorrection`, `RandomShadow`, `CoarseDropout`, `JPEGCompression` 조합.
   - 좌우/상하 반전은 로봇 베이스/좌우 색종이 기하를 깨뜨리므로 금지한다.
   - `hue` 변화는 파란/초록/주황 색종이 의미 보존을 위해 ±0.02 이내로 제한한다.
2. 오프라인 물리 연동 증강 (`augment_episode_slice`):
   - 서보 이동 명령(`||action[t] - state[t]||`)과 관절 속도(`||Δstate[t]||`)에 지수 감쇠 잔여 진동
     (`decay=0.55`)을 적용한 motion envelope에 비례해 프레임별 카메라 흔들림과 방향성 모션블러를 가한다.
   - 리본(top) 카메라는 아치 고정형이라 약한 흔들림(±1.5° mount + ±1.0° 진동),
     손목(wrist) 카메라는 서보 직결이라 더 큰 흔들림·투시·블러(±3.0° mount + ±2.5° 진동)를 준다.
   - DART 방식(state-only noise): `observation.state`에만 작은 서보 처짐 편향(J2)과 측정 노이즈를 넣고
     `action`은 그대로 보존해 정책이 외란 복원 동작을 학습하게 한다.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------- 온라인 LeRobot 프리셋


AUG_PRESETS: Dict[str, Dict[str, Any]] = {
    "none": {
        "enable": False,
        "max_num_transforms": 1,
        "random_order": False,
        "tfs": {},
    },
    "mild": {
        "enable": True,
        "max_num_transforms": 2,
        "random_order": True,
        "tfs": {
            "affine": {
                "weight": 1.0,
                "type": "RandomAffine",
                "kwargs": {"degrees": [-2.5, 2.5], "translate": [0.025, 0.025], "scale": [0.97, 1.03]},
            },
            "motion_blur": {
                "weight": 0.9,
                "type": "MotionBlur",
                "kwargs": {"kernel_size": [3, 5]},
            },
            "brightness": {
                "weight": 1.0,
                "type": "ColorJitter",
                "kwargs": {"brightness": [0.88, 1.12]},
            },
            "contrast": {
                "weight": 1.0,
                "type": "ColorJitter",
                "kwargs": {"contrast": [0.88, 1.12]},
            },
            "gaussian_noise": {
                "weight": 0.6,
                "type": "GaussianNoise",
                "kwargs": {"std": [1.5, 6.0]},
            },
        },
    },
    "dofbot_shake": {
        "enable": True,
        "max_num_transforms": 4,
        "random_order": True,
        "tfs": {
            "affine": {
                "weight": 1.2,
                "type": "RandomAffine",
                "kwargs": {"degrees": [-4.0, 4.0], "translate": [0.04, 0.04], "scale": [0.96, 1.04]},
            },
            "perspective": {
                "weight": 0.7,
                "type": "RandomPerspective",
                "kwargs": {"distortion_scale": 0.06, "p": 1.0},
            },
            "motion_blur": {
                "weight": 1.2,
                "type": "MotionBlur",
                "kwargs": {"kernel_size": [3, 9]},
            },
            "gaussian_noise": {
                "weight": 0.7,
                "type": "GaussianNoise",
                "kwargs": {"std": [2.0, 10.0]},
            },
            "brightness": {
                "weight": 1.0,
                "type": "ColorJitter",
                "kwargs": {"brightness": [0.8, 1.2]},
            },
            "contrast": {
                "weight": 1.0,
                "type": "ColorJitter",
                "kwargs": {"contrast": [0.8, 1.2]},
            },
            "saturation": {
                "weight": 0.8,
                "type": "ColorJitter",
                "kwargs": {"saturation": [0.75, 1.25]},
            },
            "hue": {
                "weight": 0.4,
                "type": "ColorJitter",
                "kwargs": {"hue": [-0.02, 0.02]},
            },
            "gamma": {
                "weight": 0.7,
                "type": "GammaCorrection",
                "kwargs": {"gamma": [0.75, 1.33]},
            },
            "shadow": {
                "weight": 0.6,
                "type": "RandomShadow",
                "kwargs": {"opacity": [0.15, 0.35]},
            },
            "dropout": {
                "weight": 0.5,
                "type": "CoarseDropout",
                "kwargs": {"max_holes": 4, "max_height_frac": 0.06, "max_width_frac": 0.06},
            },
            "jpeg": {
                "weight": 0.5,
                "type": "JPEGCompression",
                "kwargs": {"quality": [45, 85]},
            },
        },
    },
    "strong": {
        "enable": True,
        "max_num_transforms": 5,
        "random_order": True,
        "tfs": {
            "affine": {
                "weight": 1.3,
                "type": "RandomAffine",
                "kwargs": {"degrees": [-6.0, 6.0], "translate": [0.06, 0.06], "scale": [0.94, 1.06]},
            },
            "perspective": {
                "weight": 0.9,
                "type": "RandomPerspective",
                "kwargs": {"distortion_scale": 0.09, "p": 1.0},
            },
            "motion_blur": {
                "weight": 1.3,
                "type": "MotionBlur",
                "kwargs": {"kernel_size": [3, 11]},
            },
            "gaussian_noise": {
                "weight": 0.8,
                "type": "GaussianNoise",
                "kwargs": {"std": [3.0, 14.0]},
            },
            "brightness": {
                "weight": 1.0,
                "type": "ColorJitter",
                "kwargs": {"brightness": [0.72, 1.28]},
            },
            "contrast": {
                "weight": 1.0,
                "type": "ColorJitter",
                "kwargs": {"contrast": [0.72, 1.28]},
            },
            "saturation": {
                "weight": 0.8,
                "type": "ColorJitter",
                "kwargs": {"saturation": [0.68, 1.32]},
            },
            "hue": {
                "weight": 0.4,
                "type": "ColorJitter",
                "kwargs": {"hue": [-0.025, 0.025]},
            },
            "gamma": {
                "weight": 0.7,
                "type": "GammaCorrection",
                "kwargs": {"gamma": [0.68, 1.45]},
            },
            "shadow": {
                "weight": 0.7,
                "type": "RandomShadow",
                "kwargs": {"opacity": [0.18, 0.42]},
            },
            "dropout": {
                "weight": 0.6,
                "type": "CoarseDropout",
                "kwargs": {"max_holes": 5, "max_height_frac": 0.07, "max_width_frac": 0.07},
            },
            "jpeg": {
                "weight": 0.6,
                "type": "JPEGCompression",
                "kwargs": {"quality": [35, 85]},
            },
        },
    },
}


def lerobot_aug_cli_args(preset: str = "dofbot_shake") -> List[str]:
    """`lerobot-train` CLI에 바로 전달할 `--dataset.image_transforms.*` 인자 목록을 만든다."""
    if preset not in AUG_PRESETS:
        raise ValueError(f"알 수 없는 aug preset: {preset!r} (선택 가능: {sorted(AUG_PRESETS)})")
    cfg = AUG_PRESETS[preset]
    if not cfg["enable"]:
        return ["--dataset.image_transforms.enable=false"]
    return [
        "--dataset.image_transforms.enable=true",
        f"--dataset.image_transforms.max_num_transforms={int(cfg['max_num_transforms'])}",
        f"--dataset.image_transforms.random_order={'true' if cfg['random_order'] else 'false'}",
        "--dataset.image_transforms.tfs=" + json.dumps(cfg["tfs"], separators=(",", ":")),
    ]


# ---------------------------------------------------------------- 오프라인 물리 연동 증강


@dataclass(frozen=True)
class EpisodeAugmentConfig:
    """에피소드 단위 물리 기반 카메라 흔들림 · 조명 · 상태 외란 프로필."""

    profile: str
    top_mount_deg: float
    top_mount_shift: float
    top_shake_deg: float
    top_shake_shift: float
    top_blur_max: int
    wrist_mount_deg: float
    wrist_mount_shift: float
    wrist_persp_frac: float
    wrist_shake_deg: float
    wrist_shake_shift: float
    wrist_blur_max: int
    vibration_decay: float
    brightness_range: Tuple[float, float]
    contrast_range: Tuple[float, float]
    gamma_range: Tuple[float, float]
    flicker_sigma: float
    sensor_noise_max: float
    shadow_prob: float
    shadow_opacity: Tuple[float, float]
    dropout_prob: float
    dropout_frac: float
    state_j2_bias_range: Tuple[float, float]
    state_bias_deg: float
    state_noise_deg: float
    gripper_noise_deg: float


OFFLINE_AUG_PROFILES: Dict[str, EpisodeAugmentConfig] = {
    "mild": EpisodeAugmentConfig(
        profile="mild",
        top_mount_deg=1.0,
        top_mount_shift=0.012,
        top_shake_deg=0.6,
        top_shake_shift=0.008,
        top_blur_max=3,
        wrist_mount_deg=2.0,
        wrist_mount_shift=0.02,
        wrist_persp_frac=0.025,
        wrist_shake_deg=1.5,
        wrist_shake_shift=0.022,
        wrist_blur_max=5,
        vibration_decay=0.5,
        brightness_range=(0.90, 1.10),
        contrast_range=(0.90, 1.10),
        gamma_range=(0.85, 1.18),
        flicker_sigma=0.02,
        sensor_noise_max=4.0,
        shadow_prob=0.25,
        shadow_opacity=(0.10, 0.25),
        dropout_prob=0.15,
        dropout_frac=0.045,
        state_j2_bias_range=(-0.5, 0.2),
        state_bias_deg=0.2,
        state_noise_deg=0.4,
        gripper_noise_deg=0.6,
    ),
    "dofbot_shake": EpisodeAugmentConfig(
        profile="dofbot_shake",
        top_mount_deg=1.5,
        top_mount_shift=0.02,
        top_shake_deg=1.0,
        top_shake_shift=0.015,
        top_blur_max=5,
        wrist_mount_deg=3.0,
        wrist_mount_shift=0.03,
        wrist_persp_frac=0.04,
        wrist_shake_deg=2.5,
        wrist_shake_shift=0.035,
        wrist_blur_max=9,
        vibration_decay=0.55,
        brightness_range=(0.82, 1.18),
        contrast_range=(0.82, 1.18),
        gamma_range=(0.78, 1.28),
        flicker_sigma=0.035,
        sensor_noise_max=7.0,
        shadow_prob=0.45,
        shadow_opacity=(0.15, 0.35),
        dropout_prob=0.25,
        dropout_frac=0.06,
        state_j2_bias_range=(-0.8, 0.3),
        state_bias_deg=0.3,
        state_noise_deg=0.6,
        gripper_noise_deg=0.8,
    ),
    "strong": EpisodeAugmentConfig(
        profile="strong",
        top_mount_deg=2.2,
        top_mount_shift=0.03,
        top_shake_deg=1.5,
        top_shake_shift=0.022,
        top_blur_max=7,
        wrist_mount_deg=4.2,
        wrist_mount_shift=0.045,
        wrist_persp_frac=0.06,
        wrist_shake_deg=3.6,
        wrist_shake_shift=0.05,
        wrist_blur_max=11,
        vibration_decay=0.6,
        brightness_range=(0.74, 1.26),
        contrast_range=(0.75, 1.25),
        gamma_range=(0.70, 1.40),
        flicker_sigma=0.05,
        sensor_noise_max=10.0,
        shadow_prob=0.55,
        shadow_opacity=(0.20, 0.42),
        dropout_prob=0.35,
        dropout_frac=0.075,
        state_j2_bias_range=(-1.1, 0.4),
        state_bias_deg=0.45,
        state_noise_deg=0.85,
        gripper_noise_deg=1.0,
    ),
}

# hardware.py / kinematics.py 안전 여유 내의 관절 클리핑 범위
_STATE_LOW = np.array([0.0, 0.0, -25.0, 0.0, 0.0, 10.0], dtype=np.float32)
_STATE_HIGH = np.array([180.0, 180.0, 170.0, 170.0, 270.0, 165.0], dtype=np.float32)


def compute_motion_envelope(states: np.ndarray, actions: np.ndarray, *, decay: float = 0.55) -> np.ndarray:
    """서보 목표 오차와 관절 속도로 프레임별 진동 강도(0~1)를 계산한다(감쇠 잔진동 포함)."""
    st = np.asarray(states, dtype=np.float32)
    act = np.asarray(actions, dtype=np.float32)
    t_len = len(st)
    if t_len == 0:
        return np.zeros((0,), dtype=np.float32)

    err = np.max(np.abs(act[:, :5] - st[:, :5]), axis=1) / 12.0
    vel = np.zeros(t_len, dtype=np.float32)
    if t_len > 1:
        vel[1:] = np.max(np.abs(st[1:, :5] - st[:-1, :5]), axis=1) / 6.0
    inst = np.clip(np.maximum(err, vel), 0.0, 1.0)

    env = np.empty(t_len, dtype=np.float32)
    prev = 0.0
    for i in range(t_len):
        val = max(float(inst[i]), decay * prev)
        env[i] = val
        prev = val
    return env


def _directional_blur(img: np.ndarray, kernel_size: int, angle_deg: float) -> np.ndarray:
    if kernel_size < 3:
        return img
    k = kernel_size if kernel_size % 2 == 1 else kernel_size - 1
    rad = math.radians(angle_deg)
    radius = k // 2
    pos = np.linspace(-radius, radius, k)
    xs = np.clip(np.round(pos * math.cos(rad)).astype(int) + radius, 0, k - 1)
    ys = np.clip(np.round(pos * math.sin(rad)).astype(int) + radius, 0, k - 1)
    kern = np.zeros((k, k), dtype=np.float32)
    kern[ys, xs] = 1.0
    s = float(kern.sum())
    if s > 0:
        kern /= s
    return cv2.filter2D(img, -1, kern, borderType=cv2.BORDER_REPLICATE)


def _warp_camera_frame(
    img: np.ndarray,
    *,
    angle_deg: float,
    dx_px: float,
    dy_px: float,
    scale: float,
    persp_matrix: Optional[np.ndarray],
    blur_len: int,
    blur_angle_deg: float,
) -> np.ndarray:
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle_deg), float(scale))
    mat[0, 2] += float(dx_px)
    mat[1, 2] += float(dy_px)
    out = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if persp_matrix is not None:
        out = cv2.warpPerspective(out, persp_matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if blur_len >= 3:
        out = _directional_blur(out, blur_len, blur_angle_deg)
    return out


def _apply_photometric_and_occlusion(
    img_u8: np.ndarray,
    *,
    brightness: float,
    contrast: float,
    gamma: float,
    noise_std: float,
    shadow_band: Optional[Tuple[int, int, float]],
    cutout_box: Optional[Tuple[int, int, int, int]],
    rng: np.random.Generator,
) -> np.ndarray:
    arr = img_u8.astype(np.float32) / 255.0
    if gamma != 1.0:
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma)
    arr = (arr - 0.5) * contrast + 0.5
    arr = arr * brightness

    if shadow_band is not None:
        x0, x1, opacity = shadow_band
        arr[:, x0:x1, :] *= opacity

    if cutout_box is not None:
        y0, y1, x0, x1 = cutout_box
        arr[y0:y1, x0:x1, :] = 0.08

    if noise_std > 0.0:
        arr += rng.normal(0.0, noise_std / 255.0, size=arr.shape).astype(np.float32)

    return np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)


def augment_episode_slice(
    states: np.ndarray,
    actions: np.ndarray,
    top_frames: Sequence[np.ndarray],
    wrist_frames: Sequence[np.ndarray],
    *,
    profile: str = "dofbot_shake",
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
    """에피소드 1개 분량(top/wrist 프레임 + state/action)에 물리 연동 카메라 흔들림 변형을 가한다.

    주의: `action`은 절대 변조하지 않고 `observation.state`에만 서보 오차·노이즈를 주입한다(DART 규칙).
    """
    if profile not in OFFLINE_AUG_PROFILES:
        raise ValueError(f"알 수 없는 오프라인 프로필: {profile!r} (선택 가능: {sorted(OFFLINE_AUG_PROFILES)})")
    cfg = OFFLINE_AUG_PROFILES[profile]
    gen = rng if rng is not None else np.random.default_rng(seed if seed is not None else 42)

    st = np.asarray(states, dtype=np.float32)
    act = np.asarray(actions, dtype=np.float32)
    t_len = len(st)
    if len(act) != t_len or len(top_frames) != t_len or len(wrist_frames) != t_len:
        raise ValueError("states/actions/top_frames/wrist_frames 길이가 일치해야 합니다.")

    env = compute_motion_envelope(st, act, decay=cfg.vibration_decay)

    # 에피소드 단위 고정 장착 오차 + 조명 분위기
    top_mount_angle = float(gen.uniform(-cfg.top_mount_deg, cfg.top_mount_deg))
    top_mount_shift = (float(gen.uniform(-cfg.top_mount_shift, cfg.top_mount_shift)),
                       float(gen.uniform(-cfg.top_mount_shift, cfg.top_mount_shift)))
    top_scale = float(gen.uniform(0.985, 1.015))

    wrist_mount_angle = float(gen.uniform(-cfg.wrist_mount_deg, cfg.wrist_mount_deg))
    wrist_mount_shift = (float(gen.uniform(-cfg.wrist_mount_shift, cfg.wrist_mount_shift)),
                         float(gen.uniform(-cfg.wrist_mount_shift, cfg.wrist_mount_shift)))
    wrist_scale = float(gen.uniform(0.97, 1.03))

    ep_bright = float(gen.uniform(*cfg.brightness_range))
    ep_contrast = float(gen.uniform(*cfg.contrast_range))
    ep_gamma = float(math.exp(gen.uniform(math.log(cfg.gamma_range[0]), math.log(cfg.gamma_range[1]))))
    ep_noise = float(gen.uniform(0.5, cfg.sensor_noise_max))

    # wrist 투시 미세 뒤틀림 (에피소드마다 1회 생성)
    h_w, w_w = wrist_frames[0].shape[:2] if t_len else (240, 320)
    src_quad = np.array([[0, 0], [w_w - 1, 0], [w_w - 1, h_w - 1], [0, h_w - 1]], dtype=np.float32)
    jitter_w = cfg.wrist_persp_frac * min(w_w, h_w)
    dst_quad = src_quad + gen.uniform(-jitter_w, jitter_w, size=(4, 2)).astype(np.float32)
    wrist_persp = cv2.getPerspectiveTransform(src_quad, dst_quad)

    # 에피소드 그림자 밴드 (선택)
    h_t, w_t = top_frames[0].shape[:2] if t_len else (240, 320)
    top_shadow = None
    if float(gen.random()) < cfg.shadow_prob:
        bw = max(8, int(w_t * float(gen.uniform(0.18, 0.42))))
        x0 = int(gen.integers(0, max(1, w_t - bw)))
        dark = float(1.0 - gen.uniform(*cfg.shadow_opacity))
        top_shadow = (x0, x0 + bw, dark)

    # DART: state에만 편향 + 노이즈 주입, action은 유지
    j2_bias = float(gen.uniform(*cfg.state_j2_bias_range))
    ep_bias = gen.uniform(-cfg.state_bias_deg, cfg.state_bias_deg, size=(6,)).astype(np.float32)
    ep_bias[1] += j2_bias
    step_noise = gen.normal(0.0, cfg.state_noise_deg, size=(t_len, 6)).astype(np.float32)
    step_noise[:, 5] = gen.normal(0.0, cfg.gripper_noise_deg, size=(t_len,)).astype(np.float32)
    aug_states = np.clip(st + ep_bias[None, :] + step_noise, _STATE_LOW, _STATE_HIGH).astype(np.float32)
    aug_actions = act.copy()

    aug_top: List[np.ndarray] = []
    aug_wrist: List[np.ndarray] = []
    max_top_blur = 0
    max_wrist_blur = 0

    for i in range(t_len):
        m = float(env[i])
        top_img = np.asarray(top_frames[i], dtype=np.uint8)
        wrist_img = np.asarray(wrist_frames[i], dtype=np.uint8)
        ht, wt = top_img.shape[:2]
        hw, ww = wrist_img.shape[:2]

        # motion intensity 에 비례해 진동 각도/시프트/모션블러 확대
        t_amp = 0.25 + 0.75 * m
        t_ang = top_mount_angle + float(gen.uniform(-cfg.top_shake_deg, cfg.top_shake_deg)) * t_amp
        t_dx = (top_mount_shift[0] + float(gen.uniform(-cfg.top_shake_shift, cfg.top_shake_shift)) * t_amp) * wt
        t_dy = (top_mount_shift[1] + float(gen.uniform(-cfg.top_shake_shift, cfg.top_shake_shift)) * t_amp) * ht
        t_blur = int(round(m * cfg.top_blur_max))
        if t_blur >= 3 and t_blur % 2 == 0:
            t_blur -= 1
        max_top_blur = max(max_top_blur, t_blur)

        w_amp = 0.2 + 0.8 * m
        w_ang = wrist_mount_angle + float(gen.uniform(-cfg.wrist_shake_deg, cfg.wrist_shake_deg)) * w_amp
        w_dx = (wrist_mount_shift[0] + float(gen.uniform(-cfg.wrist_shake_shift, cfg.wrist_shake_shift)) * w_amp) * ww
        w_dy = (wrist_mount_shift[1] + float(gen.uniform(-cfg.wrist_shake_shift, cfg.wrist_shake_shift)) * w_amp) * hw
        w_blur = int(round(m * cfg.wrist_blur_max))
        if w_blur >= 3 and w_blur % 2 == 0:
            w_blur -= 1
        max_wrist_blur = max(max_wrist_blur, w_blur)

        top_warped = _warp_camera_frame(
            top_img,
            angle_deg=t_ang,
            dx_px=t_dx,
            dy_px=t_dy,
            scale=top_scale,
            persp_matrix=None,
            blur_len=t_blur,
            blur_angle_deg=float(gen.uniform(0.0, 360.0)),
        )
        wrist_warped = _warp_camera_frame(
            wrist_img,
            angle_deg=w_ang,
            dx_px=w_dx,
            dy_px=w_dy,
            scale=wrist_scale,
            persp_matrix=wrist_persp,
            blur_len=w_blur,
            blur_angle_deg=float(gen.uniform(0.0, 360.0)),
        )

        flicker = float(np.clip(1.0 + gen.normal(0.0, cfg.flicker_sigma), 0.85, 1.15))
        cutout_w = None
        if float(gen.random()) < cfg.dropout_prob:
            ch = max(4, int(hw * float(gen.uniform(0.025, cfg.dropout_frac))))
            cw = max(4, int(ww * float(gen.uniform(0.025, cfg.dropout_frac))))
            cy = int(gen.integers(0, max(1, hw - ch)))
            cx = int(gen.integers(0, max(1, ww - cw)))
            cutout_w = (cy, cy + ch, cx, cx + cw)

        aug_top.append(
            _apply_photometric_and_occlusion(
                top_warped,
                brightness=ep_bright * flicker,
                contrast=ep_contrast,
                gamma=ep_gamma,
                noise_std=ep_noise * 0.8,
                shadow_band=top_shadow,
                cutout_box=None,
                rng=gen,
            )
        )
        aug_wrist.append(
            _apply_photometric_and_occlusion(
                wrist_warped,
                brightness=ep_bright * flicker,
                contrast=ep_contrast,
                gamma=ep_gamma,
                noise_std=ep_noise,
                shadow_band=None,
                cutout_box=cutout_w,
                rng=gen,
            )
        )

    meta = {
        "profile": cfg.profile,
        "motion_mean": round(float(env.mean()), 4) if t_len else 0.0,
        "motion_max": round(float(env.max()), 4) if t_len else 0.0,
        "top_mount_deg": round(top_mount_angle, 3),
        "wrist_mount_deg": round(wrist_mount_angle, 3),
        "max_top_blur_px": max_top_blur,
        "max_wrist_blur_px": max_wrist_blur,
        "ep_brightness": round(ep_bright, 3),
        "ep_gamma": round(ep_gamma, 3),
        "state_j2_bias_deg": round(j2_bias, 3),
    }
    return aug_states, aug_actions, aug_top, aug_wrist, meta
