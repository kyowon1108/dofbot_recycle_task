# 레거시 모듈 이관 안내 (`src/dofbot_hybrid/legacy/`)

2026-12-10 `feat/fast-yolo-clip-task12` 전환으로 앞단 표준을 **YOLO v12 + Latent v3.1 (Task 1)** 및 **`yolo_clip` + 순수 CLIP(SigLIP2 / OpenAI CLIP, Task 2)**으로 교체함에 따라, 무겁고 느린 풀 OpenWorld 스택과 생성형 Qwen VLM 스택을 `legacy/`로 격리했다.

## 이관 모듈 맵
- **`legacy/openworld/`**: `moge_surface.py`, `open_world_engine.py`, `anomaly_fg.py`, `object_splitter.py`
  - 참고: `yolo_clip`과 대시보드에서 직접 사용하는 `yoloe_sam_backend.py`, `arm_masker.py`, `ghost_filter.py`, `nadir_geometry.py`, `tuning.py`, `camera_drift.py`, `camera_checkpoint.py`, `extrinsic_geometry.py`, `ribbon_pose_store.py`는 `src/dofbot_hybrid/perception/`에 그대로 유지된다.
- **`legacy/vlm/`**: `qwen_material_classifier.py`, `qwen3_mlx_classifier.py`, `qwen3_mlx_worker.py`, `qwen_state_judge.py`, `vlm_ood_router.py`, `vlm_visual_prompt.py`

## 롤백 방법
- Task 1/2 구 앞단 롤백: `scripts/run_real_round.py --approved --proposal-backend hybrid` (또는 `configs/vision.json` `proposal_backend`를 `"hybrid"`로 복원)
- 구 VLM 판정기 롤백: `configs/vision.json` `vlm_backend`를 `"qwen3_mlx_8b"` / `"qwen25_3b"`로, `siglip2_judge.enabled`를 `false` 또는 `fallback_backend`를 `"qwen3_mlx_8b"`로 복원
- 기존 import 경로(`dofbot_hybrid.perception.open_world_engine`, `dofbot_hybrid.qwen3_mlx_classifier` 등)는 `sys.modules` 호환 shim으로 계속 동작한다.
