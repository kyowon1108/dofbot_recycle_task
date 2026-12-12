"""레거시 백엔드 격리 패키지 (`openworld` 풀 스택 · 구 생성형 `vlm`).

2026-12-10 기준 Task 1(`yolo` v12 + Latent v3.1) 및 Task 2(`yolo_clip` + 순수 CLIP)로 앞단을 전환하면서,
MoGe-2/SAM2.1/SelfCalDINO 풀 OpenWorld 스택과 Qwen VLM 스택을 이 패키지로 이관했다.
기존 import 경로에는 호환 shim을 남겨 롤백 및 회귀 테스트를 유지한다.
"""
