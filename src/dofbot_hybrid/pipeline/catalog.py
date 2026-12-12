"""실행과 발표용 설명이 공유하는 단계·정책 메타데이터. 표준 라이브러리만 사용한다."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StageInfo:
    stage_id: str
    name: str


PERCEPTION = StageInfo("perception", "인식")
MATERIAL = StageInfo("material", "재질 판정")
SELECTION = StageInfo("selection", "대상 선택")
GRASP = StageInfo("grasp", "파지 계획")
PLACEMENT = StageInfo("placement", "놓기 계획")
EXECUTION = StageInfo("execution", "실행")
VERIFICATION = StageInfo("verification", "확인")
STAGES = (PERCEPTION, MATERIAL, SELECTION, GRASP, PLACEMENT, EXECUTION, VERIFICATION)


@dataclass(frozen=True, slots=True)
class Policy:
    policy_id: str
    stage: StageInfo
    name: str
    description: str
    config: str
    key: str
    basis_key: str


BACKEND = Policy("detect.backend", PERCEPTION, "검출 백엔드", "실기에서 해석된 제안 백엔드를 사용한다.",
                 "vision.json", "proposal_backend", "open_world_perception._basis")
LATENT = Policy("detect.latent", PERCEPTION, "잠재 증거", "유효 모드와 검출 시 이미 얻은 잠재 증거를 남긴다.",
                "vision.json", "latent.mode", "latent._basis")
STATIONARY = Policy("detect.stationary", PERCEPTION, "정지 프레임 재사용", "기존 캐시 결과로 재사용 또는 새 촬영을 결정한다.",
                    "sheets_5cm.json", "posture_history.decision_frames", "posture_history._decision_frames_basis")
REJUDGE = Policy("material.rejudge", MATERIAL, "재질 재판정", "저신뢰 또는 latent 이견의 기존 판정·재사용 사유를 남긴다.",
                 "vision.json", "vlm_override", "_vlm_override_basis")
PLASTIC_VETO = Policy("material.plastic_veto", MATERIAL, "플라스틱 하향 차단", "YOLO plastic의 paper/vinyl 재라벨을 거부한다.",
                      "vision.json", "latent_vlm_escalation.enabled", "latent_vlm_escalation._basis")
HOLD_OTHER = Policy("material.hold_other", MATERIAL, "명시적 other 보류", "기존 정책에서 명시적 other면 집기 후보에서 보류한다.",
                    "vision.json", "latent_vlm_escalation.hold_demoted_other", "latent_vlm_escalation._basis")
SHEET_PRIORITY = Policy("select.sheet_priority", SELECTION, "색종이 점유와 우선 회수", "자기 색종이 완료는 제외하고 다른 색종이 점유를 우선 회수한다.",
                        "orchestrator.json", "on_sheet_margin_cm", "on_sheet_basis")
RANK = Policy("select.rank", SELECTION, "최종 후보 순서", "기존 정렬 결과에 판 기억과 실기 재질 필터를 적용한다.",
              "orchestrator.json", "meridian_blocking.enabled", "meridian_blocking.basis")
STRATEGY = Policy("grasp.strategy", GRASP, "파지 전략", "최초로 놓기와 안전 검사까지 통과한 파지 계획을 고른다.",
                  "orchestrator.json", "flat_pouch_edge_pinch.enabled", "flat_pouch_edge_pinch._basis")
PROFILE = Policy("grasp.profile", GRASP, "프로필 폴백", "기존 IK 실패/허공 파지 폴백과 서버 검사 결과를 따른다.",
                 "orchestrator.json", "profile_fallbacks", "profile_fallbacks_basis")
OUTER_PAPER = Policy("grasp.outer_paper", GRASP, "외곽 종이 위임", "불안정한 파지는 기존 예외의 사유에 따라 내향 끌기로 위임한다.",
                     "orchestrator.json", "pull_into_workspace.target_radius_cm", "pull_into_workspace.basis")
REPOSITION = Policy("grasp.reposition", GRASP, "비파지 전이", "거리·재질·시간·횟수의 기존 허용 결과와 선택된 방법을 남긴다.",
                    "orchestrator.json", "pull_into_workspace.min_remaining_s", "pull_into_workspace.basis")
ADJACENT = Policy("place.adjacent", PLACEMENT, "점유 또는 충돌 시 인접 놓기", "최종 놓기 방식이 점유 인접인지 충돌 대안인지 구분한다.",
                  "sheets_5cm.json", "bins", "_mode_basis")
COMPENSATE = Policy("place.compensate", PLACEMENT, "편심 역보정", "최종 놓기 결과의 TCP 목표와 예측 물체 중심을 구분한다.",
                    "arm_limits.json", "tip_corr_cm", "_tip_corr_basis")
DEADLINE = Policy("exec.deadline", EXECUTION, "판 한도와 마감", "물체 수 기반 한도와 기존 엔드게임·실행 전 가드를 보존한다.",
                  "task_spec.json", "time_limit_per_object_s", "time_limit_basis")
WRIST = Policy("exec.wrist", EXECUTION, "손목 확인", "누락·예외 통과와 명시 거부 시 Park 직행을 구분한다.",
               "orchestrator.json", "cameras.wrist", "cameras_basis")
REGRASP = Policy("exec.regrasp", EXECUTION, "빈손 재파지", "기존 변형 및 물체·판 예산을 통과한 계획만 채택한다.",
                 "orchestrator.json", "regrasp.variants", "regrasp._basis")
RECOVERY = Policy("exec.recovery", EXECUTION, "이동 실패·복구", "실행기 응답, 단계 복구, 치명·포기·경고를 관찰한다.",
                  "safety.json", "observed_contact_pad_floor_cm", "observed_contact_basis_ko")
CARRY = Policy("verify.carry", VERIFICATION, "운반 중 원점 확인", "가림 생략과 빈손·밀림·원점 이탈을 기존 관측으로 구분한다.",
               "sheets_5cm.json", "bins", "_mode_basis")
ARRIVAL = Policy("verify.arrival", VERIFICATION, "놓은 뒤 도착 확인", "기존 도착 및 원점 판정과 과제 성공 근거를 구분한다.",
                 "task_spec.json", "success_criterion", "_source")

POLICIES = (BACKEND, LATENT, STATIONARY, REJUDGE, PLASTIC_VETO, HOLD_OTHER, SHEET_PRIORITY, RANK, STRATEGY,
            PROFILE, OUTER_PAPER, REPOSITION, ADJACENT, COMPENSATE, DEADLINE, WRIST, REGRASP, RECOVERY, CARRY, ARRIVAL)

# 파지 탐색 내부의 놓기와 실행 내부의 확인·재파지를 의미하는 표시용 간선.
EDGES = tuple((a.stage_id, b.stage_id, "") for a, b in zip(STAGES, STAGES[1:])) + (
    ("placement", "grasp", "놓기 불통 시 다음 후보"),
    ("grasp", "execution", "비파지 전이"),
    ("execution", "grasp", "같은 시도 안의 재파지"),
    ("verification", "perception", "다음 시도"),
)
