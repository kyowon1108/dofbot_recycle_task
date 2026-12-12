"""물체별 Task1/Task2 관문: '우리 조 Task1 물체 그 자체인가'를 CLIP 이미지 사진첩 유사도로 가른다.

2026-12-12 사용자 지시: "물체를 딱 보고 task1에 있던 물체인지 아닌지부터 빠르게 판단한 다음에 아니라면 task2로
파이프라인을 타야지". 실측(같은 날): 다른 조 Picnic 종이 음료팩을 YOLO가 비닐 97%·초코파이 규격으로 잡았다.
latent v3.1 OOD는 우리 종이팩·초코파이도 거의 매번 OOD로 내서(학습 뒤 추가된 물체) 관문으로 못 쓴다.
CLIP(openai) 사진첩: 진짜 초코파이끼리(다른 회차) 최대 유사도 최소 0.902, Picnic→초코파이 0.810.

- 통과(Task1): YOLO 재질·종류·Task1 이름 규칙을 그대로 쓴다(재질 판정·latent 강등 생략 → Task1 단독 경로와 같은 결과).
- 불통과(Task2): 종류·Task1 이름을 떼고 CLIP 재질 판정으로 보낸다.
사진첩은 `scripts/build_task1_exemplars.py`가 Task1 녹화 첫 프레임 크롭으로 만든다(src/dofbot_hybrid/assets/task1_exemplars_<model>.npz).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..config import PACKAGE_ROOT, load_json_config

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class GateVerdict:
    is_task1: bool
    sim: float  # 비교 대상 사진첩과의 최대 코사인 유사도(사진첩 없으면 -1)
    best_label: str
    compared: str  # 비교한 사진첩 범위(이름 또는 재질)


def known_object_materials() -> Dict[str, str]:
    """task_spec.json task1_known_objects 이름 → 재질."""
    spec = load_json_config("task_spec.json").get("task1_known_objects") or {}
    return {k: str(v.get("material", "")) for k, v in spec.items() if not str(k).startswith("_") and isinstance(v, Mapping)}


def exemplar_label(obj: Any) -> str:
    """사진첩 이름표: Task1 규격 이름이 있으면 그것, 없으면 '재질/자세'."""
    known = str(getattr(obj, "known_object", "") or "")
    return known if known else f"{obj.material}/{obj.posture}"


class Task1ExemplarGate:
    """CLIP 이미지 임베딩 사진첩 최근접 유사도 관문."""

    def __init__(self, judge: Any, emb: np.ndarray, labels: np.ndarray, materials: np.ndarray,
                 *, threshold: float, model_key: str, carton_min_height_cm: float = 3.0) -> None:
        self.judge = judge
        self.emb = np.asarray(emb, dtype=np.float32)
        self.labels = np.asarray(labels).astype(str)
        self.materials = np.asarray(materials).astype(str)
        self.threshold = float(threshold)
        self.model_key = model_key
        self.carton_min_height_cm = float(carton_min_height_cm)

    @classmethod
    def from_config(cls, judge: Any, vision_cfg: Optional[Mapping[str, Any]] = None) -> Optional["Task1ExemplarGate"]:
        cfg = dict(((vision_cfg if vision_cfg is not None else load_json_config("vision.json")) or {}).get("task1_gate") or {})
        if not cfg.get("enabled", False) or judge is None:
            return None
        model_key = str(getattr(getattr(judge, "config", None), "model_key", "") or "")
        thr = (cfg.get("threshold") or {}).get(model_key)
        path = Path(str(cfg.get("bank_path_template", "src/dofbot_hybrid/assets/task1_exemplars_{model}.npz")).format(model=model_key))
        if not path.is_absolute():
            path = PACKAGE_ROOT / path
        if thr is None or not path.exists():
            LOGGER.warning("Task1 관문 비활성: 모델 %s 문턱(%s) 또는 사진첩(%s) 없음", model_key, thr, path)
            return None
        data = np.load(path, allow_pickle=False)
        if str(data["model_key"]) != model_key:
            LOGGER.warning("Task1 관문 비활성: 사진첩 모델 %s ≠ 판정기 %s", data["model_key"], model_key)
            return None
        return cls(judge, data["emb"], data["labels"], data["materials"], threshold=float(thr), model_key=model_key,
                   carton_min_height_cm=float(cfg.get("carton_min_height_cm", 3.0)))

    def check_many(self, objs: List[Any], crops_bgr: List[Optional[np.ndarray]]) -> List[Optional[GateVerdict]]:
        """한 장면 물체들을 CLIP 한 번으로 판정한다. 크롭·임베딩이 없는 물체는 None."""
        idx = [i for i, c in enumerate(crops_bgr) if c is not None and getattr(c, "size", 0)]
        out: List[Optional[GateVerdict]] = [None] * len(objs)
        if not idx:
            return out
        embs = self.judge.embed_crops([crops_bgr[i] for i in idx])
        if embs is None:
            return out
        for k, i in enumerate(idx):
            out[i] = self._verdict(objs[i], embs[k])
        return out

    def check(self, obj: Any, crop_bgr: Optional[np.ndarray]) -> Optional[GateVerdict]:
        """None: 판정 불가(크롭·임베딩 없음) → 호출자는 기존 동작을 유지한다."""
        return self.check_many([obj], [crop_bgr])[0]

    def _verdict(self, obj: Any, e: np.ndarray) -> GateVerdict:
        known = str(getattr(obj, "known_object", "") or "")
        if known:
            # Task1 이름 규칙은 그 물체 자체일 때만 쓴다 → 같은 이름 사진첩과만 비교.
            mask, compared = self.labels == known, known
        else:
            # 일반 물체는 같은 재질의 우리 물체 중 하나와 닮았는지 본다(자세 오판에 덜 민감).
            mask, compared = self.materials == str(obj.material), str(obj.material)
        if not mask.any():
            return GateVerdict(False, -1.0, "", compared)
        sims = self.emb[mask] @ np.asarray(e, dtype=np.float32)
        i = int(np.argmax(sims))
        sim = float(sims[i])
        return GateVerdict(sim >= self.threshold, round(sim, 4), str(self.labels[mask][i]), compared)


def kind_after_reroute(orig_kind: str, orig_mat: str, new_mat: str, new_posture: str, height_cm: float,
                       *, carton_min_height_cm: float) -> str:
    """관문 불통과 물체의 종류(kind)를 다시 정한다. 종류를 비우면 강체 팩 정책·종류표 파지가 꺼져 세운 팩을 못 집는다
    (2026-12-12 오프라인 강건성 분석: kind 해제 시 세운 종이팩 32/32 계획 실패, 유지 시 15~20/28).

    - 재질이 그대로면 YOLO 종류를 유지한다(Task1 이름만 뗀다).
    - 종이로 바뀌었고 누움·세움이며 높이가 상자형이면 carton, 뭉치면 paper_ball.
    - 비닐로 바뀌면 납작 봉지는 snack_bag, 뭉치는 vinyl_bundle.
    - 그 밖(플라스틱 등)은 형상이 불확실하므로 비운다(재질 규칙 경로).
    """
    if new_mat == orig_mat:
        return orig_kind
    if new_mat == "paper":
        if new_posture in ("lying", "standing") and float(height_cm) >= carton_min_height_cm:
            return "carton"
        return "paper_ball" if new_posture == "mound" else ""
    if new_mat == "vinyl":
        return {"flat_pouch": "snack_bag", "mound": "vinyl_bundle"}.get(new_posture, "")
    return ""


def route_non_task1(batch: Any, gate: Task1ExemplarGate, judge: Any, *, accept_conf: float, low_conf: float) -> List[int]:
    """Task1 단독(YOLO) 검출 결과에 물체별 관문을 적용한다(제자리 수정).

    통과 물체는 그대로 둔다(Task1 단독 경로와 같은 결과). 불통과 물체 중 CLIP이 재질을 수용(확신)한 것만 종류·Task1 이름을
    떼고 그 재질로 바꾼다. CLIP이 애매·other면 Task1 판정을 유지한다. YOLOE 잔여 탐지는 하지 않는다.
    반환: Task2로 다시 분류한 물체 track_id(치수 자유 직육면체 재맞춤 대상).
    """
    from dataclasses import replace

    from ..live_detector import analyze_cup_observation
    from ..stage_select import _relabeled  # 지연 import(순환 방지)

    notes: List[str] = batch.latent_notes
    rerouted: List[int] = []
    objs = list(batch.objects)
    targets = [i for i, o in enumerate(objs) if o.material in ("paper", "vinyl", "plastic")]
    try:
        verdicts = gate.check_many([objs[i] for i in targets], [batch.crops_bgr.get(int(objs[i].track_id)) for i in targets])
    except Exception as exc:  # 관문 오류로 판을 멈추지 않는다(Task1 결과 유지).
        LOGGER.warning("Task1 관문 실패: %s", exc)
        verdicts = [None] * len(targets)
    for i, v in zip(targets, verdicts):
        obj = objs[i]
        tid = int(obj.track_id)
        crop = batch.crops_bgr.get(tid)
        tag = f"#{tid} {obj.material}/{obj.known_object or obj.kind or obj.posture}"
        if v is None or v.is_task1:
            if v is not None:
                notes.append(f"Task1 관문 통과 {tag}: 유사도 {v.sim:.3f}≥{gate.threshold:.2f} ({v.best_label})")
            continue
        stripped = replace(obj, kind="", known_object="")
        clip_crop = crop
        jcfg = getattr(judge, "config", None)
        if bool(getattr(jcfg, "mask_crop_enabled", False)) and crop is not None:
            from ..siglip2_judge import mask_crop_with_box_poly

            clip_crop = mask_crop_with_box_poly(
                crop,
                (getattr(batch, "boxes_px", None) or {}).get(tid),
                (getattr(batch, "masks_px", None) or {}).get(tid),
                bg_val=int(getattr(jcfg, "mask_bg_val", 114)),
                pad_frac=float(getattr(jcfg, "mask_pad_frac", 0.15)),
                dilate_px=int(getattr(jcfg, "mask_dilate_px", 4)),
            )
        try:
            res, score = judge.classify_with_score(clip_crop)
        except Exception as exc:
            LOGGER.warning("Task1 관문 CLIP 판정 실패 #%s: %s", tid, exc)
            res, score = None, None
        if score is None:
            batch.objects[i] = stripped
            notes.append(f"Task1 관문 불통과 {tag}: 유사도 {v.sim:.3f} → 이름 해제, CLIP 점수 없음(재질 유지)")
            continue
        label = str(res.label)
        accepted = str(getattr(res, "reason", "") or "").startswith("siglip2_accept")
        if not (accepted and label in ("paper", "vinyl", "plastic")):
            # 사진첩과 덜 닮았지만 CLIP도 재질을 확신하지 못하면 Task1 판정을 유지한다(2026-12-12 녹화 260프레임: 팔에 가린
            # 우리 물체 13건이 0.75~0.85로 불통과, 그중 11건은 CLIP도 other·애매 → 바꾸면 비닐→플라스틱 등 오판).
            notes.append(f"Task1 관문 불통과 {tag}: 유사도 {v.sim:.3f}<{gate.threshold:.2f}이나 CLIP 불확실({label}) → Task1 유지")
            continue
        new_mat, conf = label, max(float(obj.confidence), accept_conf)
        batch.raw_material_evidence.setdefault(tid, (str(obj.material), float(obj.confidence)))
        if new_mat == obj.material:
            new_obj = replace(stripped, confidence=round(conf, 4), source="local_vlm")
        else:
            rel_notes: List[str] = []
            fp = batch.footprints_cm.get(tid)
            new_obj = _relabeled(stripped, new_mat, round(conf, 4), "local_vlm", lambda _o, f=fp: f, rel_notes)
            notes.extend(rel_notes)
        if new_obj.posture == "flat_pouch" and new_mat != "vinyl":
            # 납작 봉지 자세는 YOLO 종류·초코파이 규칙에서 왔다 → 비닐이 아니면 누운 물체로 본다.
            new_obj = replace(new_obj, posture="lying")
        new_obj = replace(new_obj, kind=kind_after_reroute(
            str(obj.kind), str(obj.material), new_mat, str(new_obj.posture), float(new_obj.height_cm),
            carton_min_height_cm=gate.carton_min_height_cm))
        if new_mat == "plastic":
            previous_cup = batch.cup_observations.get(tid)
            # 재질을 유지했으면 이미 비교한 두 자세와 윗면 판정을 다시 해석하지 않는다.
            if previous_cup is None or not previous_cup.posture_hypotheses:
                cup = analyze_cup_observation(new_obj, batch.footprints_cm.get(tid), crop_bgr=crop)
                if cup is not None:
                    batch.cup_observations[tid] = cup
        else:
            batch.cup_observations.pop(tid, None)
        batch.objects[i] = new_obj
        rerouted.append(tid)
        notes.append(f"Task1 관문 불통과 {tag}: {v.compared} 사진첩 유사도 {v.sim:.3f}<{gate.threshold:.2f} → Task2 "
                     f"CLIP({label}·수용) {obj.material}→{new_mat}, 자세 {new_obj.posture}, 종류 {obj.kind or '-'}→"
                     f"{new_obj.kind or '-'}, 신뢰도 {conf:.2f}")
    return rerouted
