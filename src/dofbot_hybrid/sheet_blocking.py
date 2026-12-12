"""목적지 색종이 막힘 사슬과 서로 막기(교착) 해소 순서(2026-12-12 사용자 설계).

규칙(사용자 지시 그대로):
1. 1순위 물체가 갈 색종이를 다른 물체가 막고 있으면 그 물체를 먼저 집는다. 그 물체의 색종이를 또 다른 물체가 막으면
   그 물체를 먼저 집는다(사슬 끝부터).
2. 사슬이 자기 자신으로 돌아오면(서로 막기) 교착이다.
   - 고리 안 모든 목적지 색종이가 절반 이상 덮였으면 하나를 빈 곳으로 대피시킨다. 그러면 한쪽 색종이가 풀려 다른 물체가
     먼저 가고, 대피한 물체는 그 뒤에 간다(다음 스캔의 사슬이 자연히 그렇게 정한다).
   - 아니면 목적지 색종이가 가장 덜 덮인 물체를 먼저 옮긴다(막은 이웃을 눌러 가며 놓기, stage_plan 이웃 완화).
     단 막은 이웃이 굴러가는 물체(누운 플라스틱)나 세운 키 큰 물체면 누를 수 없으니 대피로 간다.
     이미 완화까지 해서 놓기 계획이 실패한 고리(학습 간선)도 대피로 간다.

'막음'은 두 가지다.
- 덮음: 물체 바닥 윤곽이 색종이 면적을 덮은 비율(격자 표본). 50% 판정에는 이것만 쓴다.
- 접근 막음: 색종이는 안 덮었지만 놓기 계획이 그 이웃 때문에 실패한 경우(실패 문구의 '막은 이웃'). 장면이 바뀌기 전까지
  기억해 사슬 간선으로 쓴다.
대피·완화 판정은 고리(재질 집합)마다 한 번 정하면 장면이 바뀔(성공 배치) 때까지 유지한다(덮음 비율 흔들림 대비).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from .orch_settings import OrchestratorSettings
from .vision_bridge import DetectedObject

Footprint = Optional[Sequence[Sequence[float]]]


def _point_in_poly(x: float, y: float, pts: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _inside_fn(obj: DetectedObject, fp: Footprint) -> Callable[[float, float], bool]:
    """물체 바닥 안쪽 판정 함수. 윤곽이 없으면 면적이 같은 원(반경 0.5·√(w·l))."""
    if fp is not None and len(fp) >= 3:
        pts = [(float(p[0]), float(p[1])) for p in fp]
        return lambda x, y: _point_in_poly(x, y, pts)
    r = 0.5 * math.sqrt(max(float(obj.width_cm), 0.5) * max(float(obj.length_cm), 0.5))
    cx, cy = float(obj.x_cm), float(obj.y_cm)
    return lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def sheet_coverage(scene: Sequence[DetectedObject], settings: OrchestratorSettings,
                   footprint_of: Optional[Callable[[DetectedObject], Footprint]], step_cm: float
                   ) -> Tuple[Dict[str, Dict[int, float]], Dict[str, float]]:
    """(색종이 재질 → {덮은 물체 track_id: 덮은 비율}, 색종이 재질 → 다른 재질 물체 전체가 덮은 비율(합집합)).

    같은 재질 물체는 자기 색종이에 놓인 것이므로 막음으로 세지 않는다.
    """
    step = max(float(step_cm), 0.05)
    by_sheet: Dict[str, Dict[int, float]] = {}
    total: Dict[str, float] = {}
    fns: Dict[int, Callable[[float, float], bool]] = {}
    for o in scene:
        fp = None
        if footprint_of is not None:
            try:
                fp = footprint_of(o)
            except Exception:  # noqa: BROAD_EXCEPT_OK 윤곽 조회 실패는 면적 등가 원으로 대신한다.
                fp = None
        fns[int(o.track_id)] = _inside_fn(o, fp)
    for mat, (sx, sy) in settings.sheet_centers_cm.items():
        hx, hy = settings.sheet_half_cm[mat]
        nx, ny = max(1, int(round(2 * hx / step))), max(1, int(round(2 * hy / step)))
        pts = [(sx - hx + (i + 0.5) * 2 * hx / nx, sy - hy + (j + 0.5) * 2 * hy / ny)
               for i in range(nx) for j in range(ny)]
        others = [o for o in scene if str(o.material) != mat]
        hit_any = [False] * len(pts)
        per: Dict[int, float] = {}
        for o in others:
            f = fns[int(o.track_id)]
            # 빠른 거르기: 색종이 사각형에서 물체 외접 반경보다 먼 물체는 건너뛴다
            reach = 0.5 * math.hypot(float(o.width_cm), float(o.length_cm)) + 1.0
            if abs(float(o.x_cm) - sx) > hx + reach or abs(float(o.y_cm) - sy) > hy + reach:
                continue
            n_hit = 0
            for k, (x, y) in enumerate(pts):
                if f(x, y):
                    n_hit += 1
                    hit_any[k] = True
            if n_hit:
                per[int(o.track_id)] = n_hit / len(pts)
        by_sheet[mat] = per
        total[mat] = sum(hit_any) / len(pts)
    return by_sheet, total


@dataclass
class ChainMemory:
    """판 안 막힘 사슬 기억. 성공 배치(장면 변경) 때 `clear()`."""

    # 놓기 계획이 이웃 때문에 실패한 간선: (놓을 물체 재질, 막은 물체 재질, 막은 물체 격자 x, 격자 y)
    learned: Set[Tuple[str, str, int, int]] = field(default_factory=set)
    # 고리(재질 집합) → "evict" | "relax"
    locks: Dict[FrozenSet[str], str] = field(default_factory=dict)

    def clear(self) -> None:
        self.learned.clear()
        self.locks.clear()


def _grid(o: DetectedObject, grid_cm: float) -> Tuple[int, int]:
    return round(float(o.x_cm) / grid_cm), round(float(o.y_cm) / grid_cm)


def learn_drop_blocker(mem: ChainMemory, target: DetectedObject, blocker: DetectedObject, grid_cm: float) -> None:
    mem.learned.add((str(target.material), str(blocker.material), *_grid(blocker, grid_cm)))


@dataclass(frozen=True)
class ChainDecision:
    order: List[DetectedObject]
    evict: List[DetectedObject]  # 대피 계획을 먼저 시도할 물체(시도 순서)
    note: str
    relax_ids: Tuple[int, ...] = ()  # '덜 덮인 쪽 먼저(완화)'로 정한 고리 구성원(이번 패스에서 즉시 대피하지 않음)


def plan_order(cands: Sequence[DetectedObject], scene: Sequence[DetectedObject], settings: OrchestratorSettings,
               footprint_of: Optional[Callable[[DetectedObject], Footprint]], mem: ChainMemory,
               cfg: Mapping[str, Any], *, is_rolling: Callable[[DetectedObject], bool],
               is_tall: Callable[[DetectedObject], bool], grid_cm: float) -> Optional[ChainDecision]:
    """1순위 후보부터 목적지 막힘 사슬을 따라 집기 순서를 정한다. 막힘이 없으면 None(기존 순서 유지)."""
    if not cands or not bool(cfg.get("enabled", False)):
        return None
    min_edge = float(cfg.get("min_edge_cover_frac", 0.1))
    evict_frac = float(cfg.get("evict_cover_frac", 0.5))
    by_sheet, total = sheet_coverage(scene, settings, footprint_of, float(cfg.get("sample_step_cm", 0.25)))
    cand_ids = {int(c.track_id) for c in cands}

    def blockers(x: DetectedObject) -> List[Tuple[float, bool, DetectedObject]]:
        """(덮은 비율, 학습 간선 여부, 막은 후보) — 덮은 비율 큰 순."""
        mat = str(x.material)
        if mat not in settings.sheet_centers_cm:
            return []
        out: List[Tuple[float, bool, DetectedObject]] = []
        for y in cands:
            if int(y.track_id) == int(x.track_id) or str(y.material) == mat:
                continue
            cov = float(by_sheet.get(mat, {}).get(int(y.track_id), 0.0))
            learned = (mat, str(y.material), *_grid(y, grid_cm)) in mem.learned
            if cov >= min_edge or learned:
                out.append((cov, learned, y))
        out.sort(key=lambda t: (-t[0], not t[1]))
        return out

    top = cands[0]
    path: List[DetectedObject] = [top]
    cycle: List[DetectedObject] = []
    cur = top
    while True:
        bl = blockers(cur)
        if not bl:
            break
        nxt = bl[0][2]
        hit = next((i for i, p in enumerate(path) if int(p.track_id) == int(nxt.track_id)), None)
        if hit is not None:
            cycle = path[hit:]
            break
        path.append(nxt)
        cur = nxt
    if len(path) == 1 and not cycle:
        return None

    def rest(first: Sequence[DetectedObject]) -> List[DetectedObject]:
        ids = {int(o.track_id) for o in first}
        return list(first) + [c for c in cands if int(c.track_id) not in ids]

    def name(o: DetectedObject) -> str:
        return f"{o.material}#{o.track_id}"

    if not cycle:
        chain = list(reversed(path))
        note = "목적지 막힘 사슬: " + " ← ".join(name(o) for o in chain) + f" (끝 {name(chain[0])} 먼저)"
        return ChainDecision(rest(chain), [], note)

    prefix = path[: len(path) - len(cycle)]
    key: FrozenSet[str] = frozenset(str(o.material) for o in cycle)
    covers = {int(o.track_id): float(total.get(str(o.material), 0.0)) for o in cycle}
    cyc_txt = " → ".join(name(o) for o in cycle) + f" → {name(cycle[0])}"
    cov_txt = ", ".join(f"{name(o)} 목적지 덮임 {covers[int(o.track_id)] * 100:.0f}%" for o in cycle)
    mode = mem.locks.get(key)
    why = "판정 유지" if mode else ""
    least = min(cycle, key=lambda o: covers[int(o.track_id)])
    if mode == "relax" and any(learned for _cov, learned, _b in blockers(least)):
        # 판정 고정은 흔들림 방지용이다. 완화 놓기가 실제로 실패했으면 대피로 한 방향만 올린다.
        mode, why = "evict", "완화 판정이었으나 덜 덮인 쪽 완화 놓기 계획이 실패"
        mem.locks[key] = mode
    if mode is None:
        if all(v >= evict_frac for v in covers.values()):
            mode, why = "evict", f"고리 목적지 모두 {evict_frac * 100:.0f}% 이상 덮임"
        else:
            stuck = [b for _cov, _l, b in blockers(least) if is_rolling(b) or is_tall(b)]
            relaxed_failed = any(learned for _cov, learned, _b in blockers(least))
            if stuck:
                mode, why = "evict", "덜 덮인 쪽을 막은 이웃이 굴러가거나 키 큼(누를 수 없음): " + ", ".join(name(b) for b in stuck)
            elif relaxed_failed:
                mode, why = "evict", "덜 덮인 쪽도 이웃 완화 놓기 계획이 이미 실패"
            else:
                mode, why = "relax", "덜 덮인 목적지 먼저(막은 이웃을 눌러 가며 놓기)"
        mem.locks[key] = mode
    if mode == "relax":
        first = sorted(cycle, key=lambda o: covers[int(o.track_id)]) + list(reversed(prefix))
        return ChainDecision(rest(first), [], f"서로 막기 {cyc_txt} ({cov_txt}) → {why}: {name(first[0])} 먼저",
                             tuple(int(o.track_id) for o in cycle))

    # 대피: 고리 안에서 가장 많이 막는 물체부터 시도. 막힌 후보 수는 고리 밖·같은 재질 후보까지 센다(재질마다 2개인
    # Task1에서 종이 2개의 목적지를 함께 막는 비닐을 먼저 비키게).
    def blocking_score(o: DetectedObject) -> Tuple[int, float]:
        n, s = 0, 0.0
        for x in cands:
            if int(x.track_id) == int(o.track_id):
                continue
            cov = float(by_sheet.get(str(x.material), {}).get(int(o.track_id), 0.0))
            learned = (str(x.material), str(o.material), *_grid(o, grid_cm)) in mem.learned
            if cov >= min_edge or learned:
                n += 1
                s += cov
        return n, s

    evict = sorted(cycle, key=lambda o: blocking_score(o), reverse=True)
    evict = [o for o in evict if int(o.track_id) in cand_ids]
    first = evict + list(reversed(prefix))
    return ChainDecision(rest(first), evict,
                         f"서로 막기 {cyc_txt} ({cov_txt}) → {why}: {name(evict[0])} 빈 곳 대피 후 다른 물체 먼저")
