"""Pi 토크 ON 상태 초근거리 음수 관절(r = 11 -> 9 -> 7 cm, J3 < 0°) 실측 스크립트 (2026-12-07).

안전 장치:
  - 시작 시 현재 자세가 대기 자세 [170, 150, 10, 10, 86] ±12° 안인지 검증하고, 벗어나면 즉시 중단.
  - 40 ms/° (최소 1400ms) 저속 이동, J6=40.0° 고정.
  - 각 자세에서 2.0초 유지하며 0.5s, 1.5s, 2.0s 시점의 actual_deg 를 기록.
  - max(|ΔJ2|, |ΔJ3|, |ΔJ4|) > 8.0° 또는 읽기 실패 시 즉시 중단하고 hover -> park (J6=40.0°) 안전 복귀.
  - finally 블록에서 반드시 hover -> park (J6=40.0°) 복귀를 보장한다.
  - Pi Python 3.8 호환 문법.
"""

import argparse
import json
import math
import time

from LKW_armlib_i2c import ArmLibI2C

LIMITS = [(0, 180), (-2, 152), (-25, 170), (-25, 170), (0, 270), (10, 165)]
PARK_Q5 = [170.0, 150.0, 10.0, 10.0, 86.0]
MS_PER_DEG = 40
MIN_MS = 1400
MAX_ERR_DEG = 8.0


def read_ok(drv):
    last_q = None
    for _ in range(6):
        q = drv.read()
        last_q = q
        if all(v is not None for v in q):
            return [float(v) for v in q]
        time.sleep(0.04)
    raise RuntimeError("관절 읽기 실패: %s" % (last_q,))


def move_slow(drv, cur_q, target_q):
    diff = max(abs(float(a) - float(b)) for a, b in zip(cur_q, target_q))
    ms = int(max(MIN_MS, math.ceil((diff + 2.0) * MS_PER_DEG / 100.0) * 100))
    drv.write(list(target_q), ms)
    time.sleep(ms / 1000.0 + 0.3)
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.poses, "r") as f:
        spec = json.load(f)

    hover_q = [float(v) for v in spec["hover_deg"]]
    park_q = [float(v) for v in spec["park_deg"]]

    drv = ArmLibI2C(LIMITS)
    q0 = read_ok(drv)
    print("시작 관절:", q0, flush=True)
    if max(abs(x - y) for x, y in zip(q0[:5], PARK_Q5)) > 12.0:
        raise SystemExit("대기 자세 ±12° 밖이므로 중단합니다: %s" % (q0,))

    out = open(a.out, "w")
    cur_q = q0
    try:
        print("경유(hover) 이동:", hover_q, flush=True)
        move_slow(drv, cur_q, hover_q)
        cur_q = read_ok(drv)

        for item in spec["poses"]:
            name = item["name"]
            cmd_q = [float(v) for v in item["cmd_deg"]]
            print("단계 시작:", name, "cmd=", cmd_q, flush=True)
            ms = move_slow(drv, cur_q, cmd_q)

            t0 = time.monotonic()
            samples = []
            aborted = False
            for wait_s in (0.5, 1.5, 2.0):
                rem = wait_s - (time.monotonic() - t0)
                if rem > 0:
                    time.sleep(rem)
                q_now = read_ok(drv)
                errs = [round(q_now[i] - cmd_q[i], 2) for i in range(6)]
                max_j234 = max(abs(errs[1]), abs(errs[2]), abs(errs[3]))
                samples.append({
                    "t_s": wait_s,
                    "actual_deg": [round(v, 2) for v in q_now],
                    "err_deg": errs,
                    "max_j234_err": round(max_j234, 2),
                })
                cur_q = q_now
                if max_j234 > MAX_ERR_DEG:
                    aborted = True
                    print("안전 중단 트리거:", name, "max_j234_err=", max_j234, flush=True)
                    break

            row = {
                "name": name,
                "y_cm": item["y_cm"],
                "z_cm": item["z_cm"],
                "expected_tip_cm": item["expected_tip_cm"],
                "cmd_deg": cmd_q,
                "move_ms": ms,
                "aborted": aborted,
                "samples": samples,
                "final_actual_deg": samples[-1]["actual_deg"] if samples else None,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print("기록 완료:", name, "final=", row["final_actual_deg"], flush=True)
            if aborted:
                break
    finally:
        print("안전 복귀: hover -> park (J6=40.0)", flush=True)
        try:
            cur_now = read_ok(drv)
            move_slow(drv, cur_now, hover_q)
            cur_now = read_ok(drv)
            move_slow(drv, cur_now, park_q)
        except Exception as exc:
            print("복귀 오류:", exc, flush=True)
        out.close()


if __name__ == "__main__":
    main()
