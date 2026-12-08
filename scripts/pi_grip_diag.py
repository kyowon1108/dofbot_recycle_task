"""Pi 집게(J6) 닫기 무반응 4조건 실기 대조 시험 (2026-12-07).

비교 조건 (열림 시작각 30° vs 40° x 쓰기 방식 0x16 단일 vs 0x1D 그룹):
  - open30_reg16: 30 <-> 120, write_axes([(6, target)]) (0x16)
  - open40_reg16: 40 <-> 120, write_axes([(6, target)]) (0x16)
  - open30_reg1d: 30 <-> 120, write(q_base5 + [target]) (0x1D)
  - open40_reg1d: 40 <-> 120, write(q_base5 + [target]) (0x1D)

안전 장치:
  - 시작 시 현재 자세가 대기 자세 [170, 150, 10, 10, 86] ±10° 안인지 검증하고,
    벗어나면 즉시 종료한다.
  - J1~J5 는 시작 시 읽은 q0[:5] 로 고정하고 J6 만 움직인다.
  - Pi Python 3.8 호환 문법.
"""

import argparse
import json
import math
import random
import time

from LKW_armlib_i2c import ArmLibI2C

LIMITS = [(0, 180), (0, 152), (0, 170), (0, 170), (0, 270), (10, 165)]
PARK_Q5 = [170.0, 150.0, 10.0, 10.0, 86.0]
MS_PER_DEG = 35
CLOSE_DEG = 120.0
SETTLE_S = 0.4


def read_ok(drv):
    for _ in range(6):
        q = drv.read()
        if all(v is not None for v in q):
            return q
        time.sleep(0.04)
    raise RuntimeError("관절 읽기 실패: %s" % (q,))


def send_j6(drv, base_q5, reg_mode, target, ms):
    if reg_mode == "reg16":
        drv.write_axes([(6, target)], ms, lambda: False)
    elif reg_mode == "reg1d":
        drv.write(list(base_q5) + [target], ms)
    else:
        raise ValueError("unknown reg_mode: %s" % reg_mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cycles", type=int, default=10, help="조건당 왕복 수(명령은 2배)")
    ap.add_argument("--block", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1209)
    a = ap.parse_args()

    drv = ArmLibI2C(LIMITS)
    q0 = read_ok(drv)
    print("시작 관절:", q0, flush=True)
    if max(abs(x - y) for x, y in zip(q0[:5], PARK_Q5)) > 10.0:
        raise SystemExit("대기 자세 ±10° 밖이므로 중단합니다: %s" % (q0,))
    base_q5 = list(q0[:5])

    conds = [
        ("open30_reg16", 30.0, "reg16"),
        ("open40_reg16", 40.0, "reg16"),
        ("open30_reg1d", 30.0, "reg1d"),
        ("open40_reg1d", 40.0, "reg1d"),
    ]
    blocks = []
    reps = max(1, a.cycles // a.block)
    for c in conds:
        blocks.extend([c] * reps)
    random.Random(a.seed).shuffle(blocks)

    out = open(a.out, "w")
    n = 0
    try:
        for bi, (cond_name, open_deg, reg_mode) in enumerate(blocks):
            cur = read_ok(drv)[5]
            if abs(cur - open_deg) > 2.5:
                prep_ms = int(max(500, math.ceil((abs(open_deg - cur) + 2.0) * MS_PER_DEG / 100.0) * 100))
                send_j6(drv, base_q5, reg_mode, open_deg, prep_ms)
                time.sleep(prep_ms / 1000.0 + SETTLE_S)

            for _ in range(a.block):
                for target in (CLOSE_DEG, open_deg):
                    start_q = read_ok(drv)
                    start = start_q[5]
                    ms = int(max(500, math.ceil((abs(target - start) + 2.0) * MS_PER_DEG / 100.0) * 100))
                    err = None
                    t_send = time.monotonic()
                    try:
                        send_j6(drv, base_q5, reg_mode, target, ms)
                    except OSError as exc:
                        err = str(exc)
                    t_ack = time.monotonic()
                    time.sleep(ms / 1000.0 + SETTLE_S)
                    end_q = read_ok(drv)
                    end = end_q[5]
                    stalled = abs(target - start) > 3.0 and abs(end - start) < 0.5
                    j15_drift = round(max(abs(x - y) for x, y in zip(end_q[:5], base_q5)), 2)
                    row = dict(
                        n=n,
                        block=bi,
                        cond=cond_name,
                        open_deg=open_deg,
                        reg=reg_mode,
                        phase="close" if target == CLOSE_DEG else "open",
                        target=target,
                        start=start,
                        end=end,
                        ms=ms,
                        err_deg=round(end - target, 1),
                        stalled=stalled,
                        write_error=err,
                        ack_s=round(t_ack - t_send, 4),
                        j15_drift_deg=j15_drift,
                        t_mono=round(t_send, 3),
                    )
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    print(
                        "%3d %-13s %-5s %5.1f->%5.1f (목표 %5.1f) drift=%.1f %s"
                        % (n, cond_name, row["phase"], start, end, target, j15_drift, "무반응" if stalled else ""),
                        flush=True,
                    )
                    n += 1
                    if stalled:
                        # 다음 회차를 위해 한 번만 보충 전송(원본 기록은 위 행에 보존)
                        time.sleep(0.05)
                        try:
                            send_j6(drv, base_q5, reg_mode, target, ms)
                        except OSError:
                            pass
                        time.sleep(ms / 1000.0 + SETTLE_S)
    finally:
        # 종료 시 집게를 30° 열림으로 복귀
        try:
            cur = read_ok(drv)[5]
            if abs(cur - 30.0) > 2.5:
                prep_ms = int(max(500, math.ceil((abs(30.0 - cur) + 2.0) * MS_PER_DEG / 100.0) * 100))
                drv.write_axes([(6, 30.0)], prep_ms, lambda: False)
                time.sleep(prep_ms / 1000.0 + SETTLE_S)
        except Exception as exc:
            print("복귀 오류:", exc, flush=True)
        out.close()
        print("완료 (총 %d회)" % n, flush=True)


if __name__ == "__main__":
    main()
