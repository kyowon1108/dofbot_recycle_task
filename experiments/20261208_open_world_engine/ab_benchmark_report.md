# Option B YOLO 대체 오픈월드 전단 엔진 A/B 벤치마크 보고서

- **Held-out 실기 18에피소드 Target Recall**: YOLO v10 `18/18` vs **OpenWorld `18/18`**
- **전체 실기 38에피소드 Target Recall**: YOLO v10 `34/34` vs **OpenWorld `34/34`**
- **투명 비닐(`vinyl`) Recall**: YOLO v10 `9/9` vs **OpenWorld `9/9`**
- **Test 2 미학습 OOD(`other_11`) Recall**: YOLO v10 `2/11` vs **OpenWorld(Full) `11/11`** / **OpenWorld(Fast-Only) `11/11`**
- **빈 5×5cm 색종이 FP**: OpenWorld `0`건 (`mat_mae` 중앙값 `0.13 cm`)
- **M4 Pro MPS 중앙 지연**: YOLO v10 `206.0 ms` vs OpenWorld(Full) `869.3 ms` vs OpenWorld(Fast-Only) `67.5 ms`
- **Round 7 누운 야쿠르트 판정**: `{'yolo': [('vinyl', 'flat', 2.21, 10.36, 10.13), ('plastic', 'standing', 8.4, -15.42, 16.15), ('paper', 'mound', 3.59, 7.05, 17.26)], 'open_world': [('other', 'lying', 4.48, -14.61, 15.35), ('paper', 'mound', 1.95, 7.78, 16.92), ('vinyl', 'flat', 2.21, 10.93, 10.81), ('other', 'standing', 2.93, 10.91, 11.15), ('vinyl', 'flat', 2.37, 9.92, 12.42), ('other', 'unknown', 2.5, -4.0, 9.76)]}`
