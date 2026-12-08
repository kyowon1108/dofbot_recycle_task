# Option B Phase 2 (조명 불변) YOLO 대체 오픈월드 엔진 A/B 벤치마크 보고서

- **Held-out 실기 18에피소드 Target Recall**: YOLO v10 `18/18` vs **OpenWorld v2 `18/18`**
- **전체 실기 38에피소드 Target Recall**: YOLO v10 `34/34` vs **OpenWorld v2 `34/34`**
- **투명 비닐(`vinyl`) Recall**: YOLO v10 `9/9` vs **OpenWorld v2 `9/9`**
- **Test 2 미학습 OOD(`other_11`) Recall**: YOLO v10 `2/11` vs **OpenWorld v2(Full) `11/11`** / **OpenWorld v2(Fast-Only) `11/11`**
- **조명 급변 `20261208_121035` 상태**: `{'episode': '20261208_121035_paper', 'yolo_count': 4, 'ow_count': 5, 'ow_giant_bg_masks_gt20000': 0, 'ow_cues': ['yoloe_pf', 'yoloe_pf', 'yoloe_pf', 'moge_geo+sam', 'moge_geo+sam'], 'target_hit': None}` (거대 배경 FP 전체 `0`건)
- **빈 5×5cm 색종이 FP**: OpenWorld v2 `0`건 (`mat_mae` 중앙값 `0.13 cm`)
- **M4 Pro MPS 중앙 지연**: YOLO v10 `207.8 ms` vs OpenWorld v2(Full) `1079.4 ms` vs OpenWorld v2(Fast-Only) `114.0 ms`
- **Round 7 누운 야쿠르트 판정**: `{'yolo': [('vinyl', 'flat', 2.21, 10.36, 10.13), ('plastic', 'standing', 8.4, -15.42, 16.15), ('paper', 'mound', 3.59, 7.05, 17.26)], 'open_world': [('other', 'lying', 4.5, -14.84, 15.36), ('vinyl', 'flat', 2.47, 10.37, 10.22), ('paper', 'mound', 2.22, 6.99, 17.01)]}`
