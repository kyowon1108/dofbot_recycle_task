"use strict";

const STATE = {
  autoUpdate: true,
  timerId: null,
  visionTimerId: null,
  visionPending: false,
  lastTrigger: null,
  urls: { local: window.location.origin + "/", tailscale: null },
  calib: null,
  scene: null,
  vision: null,
  robot: null,
  teachBusy: false,
};

const IK_PRESETS = {
  paper: { x: -0.1, y: 23.4, z: 3.5, profile: "extended_verified", mode: "auto" },
  vinyl: { x: 11.33, y: 10.94, z: 3.5, profile: "extended_verified", mode: "auto" },
  plastic: { x: -13.13, y: 8.34, z: 3.5, profile: "extended_verified", mode: "auto" },
  far: { x: -1.8, y: 26.5, z: 3.5, profile: "extended_verified", mode: "frontal" },
};

function iconSvg(kind) {
  if (kind === "ok") {
    return '<svg class="icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true"><path d="M3.5 8.5l3 3 6-6.5"/></svg>';
  }
  if (kind === "err") {
    return '<svg class="icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>';
  }
  return '<svg class="icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true"><circle cx="8" cy="8" r="5.5"/><path d="M8 5v3.5l2 1.5"/></svg>';
}

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setBadge(el, kind, label) {
  if (!el) return;
  el.className = "badge " + (kind === "ok" ? "badge-ok" : kind === "err" ? "badge-err" : kind === "warn" ? "badge-warn" : "badge-info");
  const iconKind = kind === "ok" ? "ok" : kind === "err" ? "err" : "warn";
  el.innerHTML = iconSvg(iconKind) + "<span>" + escapeHtml(label) + "</span>";
}

function announce(msg) {
  const el = document.getElementById("live-status");
  if (el) el.textContent = msg;
}

function updateCameraCard(name, camsPayload) {
  const badge = document.getElementById("badge-" + name);
  const topPill = document.getElementById("top-" + name);
  const meta = document.getElementById("meta-" + name);
  const img = document.getElementById("img-" + name);
  const cam = camsPayload?.cameras?.[name];
  const shortName = name === "ribbon" ? "리본" : "손목";

  if (!camsPayload?.online || !cam) {
    setBadge(badge, "err", "오프라인");
    setBadge(topPill, "err", `${shortName} 꺼짐`);
    meta.textContent = "Pi 카메라 서버(5558) 연결 대기 중.";
    return;
  }
  if (!cam.online) {
    setBadge(badge, "err", "장치 오류");
    setBadge(topPill, "err", `${shortName} 오류`);
    meta.textContent = cam.error || "장치 오류";
    return;
  }

  const fps = cam.fps_measured ?? "-";
  setBadge(badge, "ok", `${fps} fps`);
  setBadge(topPill, "ok", `${shortName} ${fps}fps`);
  meta.textContent = `${cam.width}×${cam.height} · 설정 ${cam.config_id || "-"} · 프레임 #${cam.seq ?? "-"}`;

  if (STATE.autoUpdate && img.dataset.mode !== "stream") {
    img.src = `/api/cam/${name}/stream.mjpg`;
    img.dataset.mode = "stream";
  } else if (!STATE.autoUpdate && img.dataset.mode !== "paused") {
    img.src = `/api/cam/${name}/frame.jpg?t=${Date.now()}`;
    img.dataset.mode = "paused";
  }
}

function renderCalibration(calib) {
  STATE.calib = calib || null;
  const topCalib = document.getElementById("top-calib");
  const btn = document.getElementById("btn-open-calib");
  if (!calib?.ready) {
    setBadge(topCalib, "warn", "보정 미확인");
    if (btn) btn.disabled = !calib?.overlay_ready;
    return;
  }
  const errTxt = calib.err_px != null ? `${calib.err_px}px` : "완료";
  const ok = calib.err_px == null || calib.err_px <= 2.5;
  setBadge(topCalib, ok ? "ok" : "warn", `보정 ${errTxt}`);
  if (btn) btn.disabled = !calib.overlay_ready;
}

function renderRibbonOverlay() {
  const svg = document.getElementById("ribbon-overlay");
  const ov = STATE.scene?.ribbon_overlay;
  if (!svg || !ov?.ready) return;

  const showSheets = document.getElementById("ov-sheets")?.checked ?? true;
  const showArc = document.getElementById("ov-arc")?.checked ?? true;
  const showMarkers = document.getElementById("ov-markers")?.checked ?? true;
  const showObjects = document.getElementById("ov-objects")?.checked ?? true;
  const parts = [];

  if (showArc && Array.isArray(ov.arc_px) && ov.arc_px.length > 1) {
    const pts = ov.arc_px.map((p) => p.join(",")).join(" ");
    parts.push(`<polyline points="${pts}" fill="none" stroke="#38bdf8" stroke-width="3" stroke-dasharray="10 6" opacity="0.9" />`);
  }
  if (showMarkers) {
    for (const m of ov.markers || []) {
      const pts = m.points_px.map((p) => p.join(",")).join(" ");
      parts.push(`<polygon points="${pts}" fill="none" stroke="#22c55e" stroke-width="2" opacity="0.85" />`);
    }
  }
  const sheetPxByMat = {};
  for (const s of ov.sheets || []) {
    sheetPxByMat[s.material] = s.center_px;
  }
  if (showSheets) {
    const colors = { paper: "#3b82f6", vinyl: "#22c55e", plastic: "#f97316" };
    for (const s of ov.sheets || []) {
      const col = colors[s.material] || "#ffffff";
      const pts = s.points_px.map((p) => p.join(",")).join(" ");
      const [cx, cy] = s.center_px;
      parts.push(`<polygon points="${pts}" fill="${col}" fill-opacity="0.14" stroke="${col}" stroke-width="3.5" />`);
      parts.push(`<circle cx="${cx}" cy="${cy}" r="5" fill="${col}" stroke="#ffffff" stroke-width="1.5" />`);
      parts.push(
        `<text x="${cx}" y="${cy - 14}" text-anchor="middle" font-size="22" font-weight="700" fill="${col}" stroke="#0b1120" stroke-width="4" paint-order="stroke">${escapeHtml(s.label)} (${s.center_cm[0]}, ${s.center_cm[1]})</text>`
      );
    }
  }
  const vis = STATE.vision;
  if (showObjects && vis?.live && Array.isArray(vis.objects)) {
    const objColors = { paper: "#38bdf8", vinyl: "#34d399", plastic: "#fb923c", other: "#a78bfa" };
    const matKo = { paper: "종이", vinyl: "비닐", plastic: "플라스틱", other: "기타" };
    const nextId = vis.decision?.next_track_id ?? null;
    for (const o of vis.objects) {
      const hasPoly = Array.isArray(o.mask_px) && o.mask_px.length >= 3;
      if (!hasPoly && (!Array.isArray(o.box_px) || o.box_px.length !== 4)) continue;
      const isTarget = nextId != null && o.track_id === nextId;
      const hasOverlap = Array.isArray(o.overlaps) && o.overlaps.some((x) => Number(x.overlap_cm2) > 0);
      const col = objColors[o.material] || objColors.other;
      const dash = isTarget ? "" : ' stroke-dasharray="6 4"';

      let lblX = 0;
      let lblY = 26;
      if (hasPoly) {
        const pts = o.mask_px.map((p) => p.join(",")).join(" ");
        parts.push(
          `<polygon points="${pts}" fill="${col}" fill-opacity="${isTarget ? 0.28 : 0.16}" stroke="${isTarget ? "#facc15" : hasOverlap ? "#ef4444" : col}" stroke-width="${isTarget ? 4.5 : 3}" stroke-linejoin="round"${dash} />`
        );
        lblX = Math.min(...o.mask_px.map((p) => p[0]));
        lblY = Math.max(26, Math.min(...o.mask_px.map((p) => p[1])) - 8);
      } else {
        const [x1, y1, x2, y2] = o.box_px;
        const w = Math.max(4, x2 - x1);
        const h = Math.max(4, y2 - y1);
        parts.push(
          `<rect x="${x1}" y="${y1}" width="${w}" height="${h}" rx="8" fill="${col}" fill-opacity="${isTarget ? 0.16 : 0.08}" stroke="${col}" stroke-width="${isTarget ? 4.5 : 3}"${dash} />`
        );
        lblX = x1;
        lblY = Math.max(26, y1 - 8);
      }

      if (Array.isArray(o.jaw_axis_px) && o.jaw_axis_px.length === 2) {
        const [[jx0, jy0], [jx1, jy1]] = o.jaw_axis_px;
        const jawCol = o.grasp_primitive === "rim_pinch" ? "#38bdf8" : o.grasp_primitive === "taper_body_enclose" ? "#22c55e" : "#facc15";
        parts.push(
          `<line x1="${jx0}" y1="${jy0}" x2="${jx1}" y2="${jy1}" stroke="${jawCol}" stroke-width="3.2" opacity="0.92" />`
        );
        parts.push(`<circle cx="${jx0}" cy="${jy0}" r="4.5" fill="${jawCol}" stroke="#0b1120" stroke-width="1.5" />`);
        parts.push(`<circle cx="${jx1}" cy="${jy1}" r="4.5" fill="${jawCol}" stroke="#0b1120" stroke-width="1.5" />`);
      } else if (Array.isArray(o.grasp_axis_px) && o.grasp_axis_px.length === 2) {
        const [[ax0, ay0], [ax1, ay1]] = o.grasp_axis_px;
        parts.push(
          `<line x1="${ax0}" y1="${ay0}" x2="${ax1}" y2="${ay1}" stroke="#facc15" stroke-width="3" opacity="0.9" />`
        );
        parts.push(`<circle cx="${ax0}" cy="${ay0}" r="4.5" fill="#facc15" stroke="#0b1120" stroke-width="1.5" />`);
        parts.push(`<circle cx="${ax1}" cy="${ay1}" r="4.5" fill="#facc15" stroke="#0b1120" stroke-width="1.5" />`);
      }

      if (Array.isArray(o.grasp_px) && o.grasp_px.length === 2) {
        const [gxpx, gypx] = o.grasp_px;
        if (o.grasp_primitive === "rim_pinch" || o.grasp_primitive === "taper_body_enclose") {
          const crossCol = o.grasp_primitive === "taper_body_enclose" ? "#22c55e" : "#38bdf8";
          parts.push(`<circle cx="${gxpx}" cy="${gypx}" r="9" fill="none" stroke="${crossCol}" stroke-width="3" />`);
          parts.push(`<line x1="${gxpx - 12}" y1="${gypx}" x2="${gxpx + 12}" y2="${gypx}" stroke="${crossCol}" stroke-width="2" />`);
          parts.push(`<line x1="${gxpx}" y1="${gypx - 12}" x2="${gxpx}" y2="${gypx + 12}" stroke="${crossCol}" stroke-width="2" />`);
        }
      }

      const routeSrc = Array.isArray(o.grasp_px) && o.grasp_px.length === 2 ? o.grasp_px : o.center_px;
      if (isTarget && Array.isArray(routeSrc) && routeSrc.length === 2 && sheetPxByMat[o.material]) {
        const [ox, oy] = routeSrc;
        const [sx, sy] = sheetPxByMat[o.material];
        parts.push(
          `<line x1="${ox}" y1="${oy}" x2="${sx}" y2="${sy}" stroke="#facc15" stroke-width="4" stroke-dasharray="12 8" opacity="0.95" />`
        );
        parts.push(`<circle cx="${ox}" cy="${oy}" r="7" fill="#facc15" stroke="#0b1120" stroke-width="2" />`);
      }
      const confPct = Math.round(Number(o.confidence || 0) * 100);
      const knownTag = o.known_object_ko ? `[${o.known_object_ko}] ` : "";
      const hTxt = o.height_cm != null ? ` h=${Number(o.height_cm).toFixed(1)}` : "";
      const lbl = `#${o.track_id} ${knownTag}${matKo[o.material] || o.material} ${confPct}%${hTxt}`;
      parts.push(
        `<text x="${lblX}" y="${lblY}" font-size="20" font-weight="700" fill="${isTarget ? "#facc15" : col}" stroke="#0b1120" stroke-width="4" paint-order="stroke">${escapeHtml(lbl)}</text>`
      );
    }
  }
  svg.innerHTML = parts.join("");
}

function renderVision(data) {
  STATE.vision = data || null;
  const mapFrozen = Boolean(data?.live && data.map_frozen && !data.hand_teaching);
  for (const overlayBadge of document.querySelectorAll("[data-map-frozen-badge]")) {
    overlayBadge.hidden = !mapFrozen;
    const label = mapFrozen ? `팔 가림 — 지도 고정 (${data.map_frozen_count}개)` : "";
    if (overlayBadge.textContent !== label) overlayBadge.textContent = label;
  }
  const badge = document.getElementById("badge-vision");
  const decBox = document.getElementById("live-decision-box");
  const list = document.getElementById("live-objects-list");
  const showObjects = document.getElementById("ov-objects")?.checked ?? true;
  if (!badge || !decBox || !list) return;
  syncVisionModeControls(data?.vision_mode, data?.clip_model);

  if (!data?.live) {
    setBadge(badge, "warn", "미연결");
    decBox.className = "vision-decision is-warn num";
    decBox.textContent = "리본 YOLO 대기 · " + (data?.reason || "카메라 응답 없음");
    list.innerHTML = "";
    window.DOFBOT_TWIN?.updateObjects([], null, showObjects);
    renderRibbonOverlay();
    return;
  }

  const objs = data.objects || [];
  const dec = data.decision;
  const run = data.run_state;
  const latTxt = data.detect_ms != null ? ` · ${Math.round(Number(data.detect_ms))}ms` : "";
  setBadge(badge, objs.length ? "ok" : "info", `${objs.length}개 검출${latTxt}`);

  const runTxt = run?.phase ? `실행상태: ${run.phase} (${run.updated_at || "-"}) · ` : "";
  // 팔 이동 중(arm_busy)이면 팔 마스크로 가려진 영역이 있어 검출이 일시적으로 줄 수 있음을 알린다.
  const armTxt = data.arm_busy ? "팔 이동 중(팔 영역 마스킹) · " : "";
  // 실기 중이면 대시보드는 실기 판정을 그리기만 한다(카메라·모델 재호출 없음). 토글은 실기에 영향이 없다.
  const modeTxt = data.render_source === "live_run"
    ? `[실기 판정 렌더 · ${data.live_backend === "yolo_clip" ? "Task2" : "Task1"} ${data.live_backend || ""}] `
    : data.vision_mode === "task2_yolo_clip"
      ? `[대시보드 판정 · Task2 yolo_clip + ${data.clip_model || "siglip2"}] `
      : `[대시보드 판정 · Task1 ${data.proposal_backend || "yolo"} + v3.1] `;
  const occTxt = Array.isArray(data.occupied_sheets_used) && data.occupied_sheets_used.length
    ? `점유 색종이 ${data.occupied_sheets_used.join(",")} · `
    : "";
  if (dec && dec.next_track_id != null) {
    decBox.className = dec.ik_ok ? "vision-decision num" : "vision-decision is-warn num";
    decBox.innerHTML =
      `<strong>다음 목표: #${escapeHtml(dec.next_track_id)} ${escapeHtml(dec.material)}</strong><br>` +
      `${escapeHtml(modeTxt)}${escapeHtml(armTxt)}${escapeHtml(runTxt)}${escapeHtml(occTxt)}${escapeHtml(dec.reason || "")}`;
  } else {
    decBox.className = "vision-decision is-warn num";
    decBox.textContent = modeTxt + armTxt + runTxt + occTxt + (dec?.reason || "대기 중");
  }

  const matKo = { paper: "종이", vinyl: "비닐", plastic: "플라스틱", other: "기타" };
  const postureKo = {
    standing: "서있음",
    upright: "정립",
    inverted: "뒤집힘",
    lying: "눕힘",
    mound: "뭉침",
    flat: "납작",
    flat_pouch: "납작봉지",
    unknown: "미상",
  };
  const primMap = {
    rim_pinch: "림 집기",
    taper_body_enclose: "몸통 집기",
    inverted_body_enclose: "뒤집힌 몸통",
    lying_bottom_enclose: "바닥 감싸기",
    side_enclose: "옆 감싸기",
    edge_pinch: "모서리 집기",
    reposition: "사전 재배치",
    center_enclose: "중앙",
  };
  list.innerHTML = objs
    .map((o) => {
      const isTarget = dec?.next_track_id === o.track_id;
      const confPct = Math.round(Number(o.confidence || 0) * 100);
      const hasOverlap = Array.isArray(o.overlaps) && o.overlaps.some((x) => Number(x.overlap_cm2) > 0);
      const crowdTxt = hasOverlap
        ? " · 겹침주의"
        : o.min_clearance_cm != null && Number(o.min_clearance_cm) < 2.0
        ? ` · 근접 ${Number(o.min_clearance_cm).toFixed(1)}cm`
        : "";
      const isRim = o.grasp_primitive === "rim_pinch";
      const isTaper = o.grasp_primitive === "taper_body_enclose" || o.grasp_primitive === "inverted_body_enclose";
      const j5Txt = o.recommended_j5_deg != null ? ` J5=${Math.round(Number(o.recommended_j5_deg))}°` : "";
      const primTxt = primMap[o.grasp_primitive] || "중앙";
      const knownChip = o.known_object_ko ? ` <span class="vision-chip">${escapeHtml(o.known_object_ko)}</span>` : "";
      // 실행 중 라운드가 확정한 계획(D5): 미리보기와 다를 수 있으니 별도 표식으로 구분한다.
      const confirmedChip = o.confirmed_plan
        ? ` <span class="vision-chip confirmed-plan">확정 계획 ${escapeHtml(primMap[o.confirmed_plan.strategy] || o.confirmed_plan.strategy)}</span>`
        : "";
      const clipTxt = o.clip_decision && o.clip_decision.label
        ? ` · CLIP(${o.clip_decision.model})→${o.clip_decision.label}${o.clip_decision.lse_score != null ? ` LSE=${Number(o.clip_decision.lse_score).toFixed(2)}` : ""}`
        : "";
      const ikTxt = o.on_target_sheet
        ? "목표 색종이 위"
        : o.width_ok === false
        ? `폭 ${Number(o.width_cm).toFixed(1)}cm>5.8`
        : o.ik_ok
        ? `${primTxt}${j5Txt} · IK ${o.ik_mode} · 부하 ${o.shoulder_load}`
        : "IK 불가";
      const ikBadge = o.on_target_sheet ? "ok" : o.width_ok === false ? "warn" : o.ik_ok ? "info" : "err";
      const badgeLbl = isTarget ? "1순위" : o.width_ok === false ? "폭 초과" : o.ik_ok ? (isRim ? "림 가능" : isTaper ? "몸통 가능" : "가능") : "제외";
      const pTxt = postureKo[o.posture] || o.posture || "";
      return `<li class="vision-item"><button type="button" class="vision-row${isTarget ? " is-target" : ""}" data-track-id="${o.track_id}">
        <span class="vision-row-main">
          <span class="vision-row-title"><span class="mat-dot is-${escapeHtml(o.material)}"></span>#${o.track_id} ${escapeHtml(matKo[o.material] || o.material)}(${escapeHtml(pTxt)})${knownChip}${confirmedChip} · ${confPct}%</span>
          <span class="vision-row-sub num">h=${Number(o.height_cm).toFixed(1)} · w=${Number(o.width_cm).toFixed(1)} · (${Number(o.x_cm).toFixed(1)}, ${Number(o.y_cm).toFixed(1)})cm · ${escapeHtml(ikTxt)}${escapeHtml(crowdTxt)}${escapeHtml(clipTxt)}</span>
        </span>
        <span class="badge badge-${ikBadge}">${badgeLbl}</span>
      </button><button type="button" class="btn btn-sm btn-pick" data-pick-track-id="${o.track_id}">집기</button></li>`;
    })
    .join("");
  renderPickControls();

  window.DOFBOT_TWIN?.updateObjects(objs, dec, showObjects);
  renderRibbonOverlay();
}

function syncVisionModeControls(mode, clipModel) {
  const b1 = document.getElementById("btn-mode-task1");
  const b2 = document.getElementById("btn-mode-task2");
  const sel = document.getElementById("clip-model-select");
  if (mode && b1 && b2) {
    const isT2 = mode === "task2_yolo_clip";
    b1.setAttribute("aria-pressed", String(!isT2));
    b2.setAttribute("aria-pressed", String(isT2));
    if (sel) sel.disabled = !isT2;
  }
  if (clipModel && sel) sel.value = clipModel;
}

async function setVisionMode(visionMode, clipModel) {
  try {
    const resp = await fetch("/api/twin/vision_mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ vision_mode: visionMode, clip_model: clipModel }),
    });
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const res = await resp.json();
    syncVisionModeControls(res.vision_mode, res.clip_model);
    await refreshVision(true);
    announce(`비전 모드 전환: ${res.vision_mode} (${res.clip_model})`);
  } catch (err) {
    announce(`비전 모드 전환 실패: ${err.message}`);
  }
}

async function loadVisionMode() {
  try {
    const resp = await fetch("/api/twin/vision_mode", { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    syncVisionModeControls(data.vision_mode, data.clip_model);
  } catch (_) {}
}

async function refreshVision(force = false) {
  if (STATE.visionPending) return;
  STATE.visionPending = true;
  try {
    const url = force ? "/api/twin/vision?force=1" : "/api/twin/vision";
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    renderVision(await resp.json());
  } catch (err) {
    renderVision({ live: false, objects: [], reason: err.message });
  } finally {
    STATE.visionPending = false;
  }
}

function renderTwinPose(pose) {
  const badge = document.getElementById("badge-robot");
  const topPill = document.getElementById("top-robot");
  const summary = document.getElementById("robot-summary");
  const grid = document.getElementById("joint-grid");
  const geo = pose?.geometry;
  if (!geo) return;

  if (pose.live) {
    const label = pose.stop_reason ? "정지: " + pose.stop_reason : pose.busy ? "이동 중" : "실기 연결";
    const kind = pose.stop_reason ? "err" : "ok";
    setBadge(badge, kind, label);
    setBadge(topPill, kind, "로봇 " + label);
  } else {
    setBadge(badge, "warn", "대기 자세(오프라인)");
    setBadge(topPill, "warn", "로봇 꺼짐");
  }

  summary.textContent = `${pose.live ? "실측" : "기준 대기"} · 손끝 (${geo.tip_cm.join(", ")})cm · 최저 z ${geo.low_z_cm}cm · 부하 ${geo.shoulder_load}`;
  const names = ["J1", "J2", "J3", "J4", "J5", "J6"];
  grid.innerHTML = (geo.servo_deg || [])
    .map((v, i) => `<div class="joint-box"><span class="joint-label">${names[i]}</span><span class="joint-val">${Number(v).toFixed(1)}°</span></div>`)
    .join("");

  window.DOFBOT_TWIN?.updatePose(geo);
}

// 손 교시(2026-12-10): 힘 빼기/넣기 토글 · 이동 재개 · 정답 자세 저장. 서버 규칙은 dashboard/robot_control.py.
function renderTeach(robot) {
  STATE.robot = robot || null;
  const badge = document.getElementById("badge-torque");
  const btnTorque = document.getElementById("btn-torque");
  const btnResume = document.getElementById("btn-resume");
  const btnSave = document.getElementById("btn-pose-label");
  if (!badge || !btnTorque || !btnResume || !btnSave) return;
  const online = !!robot?.online;
  const released = robot?.torque_released;
  // 옛 Pi 서버(/torque 없음)는 torque_released 가 없다. /stop torque_off 로 대신 빼면 되돌릴 수 없어 토글을 끈다.
  const unsupported = online && released !== true && released !== false;
  const unknown = online && (robot?.torque_state === "unknown" || robot?.i2c_fault === true);
  if (!online) {
    setBadge(badge, "err", "로봇 꺼짐");
  } else if (unsupported) {
    setBadge(badge, "warn", "힘 토글 미지원 · 새 서버 배포·재시작 필요");
  } else if (unknown) {
    setBadge(badge, "err", "힘 상태 미확인 · 팔을 받치세요");
  } else if (released === true) {
    setBadge(badge, "warn", "힘 빠짐");
  } else {
    setBadge(badge, robot.resume_needed ? "warn" : "ok", robot.resume_needed ? "힘 들어감 · 재개 대기" : "힘 들어감");
  }
  btnTorque.textContent = released === true ? "힘 넣기" : "힘 빼기";
  btnTorque.setAttribute("aria-pressed", String(released === true));
  const blocked = STATE.teachBusy || !!robot?.busy;
  btnTorque.disabled = !online || unsupported || blocked || robot?.i2c_fault === true;
  btnTorque.title = unsupported
    ? "Pi 로봇 서버가 힘 토글(/torque)을 지원하지 않습니다. 새 서버 배포·재시작 필요"
    : robot?.i2c_fault === true
      ? "I2C 쓰기 실패 잠금: 현장 확인 뒤 Pi 로봇 서버 재시작 필요"
      : robot?.busy
        ? "로봇이 이동 명령을 처리 중입니다"
        : "";
  btnResume.disabled = !online || blocked || !robot?.resume_needed;
  btnSave.disabled = !online || STATE.teachBusy;
  renderTeachLimits(online && released === true ? robot?.joint_limits : null);
}

// 힘이 빠진 동안 관절별 명령 한계 안/밖(Pi /state limits_deg). 한계 밖이면 서보각을 어느 쪽으로 얼마나 옮길지 붙인다.
function renderTeachLimits(rows) {
  const list = document.getElementById("teach-limits");
  if (!list) return;
  if (!Array.isArray(rows) || !rows.length) {
    list.hidden = true;
    list.replaceChildren();
    return;
  }
  const items = rows.map((r) => {
    const li = document.createElement("li");
    const range = `${r.lo}~${r.hi}`;
    if (r.status === "in") {
      li.className = "teach-limit";
      li.textContent = `${r.joint} ${Number(r.deg).toFixed(1)}° 안`;
    } else if (r.status === "below" || r.status === "above") {
      li.className = "teach-limit is-out";
      const way = r.status === "below" ? "키우기" : "줄이기";
      li.textContent = `${r.joint} ${Number(r.deg).toFixed(1)}° 한계 밖 → ${r.need_deg}° 이상 ${way}(${range})`;
    } else {
      li.className = "teach-limit is-unread";
      li.textContent = `${r.joint} 읽기 실패`;
    }
    return li;
  });
  list.replaceChildren(...items);
  list.hidden = false;
}

function setTeachMsg(kind, text) {
  const el = document.getElementById("teach-msg");
  if (!el) return;
  el.className = "teach-msg num" + (kind ? " is-" + kind : "");
  el.textContent = text;
}

function confirmTeach(title, text, okLabel, triggerEl) {
  const dlg = document.getElementById("teach-dialog");
  document.getElementById("teach-dialog-title").textContent = title;
  document.getElementById("teach-dialog-text").textContent = text;
  document.getElementById("btn-teach-confirm").textContent = okLabel;
  dlg.returnValue = "cancel";
  return new Promise((resolve) => {
    dlg.addEventListener(
      "close",
      () => {
        resolve(dlg.returnValue === "confirm");
        if (triggerEl && typeof triggerEl.focus === "function") triggerEl.focus();
      },
      { once: true }
    );
    dlg.showModal();
    document.getElementById("btn-teach-cancel").focus();
  });
}

async function postRobot(path, payload) {
  const resp = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  let data = null;
  try {
    data = await resp.json();
  } catch (_) {}
  if (!resp.ok || !data?.ok) throw new Error(data?.reason || "HTTP " + resp.status);
  return data;
}

async function runTeachAction(pendingText, action) {
  STATE.teachBusy = true;
  renderTeach(STATE.robot);
  setTeachMsg("", pendingText);
  try {
    const res = await action();
    setTeachMsg("ok", [res.message, res.warning, ...(res.warnings || [])].filter(Boolean).join(" "));
  } catch (err) {
    setTeachMsg("err", "실패: " + err.message);
  } finally {
    STATE.teachBusy = false;
    renderTeach(STATE.robot);
    await refreshStatus();
  }
}

async function onTorqueClick(ev) {
  const trigger = ev.currentTarget;
  const turnOn = STATE.robot?.torque_released === true;
  const holding = STATE.robot?.held_deg != null || STATE.robot?.hold_watch != null;
  const ok = await confirmTeach(
    turnOn ? "힘 넣기" : "힘 빼기",
    turnOn
      ? "지금 자세 그대로 힘을 넣습니다. 관절이 한계 밖이면 서버가 거부합니다. 넣은 뒤 천천히 손을 떼며 팔이 처지는지 확인하세요. 팔은 멈춰 있고, '이동 재개'를 눌러야 다시 움직일 수 있습니다."
      : "팔이 중력으로 떨어질 수 있으니 손으로 받친 뒤 누르세요." +
          (holding ? " 쥔 물체가 떨어집니다(쥠 감시도 해제됩니다)." : ""),
    turnOn ? "힘 넣기" : "힘 빼기",
    trigger
  );
  if (!ok) return;
  await runTeachAction(turnOn ? "힘 넣는 중..." : "힘 빼는 중...", () =>
    postRobot("/api/robot/torque", turnOn ? { on: true } : { on: false, confirm: "힘 빼기" })
  );
}

async function onResumeClick(ev) {
  const ok = await confirmTeach(
    "이동 재개",
    "정지 잠김을 풀어 로봇이 다시 이동 명령을 받게 합니다. 팔 주변에서 손을 뗐는지 확인하세요.",
    "이동 재개",
    ev.currentTarget
  );
  if (!ok) return;
  await runTeachAction("이동 재개 요청 중...", () => postRobot("/api/robot/resume", { confirm: "재개" }));
}

// '이 물체 집기'(2026-12-11): 눌린 물체 하나만 실기로 집는다. 서버 규칙은 dashboard/robot_control.py pick_action.
function setPickMsg(kind, text) {
  const el = document.getElementById("pick-msg");
  if (!el) return;
  el.className = "teach-msg num" + (kind ? " is-" + kind : "");
  el.textContent = text;
}

function renderPickControls() {
  const running = !!STATE.pick?.running || STATE.pickBusy === true;
  const online = !!STATE.robot?.online;
  for (const btn of document.querySelectorAll(".btn-pick")) {
    btn.disabled = running || !online;
    btn.title = running ? "집기를 실행 중입니다" : !online ? "로봇 서버에 연결되지 않았습니다" : "";
  }
  const bar = document.getElementById("pick-bar");
  if (bar) bar.hidden = !running;
  const txt = document.getElementById("pick-bar-text");
  if (txt) txt.textContent = STATE.pick?.pid ? `집기 실행 중 (pid ${STATE.pick.pid})` : "집기 실행 중";
}

async function onPickClick(btn) {
  const tid = Number(btn.dataset.pickTrackId);
  const obj = (STATE.vision?.objects || []).find((o) => o.track_id === tid);
  if (!obj) return;
  const matLabel = { paper: "종이", vinyl: "비닐", plastic: "플라스틱" }[obj.material] || obj.material;
  const x = Number(obj.x_cm);
  const y = Number(obj.y_cm);
  const label = `#${obj.track_id} ${matLabel}`;
  if (!window.confirm(`${label} (${x.toFixed(1)}, ${y.toFixed(1)}) 을 집을까요?`)) return;
  STATE.pickBusy = true;
  renderPickControls();
  setPickMsg("", "집기 시작 요청 중...");
  try {
    const res = await postRobot("/api/robot/pick", { x_cm: x, y_cm: y, label });
    setPickMsg("ok", res.message);
  } catch (err) {
    setPickMsg("err", "실패: " + err.message);
  } finally {
    STATE.pickBusy = false;
    await refreshStatus();
  }
}

async function onPickStopClick() {
  try {
    const res = await postRobot("/api/robot/pick_stop", {});
    setPickMsg("ok", res.message);
  } catch (err) {
    setPickMsg("err", "정지 실패: " + err.message);
  } finally {
    await refreshStatus();
  }
}

async function onPoseLabelSubmit(ev) {
  ev.preventDefault();
  const note = document.getElementById("pose-label-note")?.value || "";
  await runTeachAction("정답 자세 저장 중...", () => postRobot("/api/robot/pose_label", { note }));
}

function renderRules() {
  const list = document.getElementById("rules-list");
  if (!list) return;
  const items = [
    ["집게 열림 40° 고정", "30° 무반응(3/20) 해결 · 40° 0/20 무반응 확정"],
    ["extended_verified 프로필", "토크 ON 65.4→76.4 통과(|ΔJ2|≤0.94°, Δz≤0.95cm)"],
    ["5×5cm 중심 판정", "종이(-0.1,23.4) · 비닐(11.33,10.94) · 플라스틱(-13.13,8.34)"],
  ];
  list.innerHTML = items
    .map(
      ([t, s]) => `<li class="list-item"><div class="list-main"><span class="list-title">${escapeHtml(t)}</span><span class="list-sub num">${escapeHtml(s)}</span></div></li>`
    )
    .join("");
}

function renderModels(models) {
  const badge = document.getElementById("badge-models");
  const list = document.getElementById("models-list");
  const arr = (models || []).filter((m) => !String(m.category || "").includes("서브챗"));
  setBadge(badge, "info", `${arr.length}종`);
  const statusMap = {
    ready: ["ok", "준비됨"],
    active: ["info", "가동 중"],
    warn: ["warn", "교체 평가"],
    err: ["err", "오류"],
  };
  list.innerHTML = arr
    .map((m) => {
      const [kind, label] = statusMap[m.status] || ["info", m.status || "대기"];
      return `<li class="list-item">
        <div class="list-main">
          <span class="list-title">${escapeHtml(m.category)} · ${escapeHtml(m.name)}</span>
          <span class="list-sub">${escapeHtml(m.role)} · <span class="num">${escapeHtml(m.metric || "")}</span></span>
        </div>
        <span class="badge badge-${kind === "ok" ? "ok" : kind === "err" ? "err" : kind === "info" ? "info" : "warn"}">${iconSvg(kind === "info" ? "warn" : kind)}<span>${escapeHtml(label)}</span></span>
      </li>`;
    })
    .join("");
}

function renderTasks(tasks) {
  const badge = document.getElementById("badge-tasks");
  const list = document.getElementById("tasks-list");
  const arr = tasks || [];
  const doneCnt = arr.filter((t) => t.status === "done").length;
  setBadge(badge, doneCnt === arr.length && arr.length > 0 ? "ok" : "info", `${doneCnt}/${arr.length} 완료`);
  const statusMap = {
    done: ["ok", "완료"],
    in_progress: ["info", "진행 중"],
    pending: ["warn", "대기"],
    failed: ["err", "실패"],
  };
  list.innerHTML = arr
    .map((t) => {
      const [kind, label] = statusMap[t.status] || ["warn", t.status || "대기"];
      return `<li class="list-item">
        <div class="list-main">
          <span class="list-title">${escapeHtml(t.title)}</span>
          <span class="list-sub">${escapeHtml(t.owner || "-")} · ${escapeHtml(t.summary || "")}</span>
        </div>
        <span class="badge badge-${kind === "ok" ? "ok" : kind === "err" ? "err" : kind === "info" ? "info" : "warn"}">${iconSvg(kind === "info" ? "warn" : kind)}<span>${escapeHtml(label)}</span></span>
      </li>`;
    })
    .join("");
}

function renderExperiments(items) {
  const badge = document.getElementById("badge-experiments");
  const list = document.getElementById("experiments-list");
  const exps = items || [];
  setBadge(badge, "info", exps.length + "건");
  list.innerHTML = exps
    .map(
      (e) => `<li class="list-item">
        <div class="list-main">
          <span class="list-title">${escapeHtml(e.title)}</span>
          <span class="list-sub">${escapeHtml(e.name)} · ${escapeHtml(e.updated_at)}</span>
        </div>
        <button type="button" class="btn btn-sm btn-open-exp" data-exp="${escapeHtml(e.name)}">원문 보기</button>
      </li>`
    )
    .join("");
}

async function runIkPreview(j5Override = null) {
  const box = document.getElementById("ik-result");
  const x = document.getElementById("ik-x").value;
  const y = document.getElementById("ik-y").value;
  const z = document.getElementById("ik-z").value;
  const profile = document.getElementById("ik-profile").value;
  const mode = document.getElementById("ik-mode").value;
  const j5 = j5Override != null ? String(j5Override) : "90";
  const q = new URLSearchParams({ x, y, z, profile, mode, j5, j6: "40" });

  box.className = "ik-result num";
  box.textContent = "IK 경로 계산 중...";
  try {
    const res = await (await fetch("/api/twin/preview?" + q.toString(), { cache: "no-store" })).json();
    if (!res.path_ok) {
      box.className = "ik-result num is-err";
      box.textContent = "거부 · " + (res.reason || "도달 불가");
      window.DOFBOT_TWIN?.clearPreview();
      return;
    }
    box.className = "ik-result num is-ok";
    box.innerHTML =
      `<strong>통과 (${escapeHtml(res.approach_class)})</strong> · 기울기 ${res.tilt_from_vertical_deg}° · 부하 ${res.shoulder_load} · 패드 최저 ${res.pad_low_cm}cm<br>` +
      `관절: [${res.servo_deg.map((v) => Number(v).toFixed(1)).join(", ")}]`;
    window.DOFBOT_TWIN?.showPreview(res);
    announce(`IK 경로 미리보기 완료: ${res.approach_class}, 부하 ${res.shoulder_load}`);
  } catch (err) {
    box.className = "ik-result num is-err";
    box.textContent = "요청 오류: " + err.message;
  }
}

async function loadScene() {
  try {
    STATE.scene = await (await fetch("/api/twin/scene", { cache: "no-store" })).json();
    renderRibbonOverlay();
  } catch (_) {}
}

async function refreshStatus() {
  try {
    const [statusResp, poseResp] = await Promise.all([
      fetch("/api/status", { cache: "no-store" }),
      fetch("/api/twin/pose", { cache: "no-store" }),
    ]);
    if (!statusResp.ok) throw new Error("HTTP " + statusResp.status);
    const data = await statusResp.json();
    const pose = poseResp.ok ? await poseResp.json() : null;

    document.getElementById("last-updated").textContent = (data.generated_at || "").split(" ").pop() || "-";
    STATE.urls.local = data.network?.local_url || STATE.urls.local;
    STATE.urls.tailscale = data.network?.tailscale_url || null;
    const tsBtn = document.getElementById("btn-copy-ts");
    tsBtn.disabled = !STATE.urls.tailscale;
    tsBtn.title = STATE.urls.tailscale || "Tailscale IP 감지 안 됨";

    updateCameraCard("ribbon", data.cameras);
    updateCameraCard("wrist", data.cameras);
    renderCalibration(data.calibration);
    if (pose) renderTwinPose(pose);
    renderTeach(data.robot);
    STATE.pick = data.pick || null;
    renderPickControls();
    renderRules();
    renderModels(data.models);
    renderTasks(data.tasks);
    renderExperiments(data.experiments);
  } catch (err) {
    announce("상태 조회 실패: " + err.message);
  }
}

async function openExperiment(name, triggerEl) {
  STATE.lastTrigger = triggerEl;
  const dlg = document.getElementById("exp-dialog");
  document.getElementById("exp-dialog-title").textContent = name;
  document.getElementById("exp-dialog-body").textContent = "불러오는 중...";
  dlg.showModal();
  try {
    const data = await (await fetch("/api/experiment/" + encodeURIComponent(name))).json();
    document.getElementById("exp-dialog-body").textContent = data.markdown || data.error || "내용 없음";
  } catch (err) {
    document.getElementById("exp-dialog-body").textContent = "읽기 실패: " + err.message;
  }
}

function openCalibOverlay(triggerEl) {
  STATE.lastTrigger = triggerEl;
  const dlg = document.getElementById("calib-dialog");
  const meta = document.getElementById("calib-dialog-meta");
  const img = document.getElementById("calib-overlay-img");
  const c = STATE.calib || {};
  meta.textContent = c.ready
    ? `측정 ${c.measured} · 위치 (${(c.C_cm || []).join(", ")})cm · 높이 ${c.height_cm}cm · 기울기 ${c.tilt_deg}° · 마커 ${c.marker_count}개 · 평균 ${c.err_px}px (최대 ${c.max_err_px}px)`
    : "보정 데이터 없음";
  img.src = "/api/calib/overlay.jpg?t=" + Date.now();
  dlg.showModal();
}

function copyText(text, label) {
  if (!text) return;
  navigator.clipboard?.writeText(text).then(
    () => announce(`${label}를 복사했습니다: ${text}`),
    () => announce(`복사 실패. 직접 선택하세요: ${text}`)
  );
}

function setAutoUpdate(enabled) {
  STATE.autoUpdate = enabled;
  const btn = document.getElementById("btn-toggle-auto");
  btn.setAttribute("aria-pressed", String(!enabled));
  btn.textContent = enabled ? "일시정지" : "재개";
  if (STATE.timerId) {
    clearInterval(STATE.timerId);
    STATE.timerId = null;
  }
  if (STATE.visionTimerId) {
    clearInterval(STATE.visionTimerId);
    STATE.visionTimerId = null;
  }
  if (enabled) {
    STATE.timerId = setInterval(refreshStatus, 2500);
    STATE.visionTimerId = setInterval(() => refreshVision(false), 200);
  }
  refreshStatus();
  refreshVision(false);
}

function setupTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const activate = (tab) => {
    for (const t of tabs) {
      const sel = t === tab;
      t.setAttribute("aria-selected", String(sel));
      t.tabIndex = sel ? 0 : -1;
      const panel = document.getElementById(t.getAttribute("aria-controls"));
      if (panel) panel.hidden = !sel;
    }
  };
  tabs.forEach((t, idx) => {
    t.addEventListener("click", () => activate(t));
    t.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        ev.preventDefault();
        const next = tabs[(idx + (ev.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
        activate(next);
        next.focus();
      }
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  loadScene();

  for (const id of ["ov-objects", "ov-sheets", "ov-arc", "ov-markers"]) {
    document.getElementById(id)?.addEventListener("change", () => {
      renderRibbonOverlay();
      if (id === "ov-objects") {
        const show = document.getElementById("ov-objects")?.checked ?? true;
        window.DOFBOT_TWIN?.updateObjects(STATE.vision?.objects || [], STATE.vision?.decision || null, show);
      }
    });
  }
  document.getElementById("btn-vision-refresh")?.addEventListener("click", () => refreshVision(true));
  document.getElementById("btn-mode-task1")?.addEventListener("click", () => {
    const clip = document.getElementById("clip-model-select")?.value || "siglip2";
    setVisionMode("task1_yolo", clip);
  });
  document.getElementById("btn-mode-task2")?.addEventListener("click", () => {
    const clip = document.getElementById("clip-model-select")?.value || "siglip2";
    setVisionMode("task2_yolo_clip", clip);
  });
  document.getElementById("clip-model-select")?.addEventListener("change", (ev) => {
    setVisionMode("task2_yolo_clip", ev.currentTarget.value);
  });
  loadVisionMode();
  document.getElementById("btn-pick-stop")?.addEventListener("click", onPickStopClick);
  document.getElementById("live-objects-list")?.addEventListener("click", (ev) => {
    const pickBtn = ev.target.closest(".btn-pick");
    if (pickBtn) {
      if (!pickBtn.disabled) onPickClick(pickBtn);
      return;
    }
    const btn = ev.target.closest(".vision-row");
    if (!btn) return;
    const tid = Number(btn.dataset.trackId);
    const obj = (STATE.vision?.objects || []).find((o) => o.track_id === tid);
    if (!obj) return;
    const gx = Array.isArray(obj.grasp_xy_cm) ? obj.grasp_xy_cm[0] : obj.x_cm;
    const gy = Array.isArray(obj.grasp_xy_cm) ? obj.grasp_xy_cm[1] : obj.y_cm;
    document.getElementById("ik-x").value = gx;
    document.getElementById("ik-y").value = gy;
    document.getElementById("ik-z").value = obj.pick_z_cm ?? 3.5;
    document.getElementById("ik-profile").value = "conservative";
    document.getElementById("ik-mode").value = "auto";
    if (obj.ik_preview && !obj.ik_preview.fast_preview) {
      const box = document.getElementById("ik-result");
      const res = obj.ik_preview;
      if (!res.path_ok) {
        if (box) {
          box.className = "ik-result num is-err";
          box.textContent = "계획 불가 · " + (res.reason || obj.ik_reason || "도달 불가");
        }
        window.DOFBOT_TWIN?.clearPreview();
        return;
      }
      if (box) {
        box.className = "ik-result num is-ok";
        box.innerHTML =
          `<strong>계획 통과 (${escapeHtml(res.approach_class)})</strong> · 기울기 ${res.tilt_from_vertical_deg}° · 부하 ${res.shoulder_load} · 패드 최저 ${res.pad_low_cm}cm<br>` +
          `관절: [${res.servo_deg.map((v) => Number(v).toFixed(1)).join(", ")}]`;
      }
      window.DOFBOT_TWIN?.showPreview(res);
      announce(`계획기 IK 미리보기 완료: ${res.approach_class}, 부하 ${res.shoulder_load}`);
      return;
    }
    runIkPreview(obj.recommended_j5_deg ?? 90);
  });
  document.getElementById("btn-twin-reset")?.addEventListener("click", () => window.DOFBOT_TWIN?.resetView());
  document.getElementById("btn-twin-compare")?.addEventListener("click", (ev) => {
    const on = window.DOFBOT_TWIN?.toggleCompare();
    ev.currentTarget.textContent = on ? "전체" : "측면";
  });
  document.getElementById("btn-twin-clear")?.addEventListener("click", () => {
    window.DOFBOT_TWIN?.clearPreview();
    const box = document.getElementById("ik-result");
    if (box) {
      box.className = "ik-result num";
      box.textContent = "유령 팔을 지웠습니다.";
    }
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = IK_PRESETS[btn.dataset.preset];
      if (!p) return;
      document.getElementById("ik-x").value = p.x;
      document.getElementById("ik-y").value = p.y;
      document.getElementById("ik-z").value = p.z;
      document.getElementById("ik-profile").value = p.profile;
      document.getElementById("ik-mode").value = p.mode;
      runIkPreview();
    });
  });
  document.getElementById("ik-form")?.addEventListener("submit", (ev) => {
    ev.preventDefault();
    runIkPreview();
  });

  document.getElementById("btn-refresh").addEventListener("click", () => {
    refreshStatus();
    refreshVision(true);
    announce("상태를 새로고침했습니다.");
  });
  document.getElementById("btn-toggle-auto").addEventListener("click", () => setAutoUpdate(!STATE.autoUpdate));
  document.getElementById("btn-copy-local").addEventListener("click", () => copyText(STATE.urls.local, "로컬 주소"));
  document.getElementById("btn-copy-ts").addEventListener("click", () => copyText(STATE.urls.tailscale, "Tailscale 주소"));
  document.getElementById("btn-open-calib").addEventListener("click", (ev) => openCalibOverlay(ev.currentTarget));
  document.getElementById("btn-torque")?.addEventListener("click", onTorqueClick);
  document.getElementById("btn-resume")?.addEventListener("click", onResumeClick);
  document.getElementById("pose-label-form")?.addEventListener("submit", onPoseLabelSubmit);
  document.getElementById("experiments-list").addEventListener("click", (ev) => {
    const btn = ev.target.closest(".btn-open-exp");
    if (btn) openExperiment(btn.dataset.exp, btn);
  });
  for (const [dlgId, closeId] of [
    ["exp-dialog", "btn-close-dialog"],
    ["calib-dialog", "btn-close-calib"],
  ]) {
    const dlg = document.getElementById(dlgId);
    document.getElementById(closeId).addEventListener("click", () => dlg.close());
    dlg.addEventListener("close", () => {
      if (STATE.lastTrigger && typeof STATE.lastTrigger.focus === "function") STATE.lastTrigger.focus();
    });
  }

  setAutoUpdate(true);
});
