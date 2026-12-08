import * as T from "three";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";

const view = document.getElementById("viewport");
const noteEl = document.getElementById("model-note");
if (view) {
  const token = (name, fallback) =>
    getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

  const world = new T.Scene();
  world.background = new T.Color(token("--color-bg-subtle", "#f2f4f6"));

  const renderer = new T.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  view.append(renderer.domElement);

  const camera = new T.PerspectiveCamera(34, 1, 0.1, 300);
  camera.up.set(0, 0, 1);

  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.minDistance = 18;
  orbit.maxDistance = 110;
  orbit.maxPolarAngle = Math.PI * 0.49;

  function resetView() {
    camera.position.set(-44, -22, 26);
    orbit.target.set(0, 10, 6);
    orbit.update();
  }
  resetView();

  let compareMode = false;
  function toggleCompare() {
    compareMode = !compareMode;
    if (compareMode) {
      camera.position.set(-62, 0, 20);
      orbit.target.set(0, 6, 7);
      orbit.update();
    } else {
      resetView();
    }
    return compareMode;
  }

  const sunlight = new T.DirectionalLight(0xffffff, 2.2);
  sunlight.position.set(18, -32, 70);
  world.add(new T.HemisphereLight(0xfbfcfe, 0x9aa4b2, 2.0), sunlight);

  const mat = (color, alpha = 1) =>
    new T.MeshStandardMaterial({
      color,
      roughness: 0.6,
      metalness: 0.14,
      transparent: alpha < 1,
      opacity: alpha,
      depthWrite: alpha === 1,
    });

  const vec = (a) => new T.Vector3(a[0], a[1], a[2]);
  const cylinder = new T.CylinderGeometry(1, 1, 1, 20);
  const sphere = new T.SphereGeometry(1, 20, 12);

  function addMesh(parent, shape, material) {
    const obj = new T.Mesh(shape, material);
    parent.add(obj);
    return obj;
  }

  function addLine(parent, points, color) {
    const geo = new T.BufferGeometry().setFromPoints(points.map(vec));
    const obj = new T.Line(geo, new T.LineBasicMaterial({ color }));
    parent.add(obj);
    return obj;
  }

  function segment(obj, a, b, r) {
    const d = b.clone().sub(a);
    obj.position.copy(a).addScaledVector(d, 0.5);
    obj.scale.set(r, d.length(), r);
    obj.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), d.normalize());
  }

  function matrix4FromRows(rows) {
    return new T.Matrix4().set(...rows.flat());
  }

  function attachFrame(obj, m) {
    obj.matrixAutoUpdate = false;
    obj.matrix.copy(m);
    obj.matrixWorldNeedsUpdate = true;
  }

  const BODY_LOOK = {
    green: [0x0d803d, 0.45, 0.25],
    black: [0x111317, 0.6, 0.0],
    dark: [0x1b1f26, 0.5, 0.1],
    silver: [0xbdbfc4, 0.35, 0.45],
    brass: [0xcc9e4d, 0.4, 0.4],
    white: [0xe6e6e0, 0.7, 0.0],
  };
  const bodyMats = Object.fromEntries(
    Object.entries(BODY_LOOK).map(([k, [c, rough, metal]]) => [
      k,
      new T.MeshStandardMaterial({ color: c, roughness: rough, metalness: metal }),
    ])
  );
  const ghostBodyMat = new T.MeshStandardMaterial({
    color: 0xff6600,
    roughness: 0.6,
    metalness: 0.0,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
  });

  const grid = new T.GridHelper(68, 34, 0x9aa4b2, 0xd9dee5);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = -0.12;
  world.add(grid);

  const details = new T.Group();
  world.add(details);

  const liveObjects = new T.Group();
  details.add(liveObjects);

  function disposeGroupChildren(grp) {
    while (grp.children.length) {
      const ch = grp.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) {
        if (Array.isArray(ch.material)) ch.material.forEach((m) => m.dispose());
        else ch.material.dispose();
      }
    }
  }

  function flatQuad(pts, z, color, order) {
    const shape = new T.Shape(pts.map(([x, y]) => new T.Vector2(x, y)));
    const m = new T.Mesh(
      new T.ShapeGeometry(shape),
      new T.MeshBasicMaterial({
        color,
        side: T.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: -order,
        polygonOffsetUnits: -order,
      })
    );
    m.position.z = z;
    m.renderOrder = order;
    details.add(m);
    return m;
  }

  const geometries = new Map();
  function buildArm(ghost = false) {
    const group = new T.Group();
    world.add(group);
    const bodyMat = mat(ghost ? 0xea580c : 0x52606f, ghost ? 0.35 : 1);
    const metalMat = mat(ghost ? 0xf28a45 : 0x2b3440, ghost ? 0.35 : 1);
    const bones = Array.from({ length: 5 }, () => addMesh(group, cylinder, bodyMat));
    const joints = Array.from({ length: 5 }, () => addMesh(group, sphere, metalMat));
    const parts = new Map();
    const meters = new T.Matrix4().makeScale(100, 100, 100);
    let bodyPieces = null;
    let lastGeo = null;

    return {
      group,
      addPart(name, shape) {
        if (!parts.has(name)) {
          parts.set(name, addMesh(group, shape, name.includes("link2") ? bodyMat : metalMat));
        }
        if (lastGeo) this.update(lastGeo);
      },
      setBody(pieces, sim) {
        bodyPieces = pieces.map(({ link, color, geometry }) => {
          const m = addMesh(group, geometry, ghost ? ghostBodyMat : bodyMats[color] || bodyMat);
          const lift = link === 0 ? sim.base_z_m : link === 1 ? sim.lift1_m : 0;
          return { link, mesh: m, lift: new T.Matrix4().makeTranslation(0, 0, lift) };
        });
        for (const b of bones) b.visible = false;
        for (const j of joints) j.visible = false;
        const arm5 = parts.get("arm_link5");
        if (arm5) {
          arm5.removeFromParent();
          parts.delete("arm_link5");
        }
        if (lastGeo) this.update(lastGeo);
      },
      update(g) {
        if (!g) return;
        lastGeo = g;
        if (bodyPieces) {
          for (const p of bodyPieces) {
            const base = p.link ? matrix4FromRows(g.link_matrices[p.link - 1]) : new T.Matrix4();
            attachFrame(p.mesh, meters.clone().multiply(base).multiply(p.lift));
          }
        } else {
          const origins = g.link_matrices.map((m) => vec([m[0][3] * 100, m[1][3] * 100, m[2][3] * 100]));
          const p = [vec(g.points_cm[0]), origins[0], ...g.points_cm.slice(1, -1).map(vec)];
          bones.forEach((b, i) => {
            b.visible = true;
            segment(b, p[i], p[i + 1], [2.6, 2.0, 1.05, 1.0, 0.9][i]);
            joints[i].position.copy(p[i + 1]);
            joints[i].scale.setScalar(i === 0 ? 2.1 : 1.35);
            joints[i].visible = true;
          });
        }
        const j5 = meters.clone().multiply(matrix4FromRows(g.j5_matrix));
        for (const [name, local] of Object.entries(g.gripper_local || {})) {
          if (name !== "arm_link5" && parts.has(name)) {
            attachFrame(parts.get(name), j5.clone().multiply(matrix4FromRows(local)));
          }
        }
      },
    };
  }

  const currentArm = buildArm(false);
  const ghostArm = buildArm(true);
  currentArm.group.visible = false;
  ghostArm.group.visible = false;
  let traceLine = null;

  function clearPreview() {
    ghostArm.group.visible = false;
    if (traceLine) {
      world.remove(traceLine);
      traceLine.geometry.dispose();
      traceLine.material.dispose();
      traceLine = null;
    }
  }

  function updatePose(geo) {
    if (!geo) return;
    currentArm.group.visible = true;
    currentArm.update(geo);
  }

  function updateObjects(objects, decision, visible = true) {
    disposeGroupChildren(liveObjects);
    liveObjects.visible = Boolean(visible);
    if (!visible || !Array.isArray(objects) || !objects.length) return;

    const palette = {
      paper: 0x38bdf8,
      vinyl: 0x34d399,
      plastic: 0xfb923c,
      other: 0xa78bfa,
    };
    const nextId = decision?.next_track_id ?? null;

    for (const o of objects) {
      const x = Number(o.x_cm);
      const y = Number(o.y_cm);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;

      const isTarget = nextId != null && o.track_id === nextId;
      const hasOverlap = Array.isArray(o.overlaps) && o.overlaps.some((x) => Number(x.overlap_cm2) > 0);
      const col = palette[o.material] || palette.other;
      const h = Math.max(1.2, Math.min(9.5, Number(o.height_cm) || 3.5));

      const objMat = new T.MeshStandardMaterial({
        color: col,
        roughness: 0.45,
        metalness: 0.1,
        transparent: true,
        opacity: isTarget ? 0.82 : 0.56,
        depthWrite: false,
      });

      const fp = Array.isArray(o.footprint_cm) ? o.footprint_cm : [];
      if (fp.length >= 3) {
        const shape = new T.Shape(fp.map(([px, py]) => new T.Vector2(Number(px), Number(py))));
        const ext = addMesh(
          liveObjects,
          new T.ExtrudeGeometry(shape, { depth: h, bevelEnabled: false }),
          objMat
        );
        ext.position.z = 0.08;

        const loopPts = fp.map(([px, py]) => new T.Vector3(Number(px), Number(py), 0.22));
        const loop = new T.LineLoop(
          new T.BufferGeometry().setFromPoints(loopPts),
          new T.LineBasicMaterial({ color: isTarget ? 0x1b64da : hasOverlap ? 0xd92b3a : col })
        );
        liveObjects.add(loop);
      } else {
        const r = Math.max(1.4, Math.min(4.5, (Number(o.width_cm) || 4.0) * 0.5));
        const cyl = addMesh(liveObjects, new T.CylinderGeometry(r, r, h, 24), objMat);
        cyl.rotation.x = Math.PI / 2;
        cyl.position.set(x, y, h * 0.5 + 0.08);

        const ring = addMesh(
          liveObjects,
          new T.RingGeometry(r, r + (isTarget ? 0.55 : 0.35), 32),
          new T.MeshBasicMaterial({
            color: isTarget ? 0x1b64da : hasOverlap ? 0xd92b3a : col,
            side: T.DoubleSide,
          })
        );
        ring.position.set(x, y, 0.2);
      }

      if (isTarget && Array.isArray(o.sheet_center_cm) && o.sheet_center_cm.length >= 2) {
        const sx = Number(o.sheet_center_cm[0]);
        const sy = Number(o.sheet_center_cm[1]);
        if (Number.isFinite(sx) && Number.isFinite(sy)) {
          const apexZ = Math.max(h + 5.0, 11.0);
          const pts = [];
          const steps = 18;
          for (let i = 0; i <= steps; i++) {
            const t = i / steps;
            const mt = 1 - t;
            const px = mt * mt * x + 2 * mt * t * ((x + sx) * 0.5) + t * t * sx;
            const py = mt * mt * y + 2 * mt * t * ((y + sy) * 0.5) + t * t * sy;
            const pz = mt * mt * h + 2 * mt * t * apexZ + t * t * 2.5;
            pts.push([px, py, pz]);
          }
          addLine(liveObjects, pts, 0x1b64da);
        }
      }
    }
  }

  function showPreview(preview) {
    clearPreview();
    if (!preview?.path_ok || !preview.geometry) return;
    ghostArm.update(preview.geometry);
    ghostArm.group.visible = true;
    if (Array.isArray(preview.path_cm) && preview.path_cm.length >= 2) {
      traceLine = addLine(world, preview.path_cm, 0xea580c);
    }
  }

  window.DOFBOT_TWIN = { updatePose, updateObjects, showPreview, clearPreview, resetView, toggleCompare };

  function resize() {
    const w = view.clientWidth;
    const h = view.clientHeight;
    if (w > 0 && h > 0) {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    }
  }
  new ResizeObserver(resize).observe(view);
  resize();

  (function loop() {
    renderer.render(world, camera);
    requestAnimationFrame(loop);
  })();

  // 비동기 3D 씬 · 메시 로딩
  (async () => {
    const config = await (await fetch("/api/twin/scene", { cache: "no-store" })).json();

    // 23cm 작업 호
    const [acx, acy] = config.arc_center_cm || [0, 4.8];
    const arcR = Number(config.radius_cm || 23);
    const arcPts = Array.from({ length: 91 }, (_, i) => [
      acx + arcR * Math.cos((i * Math.PI) / 90),
      acy + arcR * Math.sin((i * Math.PI) / 90),
      0.12,
    ]);
    addLine(details, arcPts, 0x1b64da);
    addLine(details, [[acx + arcR, acy, 0.12], [acx - arcR, acy, 0.12]], 0x94a3b8);

    // 보정 마커판
    const mb = config.marker_board || {};
    if (mb.plate) {
      const plate = mb.plate.map((p) => [p[0], p[1], 0.05]);
      addLine(details, [...plate, plate[0]], 0x64748b);
    }
    for (const pc of mb.pieces || []) {
      flatQuad(pc.outline_cm, 0.08, 0xe8eaee, 1);
    }
    for (const corners of Object.values(mb.markers || {})) {
      flatQuad(corners, 0.12, 0x1a1c20, 2);
    }

    // 12-07 실측 5x5cm 색종이 3곳
    const binColors = { paper: 0x1b64da, vinyl: 0x0a7a4b, plastic: 0xea7814 };
    for (const [matName, info] of Object.entries(config.bins || {})) {
      const [bx, by] = info.center_cm;
      const [bw, bh] = info.size_cm || [5, 5];
      const box = addMesh(details, new T.BoxGeometry(bw, bh, 0.16), mat(binColors[matName] || 0x64748b, 0.88));
      box.position.set(bx, by, 0.14);
      box.rotation.z = ((info.yaw_deg || 0) * Math.PI) / 180;
    }

    // 그리퍼 STL 로딩
    const stlLoader = new STLLoader();
    const stlNames = (config.available_meshes || []).filter((n) => n !== "arm_link5");
    await Promise.all(
      stlNames.map(async (name) => {
        const shape = await stlLoader.loadAsync("/assets/gripper/" + name + ".STL");
        geometries.set(name, shape);
        currentArm.addPart(name, shape);
        ghostArm.addPart(name, shape);
      })
    );

    // DOFBOT 몸통 OBJ 로딩
    const sim = config.sim_body || {};
    const files = sim.meshes || [];
    if (files.length) {
      if (noteEl) noteEl.textContent = `팔 모델 로딩 0/${files.length}`;
      const objLoader = new OBJLoader();
      let done = 0;
      const pieces = await Promise.all(
        files.map(async (file) => {
          const m = file.match(/^body_(base_link|link[1-5])_([a-z]+)\.obj$/);
          if (!m) return [];
          const [, link, color] = m;
          const grp = await objLoader.loadAsync("/assets/body/" + file);
          done += 1;
          if (noteEl) noteEl.textContent = `팔 모델 로딩 ${done}/${files.length}`;
          return grp.children
            .filter((c) => c.isMesh)
            .map((c) => {
              c.geometry.computeVertexNormals();
              return { link: link === "base_link" ? 0 : Number(link.slice(4)), color, geometry: c.geometry };
            });
        })
      );
      const flat = pieces.flat();
      currentArm.setBody(flat, sim);
      ghostArm.setBody(flat, sim);
    }
    if (noteEl) noteEl.textContent = "";

    // 초기 자세 즉시 표시
    const pose = await (await fetch("/api/twin/pose", { cache: "no-store" })).json();
    if (pose?.geometry) updatePose(pose.geometry);
  })().catch((err) => {
    if (noteEl) noteEl.textContent = "단순 모델 표시 (" + (err?.message || "오류") + ")";
  });
}
