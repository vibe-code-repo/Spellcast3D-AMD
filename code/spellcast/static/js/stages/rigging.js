// Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
// Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
// Rig (the page "rigging"; the hub's stage "rig"): each prop gets a skeleton and skin weights from SkinTokens
// (adapters/skintokens.py), laid into a copy of its model so its textures stay. The workbench is a test bench for the
// rig: the rigged model with its skeleton drawn over it (lines and joints), a bone picked by a click on a joint or in
// the list, turned with three sliders (the mesh follows live: the skinning), a weight view (the picked bone's
// influence painted on the vertices, blue = none, red = full), Rest pose, and a small test animation (the picked bone
// waves, or every bone sways a little). The settings pick the device (graphics card or CPU), the model rigged (the
// baked low poly when there is one, else the detailed 3D model) and SkinTokens' clean-up of the weights. The rigged
// model is saved as <prop>_rigged.glb (here, or with Export all). The stage may be skipped (the header's "Skip").

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { api, propApi } from '../api.js';
import { h } from '../dom.js';
import { icon } from '../icons.js';
import { getProp, jobFor, projectId } from '../store.js';
import { queueSettings, startJob } from '../actions.js';
import { field, segmented, toggle } from '../controls.js';
import { attempt, toast } from '../ui.js';
import {
  boxFile, boxHeading, busyLayer, discordCorner, donateCorner, emptyState, errorLine, fadeIn, focusBox, gateLine, gateOpen,
  jobState, statsBlock, thumbUrl, toolGate,
} from './common.js';

const STAGE = 'rig';            // the hub's stage (store.workStage('rigging'))
const TOOL = 'skintokens';
const STALE = 'Its model changed after it was rigged: rig again';
const HELD = 'Its rig shows once the rigging job is done';

let host = null;
let ctx = null;
let view = null;
let shownId = null;

/** Why this prop cannot be rigged with its settings, or ''. */
function notReady(p) {
  const source = p.rig?.settings?.source || 'auto';
  if (!p.mesh?.glb && !p.projection?.glb) return 'This prop has no 3D model yet: make it in the 3D stage first.';
  if (source === 'low' && !p.projection?.glb) return 'This prop has no baked low poly yet: bake it in Projection, or pick Model: Auto.';
  return '';
}

const rigFresh = (p) => !!p.rig?.glb && !p.rig?.stale;

// ---- the 3D test bench ----------------------------------------------------------------------------------------------

const HEAT = [[0, 0, 0.55], [0, 0.45, 1], [0, 0.85, 0.35], [1, 0.9, 0], [1, 0.15, 0]];
function heat(t, out) {
  const x = Math.min(1, Math.max(0, t)) * (HEAT.length - 1);
  const i = Math.min(HEAT.length - 2, Math.floor(x));
  const f = x - i;
  for (let k = 0; k < 3; k++) out[k] = HEAT[i][k] + (HEAT[i + 1][k] - HEAT[i][k]) * f;
  return out;
}

/**
 * A small viewer of its own for a skinned GLB: orbit camera, the skeleton over the model, a picked bone, posing,
 * weight colours and the test animations. onPick(index) tells the page about a bone picked in the view.
 */
function rigViewer(onPick) {
  const el = h('div', { class: 'rig-view' });
  const canvasBox = h('div', { class: 'rig-canvas' });
  const note = h('div', { class: 'rig-note', hidden: true });
  el.append(canvasBox, note);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  canvasBox.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15171c);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x30343c, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 2.0);
  sun.position.set(2, 4, 3);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  const grid = new THREE.GridHelper(2, 20, 0x3a3f4a, 0x262a32);
  grid.visible = false;
  scene.add(grid);

  // The skeleton: a line per bone (joint to its parent) and a point per joint, always on top.
  const lineGeo = new THREE.BufferGeometry();
  const lines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ color: 0x7fd4ff, depthTest: false, transparent: true }));
  lines.renderOrder = 10;
  const pointGeo = new THREE.BufferGeometry();
  const points = new THREE.Points(pointGeo, new THREE.PointsMaterial({
    size: 9, sizeAttenuation: false, vertexColors: true, depthTest: false, transparent: true,
  }));
  points.renderOrder = 11;
  scene.add(lines, points);

  const state = {
    root: null, meshes: [], bones: [], rest: [], picked: -1, weights: false, skeleton: true, play: null, t0: 0,
    own: new Map(),   // mesh -> its own material, while the weight view replaces it
    dirty: true, alive: true, token: 0,
  };
  const tmp = new THREE.Vector3();

  function resize() {
    const w = canvasBox.clientWidth || 1;
    const hgt = canvasBox.clientHeight || 1;
    renderer.setSize(w, hgt, false);
    camera.aspect = w / hgt;
    camera.updateProjectionMatrix();
    state.dirty = true;
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvasBox);
  controls.addEventListener('change', () => { state.dirty = true; });

  function syncSkeleton() {
    const { bones } = state;
    if (!bones.length) {
      lines.visible = points.visible = false;
      return;
    }
    lines.visible = points.visible = state.skeleton;
    const seg = [];
    const pos = new Float32Array(bones.length * 3);
    const col = new Float32Array(bones.length * 3);
    bones.forEach((bone, i) => {
      bone.getWorldPosition(tmp);
      pos.set([tmp.x, tmp.y, tmp.z], i * 3);
      const picked = i === state.picked;
      col.set(picked ? [1, 0.55, 0.1] : [0.85, 0.95, 1], i * 3);
      if (bone.parent && bone.parent.isBone) {
        const p = bone.parent.getWorldPosition(new THREE.Vector3());
        seg.push(p.x, p.y, p.z, tmp.x, tmp.y, tmp.z);
      }
    });
    lineGeo.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3));
    pointGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    pointGeo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    lineGeo.computeBoundingSphere();
    pointGeo.computeBoundingSphere();
  }

  function weightMaterial(mesh) {
    const geo = mesh.geometry;
    const idx = geo.getAttribute('skinIndex');
    const wgt = geo.getAttribute('skinWeight');
    const n = geo.getAttribute('position').count;
    let color = geo.getAttribute('color');
    if (!color || color.count !== n) {
      color = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
      geo.setAttribute('color', color);
    }
    const bone = state.picked >= 0 ? mesh.skeleton.bones.indexOf(state.bones[state.picked]) : -1;
    const rgb = [0, 0, 0];
    for (let v = 0; v < n; v++) {
      let w = 0;
      if (bone >= 0 && idx && wgt) {
        for (let k = 0; k < 4; k++) if (idx.getComponent(v, k) === bone) w += wgt.getComponent(v, k);
      }
      heat(w, rgb);
      color.setXYZ(v, rgb[0], rgb[1], rgb[2]);
    }
    color.needsUpdate = true;
    return new THREE.MeshLambertMaterial({ vertexColors: true });
  }

  function syncMaterials() {
    for (const mesh of state.meshes) {
      if (state.weights) {
        if (!state.own.has(mesh)) state.own.set(mesh, mesh.material);
        const old = mesh.material;
        mesh.material = weightMaterial(mesh);
        if (old !== state.own.get(mesh)) old.dispose?.();
      } else if (state.own.has(mesh)) {
        mesh.material.dispose?.();
        mesh.material = state.own.get(mesh);
        state.own.delete(mesh);
      }
    }
    state.dirty = true;
  }

  function frame() {
    const box = new THREE.Box3().setFromObject(state.root);
    const size = box.getSize(new THREE.Vector3());
    const centre = box.getCenter(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 1e-3);
    const dist = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.1;
    camera.near = dist / 100;
    camera.far = dist * 100;
    camera.updateProjectionMatrix();
    camera.position.copy(centre).add(new THREE.Vector3(0.35, 0.25, 1).normalize().multiplyScalar(dist));
    controls.target.copy(centre);
    controls.update();
    grid.position.set(centre.x, box.min.y, centre.z);
    grid.scale.setScalar(Math.max(size.x, size.z) * 1.5 / 2);
  }

  function clear() {
    stop();
    for (const [mesh, own] of state.own) mesh.material = own;
    state.own.clear();
    if (state.root) {
      scene.remove(state.root);
      state.root.traverse((o) => {
        o.geometry?.dispose?.();
        const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
        for (const m of mats) {
          for (const v of Object.values(m)) if (v?.isTexture) v.dispose();
          m.dispose?.();
        }
      });
    }
    Object.assign(state, { root: null, meshes: [], bones: [], rest: [], picked: -1 });
    grid.visible = false;
    syncSkeleton();
  }

  async function load(url) {
    const token = ++state.token;
    clear();
    note.hidden = false;
    note.textContent = 'Loading the rigged model…';
    let gltf;
    try {
      gltf = await new GLTFLoader().loadAsync(url);
    } catch (e) {
      if (token === state.token) note.textContent = `The rigged model could not be shown: ${e?.message || e}`;
      return null;
    }
    if (token !== state.token || !state.alive) return null;
    const root = gltf.scene;
    const meshes = [];
    root.traverse((o) => { if (o.isSkinnedMesh) meshes.push(o); });
    const bones = [];
    const seen = new Set();
    for (const m of meshes) {
      for (const b of m.skeleton.bones) {
        if (!seen.has(b)) { seen.add(b); bones.push(b); }
      }
    }
    Object.assign(state, {
      root, meshes, bones, picked: -1,
      rest: bones.map((b) => ({ p: b.position.clone(), q: b.quaternion.clone(), s: b.scale.clone() })),
    });
    scene.add(root);
    root.updateMatrixWorld(true);
    frame();
    grid.visible = true;
    note.hidden = !!meshes.length;
    if (!meshes.length) note.textContent = 'This file holds no skinned mesh.';
    syncMaterials();
    syncSkeleton();
    state.dirty = true;
    return { bones: bones.map((b, i) => ({ index: i, name: b.name || `bone ${i}` })), meshes: meshes.length };
  }

  /** How many vertices the bone moves noticeably (weight > 0.1), per bone index. */
  function influence() {
    const counts = new Array(state.bones.length).fill(0);
    for (const m of state.meshes) {
      const idx = m.geometry.getAttribute('skinIndex');
      const wgt = m.geometry.getAttribute('skinWeight');
      if (!idx || !wgt) continue;
      const map = m.skeleton.bones.map((b) => state.bones.indexOf(b));
      for (let v = 0; v < idx.count; v++) {
        for (let k = 0; k < 4; k++) {
          if (wgt.getComponent(v, k) > 0.1) counts[map[idx.getComponent(v, k)]] += 1;
        }
      }
    }
    return counts;
  }

  function pick(i) {
    state.picked = i;
    syncSkeleton();
    if (state.weights) syncMaterials();
    state.dirty = true;
  }

  /** The picked bone turned by (x, y, z) degrees from its rest pose, in its own axes. */
  function pose(x, y, z) {
    const i = state.picked;
    if (i < 0) return;
    const e = new THREE.Euler(THREE.MathUtils.degToRad(x), THREE.MathUtils.degToRad(y), THREE.MathUtils.degToRad(z));
    state.bones[i].quaternion.copy(state.rest[i].q).multiply(new THREE.Quaternion().setFromEuler(e));
    syncSkeleton();
    state.dirty = true;
  }

  function restPose() {
    state.bones.forEach((b, i) => {
      b.position.copy(state.rest[i].p);
      b.quaternion.copy(state.rest[i].q);
      b.scale.copy(state.rest[i].s);
    });
    syncSkeleton();
    state.dirty = true;
  }

  function play(kind) {
    state.play = kind;
    state.t0 = performance.now();
  }

  function stop() {
    if (!state.play) return;
    state.play = null;
    restPose();
  }

  function animate(now) {
    const t = (now - state.t0) / 1000;
    const turn = new THREE.Quaternion();
    const axis = new THREE.Vector3();
    if (state.play === 'wave' && state.picked >= 0) {
      const i = state.picked;
      axis.set(0, 0, 1);
      turn.setFromAxisAngle(axis, Math.sin(t * 4) * THREE.MathUtils.degToRad(40));
      state.bones[i].quaternion.copy(state.rest[i].q).multiply(turn);
    } else if (state.play === 'sway') {
      state.bones.forEach((b, i) => {
        axis.set(Math.sin(i * 1.7), Math.cos(i * 2.3), Math.sin(i * 0.9)).normalize();
        turn.setFromAxisAngle(axis, Math.sin(t * 2.2 + i * 0.6) * THREE.MathUtils.degToRad(15));
        b.quaternion.copy(state.rest[i].q).multiply(turn);
      });
    }
    syncSkeleton();
  }

  // A click (not a drag) on or near a joint picks its bone.
  let down = null;
  renderer.domElement.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY }; });
  renderer.domElement.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4 || !state.bones.length || !state.skeleton) return;
    const rect = renderer.domElement.getBoundingClientRect();
    let best = -1;
    let bestD = 14;
    state.bones.forEach((b, i) => {
      b.getWorldPosition(tmp).project(camera);
      if (tmp.z > 1) return;
      const sx = (tmp.x + 1) / 2 * rect.width;
      const sy = (1 - tmp.y) / 2 * rect.height;
      const d = Math.hypot(sx - (e.clientX - rect.left), sy - (e.clientY - rect.top));
      if (d < bestD) { bestD = d; best = i; }
    });
    if (best >= 0) {
      pick(best);
      onPick(best);
    }
  });

  function loop(now) {
    if (!state.alive) return;
    requestAnimationFrame(loop);
    controls.update();
    if (state.play) {
      animate(now);
      state.dirty = true;
    }
    if (!state.dirty) return;
    state.dirty = false;
    renderer.render(scene, camera);
  }
  requestAnimationFrame(loop);

  return {
    el, load, pick, pose, restPose, play, stop, influence,
    clear,
    message(text) {
      clear();
      note.hidden = !text;
      note.textContent = text || '';
      state.dirty = true;
    },
    setWeights(on) { state.weights = on; syncMaterials(); },
    setSkeleton(on) { state.skeleton = on; syncSkeleton(); state.dirty = true; },
    playing: () => state.play,
    destroy() {
      state.alive = false;
      state.token++;
      clear();
      observer.disconnect();
      controls.dispose();
      lineGeo.dispose();
      pointGeo.dispose();
      renderer.dispose();
      renderer.forceContextLoss?.();
    },
  };
}

// ---- one prop -------------------------------------------------------------------------------------------------------

function slider(label, onInput) {
  const value = h('span', { class: 'rig-deg' }, '0°');
  const input = h('input', { type: 'range', min: -180, max: 180, step: 1, value: 0 });
  input.addEventListener('input', () => {
    value.textContent = `${input.value}°`;
    onInput();
  });
  const el = h('label', { class: 'rig-slider' }, h('span', { class: 'rig-axis' }, label), input, value);
  el.get = () => Number(input.value);
  el.set = (v) => { input.value = v; value.textContent = `${v}°`; };
  el.enable = (on) => { input.disabled = !on; };
  return el;
}

function buildProp(prop) {
  const id = prop.id;
  const cur = () => getProp(id) || prop;
  const set = (patch) => queueSettings(id, STAGE, patch);
  const s = cur().rig?.settings || {};

  // ---- left: the test bench ------------------------------------------------------------------------------------
  const boneSelect = h('select', { class: 'rig-bones', title: 'The bone to pose and to show the weights of' });
  const viewer = rigViewer((i) => { boneSelect.value = String(i); resetSliders(); syncTools(); });
  const busy = busyLayer(STAGE);
  const badges = h('div', { class: 'sv-badges' });
  const stageBox = h('div', { class: 'sv-stagebox dark rig-stagebox' }, viewer.el, badges, busy, donateCorner(), discordCorner());

  const sx = slider('X', () => viewer.pose(sx.get(), sy.get(), sz.get()));
  const sy = slider('Y', () => viewer.pose(sx.get(), sy.get(), sz.get()));
  const sz = slider('Z', () => viewer.pose(sx.get(), sy.get(), sz.get()));
  const resetSliders = () => { sx.set(0); sy.set(0); sz.set(0); };
  boneSelect.addEventListener('change', () => {
    viewer.stop();
    resetSliders();
    viewer.pick(Number(boneSelect.value));
    syncTools();
  });
  const skeletonBox = toggle(true, (v) => viewer.setSkeleton(v), 'Skeleton', 'Draws the bones over the model; a click on a joint picks its bone.');
  const weightsBox = toggle(false, (v) => viewer.setWeights(v), 'Weights',
    'Paints how strongly each vertex follows the picked bone: blue none, green some, red full.');
  const restBtn = h('button', { class: 'btn ghost small', title: 'Every bone back where the rig put it',
    onclick: () => { viewer.stop(); viewer.restPose(); resetSliders(); syncTools(); } }, icon('reset'), 'Rest pose');
  const waveBtn = h('button', { class: 'btn ghost small', title: 'The picked bone waves to and fro (about its Z axis)',
    onclick: () => { toggleAnim('wave'); } }, icon('video'), 'Wave bone');
  const swayBtn = h('button', { class: 'btn ghost small', title: 'Every bone sways a little: shows how the whole rig moves the model',
    onclick: () => { toggleAnim('sway'); } }, icon('orbit'), 'Sway all');
  function toggleAnim(kind) {
    if (viewer.playing() === kind) viewer.stop();
    else { resetSliders(); viewer.stop(); viewer.play(kind); }
    syncTools();
  }
  const tools = h('div', { class: 'rig-tools', hidden: true },
    h('div', { class: 'rig-row' }, h('span', { class: 'field-label' }, 'Bone'), boneSelect, skeletonBox, weightsBox),
    h('div', { class: 'rig-row' }, sx, sy, sz),
    h('div', { class: 'rig-row' }, restBtn, waveBtn, swayBtn));
  function syncTools() {
    const has = boneSelect.options.length > 0;
    const picked = has && boneSelect.value !== '' && Number(boneSelect.value) >= 0;
    for (const sl of [sx, sy, sz]) sl.enable(picked && !viewer.playing());
    waveBtn.disabled = !picked;
    waveBtn.classList.toggle('active', viewer.playing() === 'wave');
    swayBtn.classList.toggle('active', viewer.playing() === 'sway');
    swayBtn.disabled = !has;
  }
  const media = h('div', { class: 'sv-media rig-media' }, stageBox, tools);

  let shown = null;
  async function renderMedia(p) {
    const held = !!jobFor(STAGE, id);
    const stale = !!p.rig?.glb && p.rig?.stale;
    badges.replaceChildren(...(stale ? [h('span', { class: 'chip warn', title: STALE }, icon('alert'), STALE)] : []));
    const url = p.rig?.glb ? boxFile(p, p.rig.glb, STAGE) : null;
    const key = held ? 'held' : url || `none|${!!notReady(p)}`;
    if (key === shown) return;
    shown = key;
    if (held) {
      tools.hidden = true;
      viewer.message('');
      return;
    }
    if (!url) {
      tools.hidden = true;
      viewer.message(notReady(p) || 'Not rigged yet: press Rig on the right. SkinTokens finds a skeleton and skin weights '
        + '(from about a minute to half an hour on the graphics card: the more bones it finds, the longer).');
      return;
    }
    const loaded = await viewer.load(url);
    if (shown !== key) return;
    boneSelect.replaceChildren();
    if (!loaded) { tools.hidden = true; return; }
    const counts = viewer.influence();
    boneSelect.append(h('option', { value: '-1' }, '— pick a bone —'),
      ...loaded.bones.map((b) => h('option', { value: String(b.index) }, `${b.name} · ${counts[b.index].toLocaleString('en-US')} vertices`)));
    boneSelect.value = '-1';
    resetSliders();
    tools.hidden = false;
    syncTools();
  }

  // ---- right: settings and the button ---------------------------------------------------------------------------
  const heading = boxHeading();
  const device = segmented([
    { value: 'vulkan', label: 'Graphics card', title: 'Vulkan on the graphics card: from a minute to half an hour' },
    { value: 'cpu', label: 'CPU', title: 'Slower (often 2-3 times as long), but leaves the graphics card alone' },
  ], s.device || 'vulkan', (v) => set({ device: v }));
  const source = segmented([
    { value: 'auto', label: 'Auto', title: 'The baked low poly when there is one, else the detailed 3D model' },
    { value: 'low', label: 'Baked low poly', title: 'The clean, baked model of Projection: quick, ready for a game' },
    { value: 'high', label: '3D model', title: 'The detailed 3D model (or its Omni-Texture): slower' },
  ], s.source || 'auto', (v) => { set({ source: v }); sync(cur()); });
  const post = toggle(!!s.postprocess, (v) => set({ postprocess: v }), 'Clean up the weights',
    'SkinTokens’ surface-locality clean-up: keeps a bone from pulling on parts that are only near it in space.');
  const stats = h('div', { class: 'sv-group tight' });
  let starting = false;
  const rigLabel = h('span');
  const rigBtn = h('button', {
    class: 'btn primary big sv-wide',
    onclick: async () => {
      if (starting) return;
      starting = rigBtn.disabled = true;
      await attempt(() => startJob(STAGE, [id], { tool: TOOL }));
      starting = false;
      sync(cur());
    },
  }, icon('figure'), rigLabel);
  let saving = false;
  const saveBtn = h('button', {
    class: 'btn', title: 'Saves the rigged model as <prop>_rigged.glb in the prop’s folder of the project folder',
    onclick: async () => {
      if (saving) return;
      saving = saveBtn.disabled = true;
      try {
        const answer = await api('POST', `${propApi(projectId(), id)}/export`, { stage: STAGE, format: 'glb' });
        toast(`Saved ${answer?.shown || 'the rigged model'} to the project folder.`, 'info');
      } catch (e) {
        toast(e.message || String(e), 'error');
      } finally {
        saving = false;
        sync(cur());
      }
    },
  }, icon('download'), '.glb (rigged)');
  const why = h('div', { class: 'sv-why', hidden: true });
  const gate = gateLine(STAGE);
  const error = errorLine(STAGE);
  const foot = h('div', { class: 'sv-foot' }, error, gate, why, saveBtn, rigBtn);
  const settingsTitle = h('summary', null, 'Rig settings');
  const rigSettings = h('details', { class: 'fold sv-settings', open: true },
    settingsTitle,
    h('div', { class: 'sv-group' },
      field('Device', device, 'Where SkinTokens runs. On the graphics card it first stops the tool that holds the card.'),
      field('Model', source, 'Which of the prop’s models gets the skeleton. Its textures stay on the rigged model.'),
      post,
      h('p', { class: 'hint' }, 'SkinTokens names its bones bone_0, bone_1, … (no names like “arm”). It rigs characters '
        + 'and animals best; for objects such as a ship the skeleton may make little sense.')));
  const sidePanel = h('div', { class: 'sv-side' },
    h('div', { class: 'sv-side-scroll' }, heading, stats, rigSettings),
    foot);
  const el = h('div', { class: 'sv sv-rigging' }, media, sidePanel);

  function renderStats(p) {
    const st = p.rig?.glb ? p.rig.stats || {} : null;
    if (!st) { stats.replaceChildren(); return; }
    const from = { projection: 'Baked low poly', omnitexture: 'Omni-Texture', mesh: '3D model' }[p.rig.source_stage] || p.rig.source;
    const rows = [
      ['Bones', st.bones],
      ['Vertices', typeof st.vertices === 'number' ? st.vertices.toLocaleString('en-US') : null],
      ['Rigged', from],
      ['Textures', st.textured === true ? 'kept' : st.textured === false ? 'none (plain material)' : null],
      ['Device', st.device === 'cpu' ? 'CPU' : st.device ? 'Graphics card' : null],
      ['Time', typeof st.seconds === 'number' ? `${Math.floor(st.seconds / 60)}:${String(Math.round(st.seconds % 60)).padStart(2, '0')} min` : null],
    ];
    const block = statsBlock(rows, st.warning ? [st.warning] : []);
    stats.replaceChildren(...(block ? [h('div', { class: 'field-label' }, h('span', null, 'Rig')), block] : []));
  }

  let wasFresh = null;
  function sync(p, auto = false) {
    const j = jobFor(STAGE, id);
    const reason = notReady(p);
    rigBtn.disabled = starting || !!j || !!reason || !gateOpen(toolGate(STAGE, TOOL));
    rigBtn.classList.toggle('working', !!j);
    rigLabel.textContent = j ? (j.phase === 'running' ? 'Rigging…' : 'Waiting…') : p.rig?.glb ? 'Rig again' : 'Rig';
    const fresh = !j && rigFresh(p);
    rigBtn.classList.toggle('primary', !fresh);
    rigBtn.classList.toggle('big', !fresh);
    rigBtn.classList.toggle('ghost', fresh);
    saveBtn.hidden = !p.rig?.glb;
    saveBtn.disabled = saving || !!j;
    settingsTitle.hidden = !fresh;
    if (fresh !== wasFresh) rigSettings.open = !fresh;
    wasFresh = fresh;
    why.hidden = !reason || !!j;
    why.textContent = reason;
    gate.sync(TOOL);
    error.sync(p);
    busy.sync(p, HELD);
    heading.set(p, auto && j?.phase === 'running' ? 'Following the prop being rigged' : '',
      thumbUrl(p, 'projection') || thumbUrl(p, 'mesh') || (p.images?.chosen ? thumbUrl(p, 'images') || boxFile(p, p.images.chosen, 'images') : null));
  }

  const update = (p, auto) => {
    renderMedia(p);
    renderStats(p);
    sync(p, auto);
  };
  return { key: id, el, update, destroy: () => viewer.destroy() };
}

function buildEmpty() {
  const el = h('div', { class: 'sv sv-rigging sv-single' },
    h('div', { class: 'sv-stagebox' }, emptyState('figure', 'No props here yet',
      'Props arrive here once they have a 3D model: SkinTokens gives them a skeleton and skin weights.',
      h('button', { class: 'btn ghost', onclick: () => ctx?.goto('images') }, icon('image'), 'Go to Images')),
    donateCorner(), discordCorner()));
  return { key: 'empty', el, update() {}, destroy() {} };
}

// ---- per prop, for the props list -----------------------------------------------------------------------------------

function status(prop) {
  const job = jobState(STAGE, prop);
  if (job) return job;
  if (prop.rig?.glb) return rigFresh(prop) ? { state: 'done', message: `Rigged · ${prop.rig.stats?.bones ?? '?'} bones` } : { state: 'stale', message: STALE };
  const reason = notReady(prop);
  if (reason) return { state: 'unreachable', message: reason };
  return { state: 'idle', message: 'Not rigged yet' };
}

function render() {
  if (!host) return;
  const { box: prop, auto } = focusBox(ctx, STAGE, { needsWork: (b) => !notReady(b) && !rigFresh(b), previousId: shownId });
  shownId = prop?.id ?? null;
  if (view?.key !== (prop ? prop.id : 'empty')) {
    view?.destroy();
    view = prop ? buildProp(prop) : buildEmpty();
    host.replaceChildren(view.el);
    fadeIn(view.el);
  }
  if (prop) view.update(prop, auto);
}

export default {
  id: 'rigging',
  title: 'Rig',
  // The call to action that leads here queues nothing: rigging takes minutes per prop, so the artist starts it here.
  enter: {
    label: 'Rig',
    hover: 'Goes on to Rig, where SkinTokens gives the props you choose a skeleton and skin weights, and you test the '
      + 'rig. Nothing starts by itself there.',
  },
  plus: null,
  // Nothing is started early on arriving here: SkinTokens takes the graphics card only when a prop is rigged.
  warmWish: () => null,

  mount(el, c) {
    host = el;
    ctx = c;
    render();
  },

  update(c) {
    ctx = c;
    render();
  },

  unmount() {
    view?.destroy();
    view = null;
    host = null;
  },

  status,
  shownId: () => shownId,
  // Rigging is optional: every prop may go on as it is.
  ctaEnabled: () => ({ enabled: true }),
};
