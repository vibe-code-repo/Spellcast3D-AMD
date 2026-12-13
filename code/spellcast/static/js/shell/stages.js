// The stages a prop goes through, as the shell words them, and the stage views (js/stages/*.js)
// that fill the workbench. A view that cannot be loaded is replaced by one that says so, so one broken
// stage never takes the others down.

import { api } from '../api.js';
import { h } from '../dom.js';
import { icon } from '../icons.js';
import { STAGES, emit, store } from '../store.js';

// title: the stage's name (the "↑" button back up to it); heading: what it does to every prop, the props
// column's big heading, on one line; tip: what happens in it (the heading's tooltip). Omni-Texture is
// optional: only the props the artist chooses there.
export const STAGE_INFO = {
  images: { title: 'Images', heading: 'All Images', tip: 'Give every prop its picture: import one, or generate it from your words' },
  mesh: { title: '3D', heading: 'All 3D', tip: 'Every picture becomes a 3D model' },
  refine: {
    title: '3D-Refine', heading: '3D-Refine All',
    tip: 'Hi3D goes over the 3D models once more by their pictures: cleaner surfaces and crisper edges',
  },
  omnitexture: {
    title: 'Omni-Texture', heading: 'Omni-Texture All',
    tip: 'A new, sharper colour texture for the props you choose, painted by the image generator from a few sides',
  },
  retopo: { title: 'Retopo', heading: 'All Retopo', tip: 'Clean, game-ready polygons and UVs for every 3D model' },
  projection: { title: 'Projection', heading: 'Project All', tip: 'The detail and colours are baked onto the clean model' },
  rigging: {
    title: 'Rig', heading: 'Rig',
    tip: 'A skeleton and skin weights for the props you choose (SkinTokens), and a test bench to pose them',
  },
  pivots: { title: 'All Pivots', heading: 'All Pivots', tip: 'Where each model stands in its saved files: on the floor, moved or turned' },
  export: { title: 'Export', heading: 'Export All', tip: 'Every finished prop, saved into its own folder in the project folder' },
};

// The stages an artist may skip (the header's "Skip"; the hub's paths.SKIPPABLE_STAGES): the buttons that lead from
// stage to stage pass over a skipped one. It is still there: a click on it in the header goes to it.
export const SKIPPABLE = ['refine', 'omnitexture', 'retopo', 'projection', 'rigging', 'pivots'];

/** The stages skipped now (the setting "skip_stages": the artist's way of working, in every project). */
export const skippedStages = () => {
  const skipped = store.settings?.skip_stages || [];
  return SKIPPABLE.filter((stage) => skipped.includes(stage));
};

/** Skips `stage` from now on (on), or takes it into the way again. */
export async function skipStage(stage, on) {
  const others = skippedStages().filter((s) => s !== stage);
  store.settings = await api('PATCH', '/api/settings', {
    skip_stages: SKIPPABLE.filter((s) => others.includes(s) || (on && s === stage)),
  });
  emit('settings');
}

/** The stage after `stage` that is not skipped, where its call to action goes down to (null for the last one). */
export function nextStage(stage, skip = skippedStages()) {
  const i = STAGES.indexOf(stage);
  return (i < 0 ? null : STAGES.slice(i + 1).find((s) => !skip.includes(s))) || null;
}

/**
 * The call to action of `stage`: it leads into the next stage that is not skipped, and is that stage's - its words,
 * what it explains and what it does are the entered view's `enter` ({label, hover, gate, run}). It may be pressed
 * when the stage being left lets its props go (its view's ctaEnabled) and the entered one takes them (enter.gate).
 * -> {next, label, hover, gate}, or null where no stage follows. ctxOf(stage): that stage's context.
 */
export function callToAction(views, stage, ctxOf, skip = skippedStages()) {
  const next = nextStage(stage, skip);
  const enter = next && views[next]?.enter;
  if (!enter) return null;
  const lets = views[stage]?.ctaEnabled?.(ctxOf(stage)) || { enabled: false };
  const gate = (lets.enabled && enter.gate?.(ctxOf(next))) || lets;
  const about = typeof enter.hover === 'function' ? enter.hover(ctxOf(next)) : enter.hover;
  return { next, label: enter.label, hover: (!gate.enabled && gate.blocked && gate.hint) || about || '', gate };
}

/**
 * The stage that stops the artist on the way from `from` on to the later stage `target`: the first on the way
 * whose view holds its props back (its ctaEnabled says `blocked`: Retopo, until every prop's clean mesh is
 * picked), with what it says -> {stage, hint}, or null when nothing stops them (and for a way back). gateOf(stage):
 * that stage's gate.
 */
export function heldOnTheWay(from, target, gateOf, skip = skippedStages()) {
  for (let i = Math.max(0, STAGES.indexOf(from)); i < STAGES.indexOf(target); i++) {
    if (skip.includes(STAGES[i])) continue;      // a skipped stage holds nothing back
    const gate = gateOf(STAGES[i]) || {};
    if (!gate.enabled && gate.blocked) return { stage: STAGES[i], hint: gate.hint };
  }
  return null;
}

/** The stage before `stage` that is not skipped (the "↑" button over the heading), or null for the first one. */
export function prevStage(stage, skip = skippedStages()) {
  return STAGES.slice(0, Math.max(0, STAGES.indexOf(stage))).reverse().find((s) => !skip.includes(s)) || null;
}

/** A stand-in for a stage view whose module failed to load: it explains, and does nothing else. */
function brokenView(id, err) {
  return {
    id, title: STAGE_INFO[id].title, plus: null,
    mount(host) {
      host.replaceChildren(h('div', { class: 'centre-note' },
        icon('alert', 'big'),
        h('h3', null, 'This part of Spellcast3D could not be loaded'),
        h('p', null, `${err?.message || err}. Reload the page; if it stays like this, update Spellcast3D.`)));
    },
    update() {},
    unmount() {},
    status: () => null,
    ctaEnabled: () => ({ enabled: false }),
    async onPlus() {},
  };
}

/** Loads every stage view: {images: view, mesh: view, ...}. */
export async function loadViews() {
  const views = await Promise.all(STAGES.map((id) => import(`../stages/${id}.js`)
    .then((m) => m.default)
    .catch((e) => {
      console.error(`The ${id} stage could not be loaded:`, e);
      return brokenView(id, e);
    })));
  return Object.fromEntries(STAGES.map((id, i) => [id, views[i]]));
}
