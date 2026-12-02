"""E-RT-002: LIBERO-Spatial demonstrations and held-out initial states.

Public: the 10 LIBERO-Spatial demonstration files (50 human demonstrations per task; Liu et al. 2023, released on
Hugging Face as yifengzhu-hf/LIBERO-datasets @f13aa24a, Apache-2.0), verbatim. The simulator, task definitions and
published initial states come with the LIBERO package (github.com/Lifelong-Robot-Learning/LIBERO @8f1084e3, MIT),
installed in the sandbox and the judge environment.

Hidden: 10 new initial states per task, drawn from each task's own placement distribution with the secret seed
ABENCH_E_RT_SEED and kept only if the scene is stable: after the episode's own settling steps, no object moves by
more than 1 cm during as many further no-op steps, and no object slid farther sideways while settling than in any of
LIBERO's published initial states of the task (sample_init_states below).

The freeze needs LIBERO, robosuite and MuJoCo at the judge's versions, so run it inside the task image, not on the
host (the sampled states are flattened simulator states; physics does not depend on the renderer, so
MUJOCO_GL=osmesa on a CPU-only host gives the same states).
"""
from __future__ import annotations

import importlib.util
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from prepare.common import ROOT, Frozen, check

SECRET_SEED_ENV = "ABENCH_E_RT_SEED"
DATA_REV, LIBERO_COMMIT = "f13aa24a3da8c43c7225569f28c562979fa0e35a", "8f1084e3132a39270c3a13ebe37270a43ece2a01"
SPATIAL = {
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5": "ff6f26121653c77280eb40a38773a74141c11a8509f3466058cb56dd2cc60ead",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate_demo.hdf5": "75ede0cf5fbfc925093671b55032ad80f1b1f1cf35442ec6c663460d37d3e0b3",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5": "7ff1ee60447875c152d8c7819f499d23dbc0eb4d4bf045225d5d87a2cdad99bd",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_demo.hdf5": "9d0b5435b313a8c0d7336b429b5f0f578be6f2a9f5f8a6dd67459ef388f3c74c",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_demo.hdf5": "3961cb7126eaca47d0f5be29eb297bb62e7591e3c86172c9587c0bf670112f84",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate_demo.hdf5": "bf1090dd4826eacb49eb052f17d04798e2a1eb2f74f8d024bc3b9c5d234c25f9",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate_demo.hdf5": "0c053db7317e584632549bddb963bee8a237661b4bd29f0581a245f715e8eb72",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate_demo.hdf5": "d9b2da7399a88bea39024c8ef97713a20734e9b765e14b3399e2755890c828b7",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5": "1fcb3990cf9fd6185f56531cc9f6dec0a77a59bfa0c7f39dff95b7e43cf6aeaa",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5": "4d503d447028f437211880bea4ee1a7f6732113ea8560181fcca163251864794"}
SOURCES = [{"name": f"libero_spatial/{f}", "sha256": s, "license": "Apache-2.0",
            "url": f"https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/{DATA_REV}/libero_spatial/{f}",
            "note": f"RAW/libero_spatial/{f}"} for f, s in SPATIAL.items()]
N_PER_TASK = 10


def libero_eval():
    p = ROOT / "tools" / "harness_kit" / "libero" / "libero_eval.py"
    spec = importlib.util.spec_from_file_location("libero_eval", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["libero_eval"] = m
    spec.loader.exec_module(m)
    return m


def object_motion(env, a: np.ndarray, b: np.ndarray) -> float:
    """Largest distance in metres that an object moved between two qpos vectors: the position of every free-jointed
    object and the travel of every slide joint (drawers); robot joints are skipped. Orientations and hinge angles
    are not distances and are not compared: the black bowl resting on the ramekin in libero_spatial task 5 keeps
    rocking by 4-7 degrees in place (its centre moves 1-2 mm), for LIBERO's published initial states as well."""
    inner = env.env
    m = inner.sim.model
    r = inner.robots[0]
    robot = set(r._ref_joint_pos_indexes) | set(getattr(r, "_ref_gripper_joint_pos_indexes", []) or [])
    d = 0.0
    for j in range(m.njnt):
        adr, kind = int(m.jnt_qposadr[j]), int(m.jnt_type[j])
        if adr in robot:
            continue
        if kind == 0:     # mjJNT_FREE: x, y, z, then a quaternion
            d = max(d, float(np.linalg.norm(b[adr:adr + 3] - a[adr:adr + 3])))
        elif kind == 2:   # mjJNT_SLIDE, metres
            d = max(d, abs(float(b[adr] - a[adr])))
    return d


def slide(env, a: np.ndarray, b: np.ndarray) -> float:
    """Largest horizontal (x, y) distance in metres that a free-jointed object moved between two qpos vectors."""
    m = env.env.sim.model
    return max([float(np.linalg.norm(b[adr:adr + 2] - a[adr:adr + 2]))
                for adr in (int(m.jnt_qposadr[j]) for j in range(m.njnt) if int(m.jnt_type[j]) == 0)] or [0.0])


def settle_slide(LE, env, state: np.ndarray) -> float:
    """Start an episode from a flattened state (libero_eval._start: the state, then SETTLE no-op steps) and return
    how far an object slid sideways meanwhile; the flattened state is [time, qpos, qvel]."""
    LE._start(env, state)
    nq = env.env.sim.model.nq
    return slide(env, np.asarray(state[1:1 + nq]), np.asarray(env.env.sim.data.qpos))


def slide_limit(LE, env, inits) -> float:
    """The farthest an object slides while settling in any of LIBERO's published initial states of the task, and at
    least STABLE_M. Placements that slide farther end up away from where the instruction places the object (in
    libero_spatial task 8 a sampled bowl slid 23 cm, against at most 8.3 cm in the first 10 published states)."""
    return max([LE.STABLE_M] + [settle_slide(LE, env, s) for s in inits])


def sample_init_states(LE, suite: str, task_id: int, n: int, seed: int, max_tries: int = 20) -> np.ndarray:
    """n new initial states of a task. Host-side replacement for libero_eval.sample_init_states (owner, 2026-11-25),
    whose test compares the objects before the episode's settling steps with after them: LIBERO places objects
    slightly above their supports, so they drop while settling (a black bowl in libero_spatial task 0 by about 7 cm,
    for LIBERO's published initial states as well) and every placement was rejected. Here env.reset() draws a
    placement as before (seeded); the episode's own start (libero_eval._start: the state, then SETTLE no-op steps)
    is replayed, and the placement is kept if no object slid farther sideways meanwhile than in any published state
    of the task (slide_limit; owner, 2026-11-25) and no object then moves by more than STABLE_M (object_motion)
    during SETTLE further no-op steps. The state stored is the one before settling, which is what the episode loop
    expects."""
    env, _, inits = LE.make_env(suite, task_id, seed)
    limit = slide_limit(LE, env, inits)
    rng = np.random.default_rng(seed)
    out, tries, slid, moving = [], 0, 0, 0
    while len(out) < n:
        tries += 1
        if tries > n * max_tries:
            raise RuntimeError(f"{suite} task {task_id}: too many unstable placements")
        s = int(rng.integers(0, 2**31 - 1))
        np.random.seed(s)
        env.seed(s)
        env.reset()
        state = np.asarray(env.get_sim_state()).copy()
        if settle_slide(LE, env, state) > limit:
            slid += 1
            continue
        settled = np.asarray(env.env.sim.data.qpos).copy()
        for _ in range(LE.SETTLE):
            env.step(LE.NOOP)
        if object_motion(env, settled, np.asarray(env.env.sim.data.qpos)) <= LE.STABLE_M:
            out.append(state)
        else:
            moving += 1
    env.close()
    print(f"{suite} task {task_id}: slide limit {100 * limit:.1f} cm from {len(inits)} published states; "
          f"{tries} placements drawn, {slid} slid farther, {moving} still moving", file=sys.stderr, flush=True)
    return np.stack(out)


def _sample_task(job: tuple) -> np.ndarray:
    suite, task_id, n, seed = job
    return sample_init_states(libero_eval(), suite, task_id, n, seed)


def held_out(suite: str, n_tasks: int, n: int, seed: int) -> dict:
    LE = libero_eval()
    # one 32-bit seed per task (LIBERO seeds numpy's legacy generator, which takes nothing above 2**32 - 1)
    jobs = [(suite, tid, n, int(np.random.SeedSequence([seed, tid]).generate_state(1)[0])) for tid in range(n_tasks)]
    # Each task has its own environment and seed and reseeds before every placement, so the tasks run in parallel
    # processes with the same result as one after another (a LIBERO reset reloads the model: about 3-7 s a state).
    with ProcessPoolExecutor(max_workers=min(n_tasks, os.cpu_count() or 1),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        parts = list(pool.map(_sample_task, jobs))
    states = [s for part in parts for s in part]
    tasks = [tid for tid, part in enumerate(parts) for _ in part]
    a, lens = LE.pack_states(states)
    return {"init_states": a, "init_len": lens, "task_id": np.asarray(tasks, np.int64)}


def build(raw: Path) -> Frozen:
    seed = int(os.environ.get(SECRET_SEED_ENV, "0"))
    if not seed:
        raise SystemExit(f"set {SECRET_SEED_ENV} to a secret integer (held-out initial states)")
    sums = {f"libero_spatial/{f}": check(raw / "libero_spatial" / f, sha256=s) for f, s in SPATIAL.items()}
    return Frozen(public={}, hidden=held_out("libero_spatial", 10, N_PER_TASK, seed), sources_sha256=sums,
                  raw_files={f"libero_spatial/{f}": raw / "libero_spatial" / f for f in SPATIAL},
                  notes={"libero_commit": LIBERO_COMMIT})


def synthetic(n: int) -> Frozen:
    """Random flattened states (plumbing only; they are not valid LIBERO states)."""
    rng = np.random.default_rng(0)
    k = max(1, n // 10)
    return Frozen(public={}, hidden={"init_states": rng.normal(size=(10 * k, 79)), "init_len": np.full(10 * k, 79),
                                     "task_id": np.repeat(np.arange(10), k)}, sources_sha256={"synthetic": f"n{n}"})
