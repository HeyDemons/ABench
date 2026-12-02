# Docker sandbox runner (v3)

`./abench` orchestrates view construction, agent execution, safe collection and independent judging. Ordinary
Docker user access is sufficient on Linux (rootful or rootless); case images are `linux/amd64` only (see below). Host execution is
available only for unscored smoke tests. The [OJ contract](oj_contract.md) defines evaluation semantics.

## Operator setup

Set up the host once, prepare and review each case once, then run agents on that frozen case. The examples use
`DS-GBM-001` (CPU) and DSH; use the profile pinned in `cases/<ID>/case/oj.yaml` for another case.

### Host and credentials

The host needs Python 3.10+, NumPy, PyYAML and Docker user access. Linux GPU cases also need NVIDIA support in
Docker. Training packages live in the profile image. Generate the hidden key on each host, outside the repository;
it must be a regular, non-symlink file with mode 0600 and is passed to the judge only by path.

```bash
python3 -m pip install numpy pyyaml
cp .env.example .env
python3 tools/hidden_store.py keygen ~/.abench/hidden.key
```

Fill in the credential named by the selected model's `key_env` in `spec/models.yaml`. `./abench` reads literal
`NAME=value` lines from `.env`; shell variables take precedence. The file is ignored by Git and excluded from
Docker build contexts. Credential values do not enter command arguments or run records.

### Task images and harness bundles

Build only the task profiles and harnesses needed for a batch. Agents and judges use the same profile image;
each selected harness CLI comes from a separate bundle mounted into the agent container. One bundle works with
all profiles on its platform, so there is no profile × harness image matrix.

```bash
./abench images build --profile abench
./abench images build --agent dsh
```

`images build --agent NAME` builds or reuses a host-local bundle in `~/.abench/harness/` (`ABENCH_HARNESS_DIR`
overrides the directory). A temporary `node:<pinned-version>-bookworm` container installs the pinned npm CLI or
builds ZCode's pinned source, then exports Node.js and the CLI as regular files. This trusted builder has network
access; the agent session does not download or install its harness.

The `egress` manifest entry names an existing source image, not a build profile. For local validation without a
published egress digest, pull that source image:

```bash
docker pull python:3.11.13-slim-bookworm
```

**Lock policy.** By default (development) the version locks below are recorded and warned about on stderr but do
not block a run or make it unscorable: image digest locks, the harness CLI version, the profile environment lock when
rebuilding an image, a suite member that differs from its frozen version (`run_config.suite_drift`), the run lock
compared before judging (`contract_drift` in the evaluation) and the `--allow-nonreference-gpu` flag. The mode is
recorded as `run_config.lock_policy` and `judge_dependency.lock_policy`. `ABENCH_STRICT=1` (release mode) enforces
all of them. Isolation, resource enforcement, platform, budgets and the held-out data hashes are enforced in both modes.

Published digests in `spec/env/images.lock.yaml` establish portable profile/egress image locks; `images pull`
uses them, including `./abench images pull --profile egress` after an egress digest is published. Until those
digests exist, explicitly lock the reviewed local image IDs. Every model harness also needs a content lock for
its host-built bundle:

```bash
./abench images lock --local --profile abench
./abench images lock --local --profile egress
./abench images lock --local --agent dsh
./abench images verify --agent dsh
```

Both image IDs and bundle content digests are stored in `spec/env/images.local.lock.yaml`. A published image
digest takes precedence over its local image lock; bundles are built and locked on each host, with no registry
pull/push path. The egress local-lock command resolves the manifest's source image in the unpublished case.
Rebuilding an image requires locking its new ID. If a bundle changes after it was built, locking refuses it;
rebuild and lock the new bundle rather than editing it in place. Changing the harness pin, Node.js, build script or
platform gives the bundle a new identity. Existing completed bundles are reused; builds of one bundle are
serialized across processes, stage in their own directory and publish their metadata last, so an interrupted or
concurrent build never leaves a bundle that looks finished.

The identity names the *source* of a bundle (pin, Node.js image tag, build script, platform). It does not pin the
builder image digest or npm's transitive dependencies, so two hosts can build different bytes for the same
identity. What a run scores with is the *content* digest of the mounted volume, compared with the digest locked
on that host.

Records from before the task-image/bundle layout (agent images such as `agent-dsh-cpu-sci:2026.10-...`, profile
versions named by date) are not resolved by the current code, and their cases now pin profile 1.0.0, so their run
locks no longer match. Their stored evaluations stay unchanged; to judge such a run again, use the checkout it ran
with.

At startup the bundle is uploaded through the content-addressed volume cache and mounted read-only at
`/opt/abench/harness`; its `bin` is prepended to the image's own PATH, preserving CUDA toolkit paths. The runner
records `sandbox.harness_bundle` (harness/version, cache volume, mount, key, digest and lock), and evaluation
adds `image_locks.harness`. Strict scoring requires the verified CLI version; the bundle-content lock is reported, not required, so a copied bundle
whose file modes differ still scores.
The `abench` image is built for `linux/amd64` only (`spec/env/images.yaml`), and scoring requires `linux/amd64`. An
arm64 daemon (Docker Desktop on Apple silicon) refuses to build the `abench` image for its native platform; such a host
is limited to the host-side tools, unit tests and host smoke checks.

### Paper index

Build the offline arXiv title/abstract index and install it as `~/.abench/papers/current.sqlite` as described in the
[paper-search guide](../tools/paper_search/README.md), which also records the index ABench runs use and how the runner
finds it. Require the `./abench doctor` paper-index check to pass before formal runs: a model harness run without
an index is refused (`--allow-no-papers` overrides that in development mode only). Docker runs share one copy of
the index per host under `$ABENCH_CACHE_DIR/papers/` (layout and eviction in the paper-search guide).

### Prepare and calibrate

`prepare` downloads available sources into `RAW_ROOT/<case>/`, verifies and freezes data, calibrates, then
activates. It skips frozen data, skips recalibration of active cases, and reports work that needs the operator.
Use the same case filters as `jobs`, or select a subset of steps with `--steps download,freeze`:

```bash
./abench prepare --cases DS-GBM-001 --raw-root ~/abench-raw
./abench prepare --category data_science --raw-root ~/abench-raw --gpus 0,1 --allow-nonreference-gpu --jobs 8
```

`--jobs` cases are downloaded and frozen at a time (default 4). Calibrations then run alongside each other: every
GPU in `--gpus` holds one GPU case at a time, and cases calibrated on the CPU run without a GPU.

Pinned source URLs and sources with complete expected checksums share verified downloads across cases. The
operator cache defaults to `~/.cache/abench/downloads` (`ABENCH_DOWNLOAD_CACHE` overrides it). A per-source lock
allows one fetch at a time; cache hits are hashed again, and each case gets its own writable copy at the original
raw path. URLs without a pinned revision or full checksum retain direct-download behavior. Every download must end
with the byte count the server announced (`Content-Length`) and, when a Google Cloud Storage server declares one
(`x-goog-hash`), with its md5; otherwise it keeps no final name, the case's download step fails, and the next attempt
resumes the partial file with a `Range` request. A `url` that is not a single URL (for example two archives named
in one string) is reported as a manual download and the remaining sources are fetched. Publisher revision and
checksum verification still runs before freezing.

Frozen data and activation live only in `cases/<ID>/case/data_lock.yaml`, which Git ignores; the tracked
`case/oj.yaml` is generated from the spec alone and is the same on every host. Every reader (catalog, runner, judge,
calibration, data bundles, validators) overlays the lock on it (`tools/catalog.py:effective_oj`), exactly as the
generator merged it into `oj.yaml` until 2026-11-25, so run locks recorded with a merged `oj.yaml` keep their
`oj_sha256`. Freezing, activation, withdrawal and `abench data import` write only the lock.
`tools/build_standard_cases.py` refuses to replace an `oj.yaml` that still carries frozen data its lock does not
reproduce.

Operator `SOURCES` entries can declare `raw_path` explicitly. A tree's `files` accepts the existing string list,
or per-file mappings with `path`, `raw_path` and checksum fields; a mapping of remote names to those records is
also accepted. Explicit paths take precedence over descriptive `note` text. Unambiguous existing files are mapped
before the first build; older descriptions keep the missing-path compatibility fallback.

`./abench data export --cases CASE --out release.tar.gz` packages an existing release's public files, encrypted
hidden files, frozen models and data locks. Keys and seed escrow stay outside the archive. Pass
`--hidden-key-file KEY` to authenticate the publisher's hidden data. On the same case code/specification,
`./abench data import --bundle release.tar.gz --hidden-key-file KEY` validates the whole archive and its
authenticated plaintext identities, then installs each case through the publication transaction below.
It refuses a conflicting existing release. `--expected-id ID` checks the publisher's release ID. A bundle made
with `--without-models` requires the recipient's existing model trees to match exactly. `./abench data verify
--cases CASE --hidden-key-file KEY` checks installed resources and prints their identities.

Preparation resolves generated-test seeds from the operator's private escrow, or from an explicit environment
variable on the first freeze. Missing or conflicting seeds stop preparation; no fresh random seed is selected.
The same seed and generation recipe can rebuild the release, while bundles preserve exact published bytes across
different preparation environments. New locks, evaluations and job reports carry a portable `data_identity`
derived from public hashes, hidden plaintext hash and model hashes; it excludes paths, activation/calibration
metadata, encryption nonce and the key. A suite pins task/judge code; comparing results also requires matching
case data identities. These optional identities never invalidate historical agent runs.

Freezing and activation hold a case lock and stage outputs privately under ignored `sandbox/.prepare/`. Public
and model hashes and hidden-set integrity are checked before publication. A journal backs up the previous data,
models, lock, OJ and seed escrow, then installs the new artifacts and writes the lock after the data. The old lock
and OJ are unavailable during publication so readers cannot use an old active declaration with partial inputs.
An exception restores the previous generation; after a killed process, the next preparation, activation or frozen
state check for that case performs recovery first. This is a recoverable transaction across several directories,
not one atomic rename. Run preparation separately from evaluation, and keep the journal with its backups until
recovery finishes.

Hugging Face files/trees, GitHub blobs and plain-file URLs can be downloaded automatically; a web page, a source
without a file list, an untuned baseline or missing calibration hardware may need operator input. The lower-level
commands expose each step for manual preparation:

```bash
python3 tools/prepare/run.py --case DS-GBM-001 --list-sources
python3 tools/prepare/run.py --case DS-GBM-001 --raw-dir RAW --key-file ~/.abench/hidden.key
./abench calibrate DS-GBM-001 --run-id reference-v1
python3 tools/prepare/run.py --case DS-GBM-001 --activate --run-id reference-v1
```

`calibrate` runs the case's reference submission through the oracle adapter and fresh judge stages using the data
already frozen in this checkout. It neither prepares data nor copies the checkout. A GPU case needs `--gpus`;
a different GPU model is recorded (strict mode also needs `--allow-nonreference-gpu`). Pro calibration follows the
audit workflow on an exclusive four-GPU node; the ordinary shortcut refuses it.

Both preparation entry points enforce reference acceptance separately from `verdict: evaluated`: every configured
seed must finish normally, all metrics must be finite, `metrics.valid` must be true, and all reference hard gates
must pass on the seed mean, as the evaluator judges them; a single seed is held only to the divergence gate
(`tools/prepare/calibration_policy.py`). Relative gates use paired baseline seeds. Baselines must be complete,
finite and nondivergent; candidate-specific constraints do not automatically apply to comparator algorithms.
Cases may declare additional `BASELINE_GATES` in their metrics module. The run lock and reference-source hash are
recorded with the run but not required for acceptance. Activation records the accepted run
and evaluation hash in `data_lock.calibration`. An existing active flag never bypasses these checks. Failed runs
are immutable; repair on public dev, then calibrate with a new run ID. See the
[withdrawal and repair guide](validation/reference-calibration.md).

Review correctness coverage and repeat-run stability before formal runs. Require a confidence interval only when
the case declares resampling. Expect a ratio near one only
for self-comparisons against the same implementation: kernel references are candidate implementations, compared
with the faster eager/compiled PyTorch or SDPA baseline. Synthetic data validates plumbing and never scores.

Generated held-out sets use the secret seed variable named by the case module; the seed is escrowed beside the
key. A seed is never generated: the first freeze needs it supplied in that variable, later freezes reuse the escrow
(`tools/prepare/seeds.py`). Manual preparation uses that variable and an empty `--raw-dir`.
`--allow-unverified` records sources that could not be verified. For a synthetic plumbing check, use
`ABENCH_ALLOW_SYNTHETIC=1` and `--synthetic N` instead of `--raw-dir`.

IC-SPD-001 is prepared like the other cases (`tools/prepare/ic_spd_001.py`; `tools/prepare_ic_spd.py` forwards to
`tools/prepare/run.py --case IC-SPD-001`): its raw directory must contain `cifar-10-python.tar.gz`,
`cifar10.1_v6_data.npy` and `cifar10.1_v6_labels.npy` with the pinned hashes. It keeps the file names of its first
release (`train.npz`, `test.npz.enc`). Calibrate it with `--gpus 0`.

### Verify both sides

Before agent runs, `doctor` must report working `network_none` and `paper_index`; `runtime_probe` must not fail.
The Docker tests exercise real containers with local profile images. The harness contract needs the named
bundles built on this host; it uses a fake model service and needs no provider key or paid requests:

```bash
ABENCH_TEST_IMAGE=<cpu-profile-image> ABENCH_TEST_HARNESSES=dsh python3 -m unittest \
  tests.test_container_agent tests.test_container_judge tests.test_egress tests.test_containers \
  tests.test_transfer_cleanup tests.test_volume_cache tests.test_harness_contract
```

Calibration covers the judge. Run the mock agent once per case, and after changes to its image, code or host, to
check the agent side: view/data access, offline paper search, baseline training when needed, self-check, report and
reference collection. Cases with no runnable baseline in the view (the kernel cases) stop at development. A failed
mock run also blocks the corresponding real-agent workflow.

```bash
export ABENCH_JUDGE_TOOLS_SHA256="$(python3 -c 'import sys; sys.path.insert(0,"tools"); import oj_eval; print(oj_eval.tree_hash(oj_eval.TOOLS))')"
./abench run --case DS-GBM-001 --agent mock
./abench run --case DS-GBM-001 --agent dsh
./abench summarize runs/dsh-deepseek-flash/data_science/DS-GBM-001/RUN_ID
```

For a host-only process/format check without Docker, use
`./abench run --case TC-FT-001 --agent mock --backend host --smoke`. Host smoke never decrypts the hidden set and is
unscored.

## Images and entrypoints

All current cases but E-VLA-003 use `abench@1.1.0`, a single scientific software environment independent of harness
selection. E-VLA-003 uses `abench-lerobot@1.0.0` (owner, 2026-11-25), which starts FROM `abench@1.1.0` and adds
lerobot 0.4.4 (the last release for Python 3.11) for the task statement's `smolvla_base`: lerobot needs older
huggingface-hub, packaging, setuptools and fsspec and a newer gymnasium than `abench` pins, so the profile lists
those under `overrides` and keeps every other pin; opencv-python and opencv-python-headless are pinned to one version
because both install `cv2`, torchcodec to the release built for torch 2.8, and the `ffmpeg` system package provides
the libraries torchcodec loads. Its resource defaults are those of `abench`.
It combines PyTorch/CUDA development tools, Hugging Face/FlashAttention, diffusion, simulation (PushT, LIBERO on
robosuite and MuJoCo), gsplat and scientific Python. It is built from one Dockerfile: `python:3.11.13-slim-bookworm`
plus the CUDA toolkit copied from `nvidia/cuda:12.8.1-devel-ubuntu24.04` (`cuda_toolkit_from`); `keep_versions:
abench@1.0.0` keeps every version that image recorded, and `sources` installs pinned archives after the lock (gsplat
compiled for sm_70/80/86/89 with PTX, LIBERO editable at `/opt/libero`, num2words). Its environment sets
`MUJOCO_GL=egl` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics` (EGL needs the graphics libraries; a CDI
device carries them anyway), `LIBERO_CONFIG_PATH=/etc/libero`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
LIBERO's published initial states are read with `torch.load` allowed only the numpy globals those files need.
The case resources retain their CPU/GPU counts, hardware requirements, budgets and PID limits. The lightweight
egress image remains separate. A run recorded in an earlier image is judged again in this one, with the
environment change listed as `contract_drift` (strict mode refuses it); the agent is never started again.

On a Linux amd64 host, validate the dependencies and CUDA compiler without exposing a GPU or downloading models:

```bash
docker run --rm --network none --user 1000:1000 \
  --mount "type=bind,src=$PWD/docker/profiles/abench/verify.py,dst=/tmp/verify.py,readonly" \
  ghcr.io/huicir/abench/abench:1.1.0 python3 /tmp/verify.py
```

This checks imports, small CPU forwards, PushT reset/step, a CUDA object compiled for `sm_70`, gsplat's prebuilt
kernels and a LIBERO reset and step (rendered with osmesa, as there is no GPU). It does not validate GPU runtime
access, EGL or GPU kernel execution. [Validation evidence](validation/unified-environment.json)
records the software versions checked when the cases moved to the single image (`abench@1.0.0`, suite 2.3.0).
[Harness bundles](#task-images-and-harness-bundles) supply the selected CLI at run time. Task files, prompts,
configuration and judge/control scripts are uploaded or mounted and do not require rebuilding an image or bundle.

Profiles and egress use semantic versions, pinned in `spec/env/profiles.yaml` and `spec/env/images.yaml`.
Common command-line tools (`system_packages` in `spec/env/profiles.yaml`: procps, curl, editors, archivers and
pdftotext) live in root task images, so agents and judges share the same tools. GPU profiles add gcc/g++ for
`torch.compile` and Triton. [Tagged publication](../.github/workflows/images.yml) builds profile/egress images and
records validated platform digests; harness bundles are built and locked locally. Changing a profile's packages
requires a new version; published versions and their older lock entries are retained.

Profile-image builds serialize identical requests per Docker daemon/context and build-input identity. The second request
rechecks the image and verified environment under the lock and reuses a successful build when they still match.
Build readiness and locks persist under `ABENCH_IMAGE_BUILD_CACHE` (default `~/.cache/abench/images`, or
`$XDG_CACHE_HOME/abench/images` when set). A local build-input hash does not replace a registry digest lock.

`tools/sandbox_runner.py` remains a direct entrypoint. Arguments include `--backend docker|host`,
`--agent` / `--harness claude|codex|gemini|dsh|zcode|oracle|mock|command`, `--model`, `--effort`, `--base-url`,
`--allow-private-model-endpoint`, `--gpus`, `--allow-nonreference-gpu`, `--image`,
`--network egress|none|open`, `--hidden-key-file`, `--defer-evaluation`, `--device`,
`--timeout-seconds`, `--result-root`, `--run-id`, `--attempt`, `--suite`, `--smoke` and `--dry-run`.
The host backend requires `--smoke`. The command adapter accepts an argv command with `$ABENCH_*` placeholders;
in strict mode its custom image must be locked for scoring. New harnesses implement the small adapter contract under
`tools/agents/`; real CLIs come from their prebuilt bundles, never from a download during an agent session.

## Harnesses

Every harness runs headless and auto-approving inside the agent container (the container is the sandbox). Its pin
lives in `spec/env/images.yaml`; its bundle supplies Node.js and that one CLI inside the case's task image (agy's
bundle is its pinned prebuilt binary alone, downloaded and checked against the pinned archive and member hashes).
Configuration goes into the agent HOME before launch; keys reach the CLI only as environment variables.

Each pinned harness declares an offline version command and its expected output format. After container startup
and configuration, but before authentication or budget metering, the runner executes that command with a
30-second deadline and without model credentials. A nonzero exit, timeout, unrecognized output or version mismatch
stops setup. `harness_version.json` preserves `requested_version`, `actual_version`, `verified`, command status and
log hashes even when no `agent_run.json` is produced. Successful records add the same `harness_cli_version`
evidence to the agent and sandbox records, plus `requested_cli_version` and `actual_cli_version` in `run_config`.
The existing `harness_version` field remains the pinned release/source version. For ZCode, `version` selects its
source release while `cli_version` pins the different version reported by `zcode --version`. Mock, oracle and
command adapters do not require a pinned CLI probe. Formal runs require verified matching CLI evidence;
labelling a bundle as a newer CLI does not satisfy that check.

| Harness | Invocation | Endpoint configuration | Effort | Trajectory |
|---|---|---|---|---|
| Claude Code | `claude -p --output-format stream-json`, bypass permissions | `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY` | `--effort` | stream-json, ATIF export |
| Codex | `codex exec --json`, sandbox/approval bypass | custom Responses provider with API key, or `--model codex-chatgpt` with a private ChatGPT auth cache | `model_reasoning_effort` | thread/turn/item events |
| Gemini CLI | `gemini --output-format stream-json --yolo`, prompt on stdin | `GOOGLE_GEMINI_BASE_URL`, `GEMINI_API_KEY`; usage statistics and telemetry off | thinking level override | init/message/tool/result events |
| DSH | `dsh --profile headless --json -`, `danger-full-access` | `--patch` route: DeepSeek's own route for DeepSeek models on a Messages endpoint, otherwise a pi-ai route; telemetry disabled | `reasoningEffort` | session/status/tool/final events |
| ZCode | `zcode --prompt ... --mode yolo --output-format stream-json` | personal provider file; ZCode reads keys only from that file, so `secret_config.py` fills a keyless template inside the container (mode 0600) | `reasoningLevel` | session/turn/tool/result events |
| Antigravity CLI | `agy --output-format stream-json --dangerously-skip-permissions --mode accept-edits --settings ...`, prompt on stdin, view via `--add-dir` | `--model agy-neon-high` with a private Antigravity login file; self-update off, file token storage | none: the model id carries it | init/step_update/result events; conversation transcripts |

A model configuration's `parameters` other than those a harness supports are refused, never ignored, and so are its
`compat` switches. `compat: {supports_developer_role: false}` (DSH only, on openai-chat and openai-responses
endpoints) makes DSH's pi-ai route send the system prompt in the `system` role for a gateway that refuses
`developer` (pi-ai otherwise sends `developer` to a reasoning model unless it recognises the host); an entry without
`compat` gets exactly the patch it got before the switch existed. Codex speaks
only the Responses API. ZCode receives the prompt as one argument (at most 120 KB) and ignores `HTTP(S)_PROXY`, so
its adapter also sets `ZCODE_HTTP_PROXY`; the other CLIs use the standard proxy variables.

For `codex-chatgpt`, `ABENCH_CODEX_AUTH_FILE` selects a ChatGPT `auth.json` (default `~/.codex/auth.json`).
The operator reads and validates this file; the model endpoint and run records contain only the auth mode and
credential variable name. `codex_auth.py` creates the container cache with mode `0600`, removes the credential
environment variable before executing Codex, and reuses the cache after preflight so token rotation is preserved.
The real CLI must complete a preflight inference turn before development is metered. Only the session-log
directories are collected, never the auth cache. Token values are included in the native-log exclusion check.
An NFS-compatible lock serializes access to the source cache, and refreshed credentials return through private
temporary storage to an atomic update of that file; `auth_cache.json` records only whether it was saved.
Subscription auth uses the built-in OpenAI provider and rejects `--base-url` overrides. The proxy permits the
official subscription endpoint and `auth.openai.com` for refresh while preserving case/global deny rules.

For `agy-neon-high` (auth `antigravity`), `ABENCH_AGY_AUTH_FILE` names agy's token file (default
`~/.gemini/antigravity-cli/antigravity-oauth-token`, written by a login with `AGY_CLI_FORCE_FILE_TOKEN_STORAGE=true`).
Its format is opaque to ABench: the operator refuses a file that is empty, larger than 1 MiB, readable by group or
others, or inside the repository, and passes it base64-encoded in `ABENCH_AGY_AUTH_B64`. `agy_auth.py`, copied into
the control volume only for these runs, writes it to the same path in the container HOME with mode `0600`
(exclusive create, so the preflight's refresh survives), removes the variable and any Gemini API key, and executes
agy. The preflight is a real one-line turn in plan mode with a 240-second deadline (agy retries 429 and 503 for about
150 seconds); its failure is classified from agy's `AGY_ERROR` line on stderr and the result's error. After the
preflight and after the run the token file is read back; a changed file is written atomically to the source under
the same NFS lock as Codex (one run per file), unless the source changed meanwhile or the refreshed file lost a
token field of a JSON original. The token file and `~/.config/antigravity` are never collected, and the file's
content and, when it is JSON, its string values are redaction secrets. Jobs key provider concurrency on the file's
path. The proxy permits the exact hosts of `harness_allow.agy` in `spec/egress_policy.yaml` beside the configured
model host; the list comes from the hosts a logged-in check observed (2026-11-25), and is never a wildcard, because
the agent can read the token and it has `cloud-platform` scope. It includes `www.googleapis.com`, which agy's
eligibility check needs (`oauth2/v2/userinfo`) and which also fronts Google Cloud APIs, so an agy run can reach
whatever the login's Google account can access there (owner's decision, 2026-11-25; use an account without
cloud resources).

**Provider-side web tools are disabled.** A search (or fetch) executed by the model provider bypasses the logged
egress proxy and each case's blocklist, so every launch turns those tools off and records them under
`harness_restrictions.disabled_provider_tools`. Fetch tools that run locally go through the proxy like any other
download and stay. Each choice was checked against the real CLI by observing where a fetch of a public URL arrived:

| Harness | Disabled (provider-side) | Kept (local, through the proxy) |
|---|---|---|
| Claude Code | `WebSearch` (`--disallowedTools`, settings deny) | `WebFetch`, with `skipWebFetchPreflight` (its claude.ai domain lookup would fail behind the policy) |
| Codex | `web_search = "disabled"` (OpenAI-hosted) | none (shell `curl`) |
| Gemini CLI | `google_web_search`, `web_fetch` (Google grounding / URL context) | none (shell `curl`) |
| DSH | `web_search` (DeepSeek API search) | `web_fetch` |
| ZCode | `WebSearch` (provider-native search) | `WebFetch` |
| Antigravity CLI | `search_web` (Google Search at the model host), `read_url_content` (Google's fetch service), every browser tool, `generate_image`, `search_marketplace`, MCP tools: a `PreToolUse` deny hook in `~/.gemini/config/hooks.json`, plus settings deny `read_url(*)`, `execute_url(*)`, `mcp(*)` | none (shell `curl`) |

agy's own permission rules do not stop `search_web`, and the agent owns the HOME holding the hook, so the agy
summary also reports every step of those tools that was not denied: from stdout (`trajectory.provider_tools`) and
from each conversation transcript, subagents included, which stdout does not show (`trajectory.native`). The record
lists them, with what was examined, under `provider_tool_use`, and any such step makes the run unscorable. agy's
`init.tools` is compared with the list pinned in the adapter (`trajectory.tool_list`).

**`ABENCH_ALLOW_PROVIDER_TOOLS=1` turns them on**, for a separate run series that measures agents with their
provider-side tools. The runner reads the variable once, when the run starts (`jobs run` when the job is created; a
resume keeps the job's setting and the job passes it to its runs explicitly); unset or `0` is the default above, and
any other value is refused. The variable never reaches the agent container. With it, each launch drops ABench's
restriction:

| Harness | Provider-side tools on |
|---|---|
| Claude Code | no `--disallowedTools`, no settings deny (`WebFetch` and `skipWebFetchPreflight` as before) |
| Codex | `web_search = "live"` (Codex 0.165 also accepts `indexed` and `cached`) |
| Gemini CLI | `tools.exclude` empty |
| DSH | `tool-web` `search: true` (DSH's own default) |
| ZCode | no `--disallowed-tools` |
| Antigravity CLI | no deny hook and no settings deny list; every other setting as before |

The record says so: `harness_restrictions.provider_tools: allowed` with `allowed_provider_tools` (and an empty
`disabled_provider_tools`), `run_lock.agent.provider_tools`, and `provider_tools: allowed` in the evaluation. The
run is filed as `runs/<harness>-<model>+provider-tools/` (after `+custom`, if any) and grouped apart in job reports,
so it is never compared with default runs. Scoring reads the run's record, not the current environment, so a
re-judge cannot change it; provider tool steps such a run reports (agy) stay in `provider_tool_use` without making
it unscorable. Unset, every launch is byte-identical to the default above. The enabled launches have not yet been
checked against the real CLIs the way the table above was; verify with a real run before relying on one.

**Effort values are checked before launch.** Each adapter lists the effort values its CLI accepts, narrowed per
model where the CLI or provider does: Claude Code `low|medium|high|xhigh|max`; Codex `none|minimal|low|medium|high|
xhigh|max` (Codex itself forwards any value to the API unchecked); Gemini CLI `low|high`, plus `minimal|medium` for
Flash models and none for 2.5 models; DSH `off|low|high|max` on its DeepSeek route; ZCode by model family as in its
built-in rules (GLM-5.3 `low|high|max`, otherwise `disabled|enabled`); agy none, because its model id carries the
effort level. An invalid value is refused before any
container starts, and job matrices skip such pairs with the reason.

**Capabilities and session transcripts.** `./abench harnesses` prints each adapter's capability record (pinned
versions, protocols, default model, parameters, effort values, credential and proxy variables, disabled provider
tools, session-log directories); every agent record keeps it as `harness_capabilities`. The CLIs now persist their
own sessions inside the run's HOME (Codex without `--ephemeral`, Claude without `--no-session-persistence`), and the
runner copies the declared directories into `native_logs/` (at most 512 MiB; symlinks or oversize trees are
dropped and noted under `sandbox.native_log_transfers`): `.claude/projects`, `.codex/sessions`, `.gemini/tmp`,
`.dsh/sessions`, `.zcode/cli/rollout`, `.gemini/antigravity-cli/{brain,conversations,log}`. Any file containing the model credential is withheld and listed in
`native_logs.withheld`. Transcripts are evidence for audit and later ATIF conversion; they never decide a score. For DSH, the stdout
summary counts `truncated:true` events and supplements actual model identities from the complete native session;
use the native log to inspect long tool results. Compressed sessions are checked for credentials after decoding;
unreadable compressed files are withheld. The runner's own logs (`logs/agent_*.log`, `preflight_*.log`,
`harness_version_*.log`) are kept with every credential value of 8 characters or more (the model key, tokens
refreshed during the run, sensitive `--pass-env` values) replaced by `[REDACTED]` as soon as each is written, before
it is hashed or summarized, so the stored hashes and the trajectory describe the redacted files; `agent_run.json`
counts the replacements per file in `log_redactions` (never the values). `egress_log.jsonl` is not rewritten: its
entries are hash-chained, and the proxy records no path, query or header, only the method, host, port and byte counts.

**Failures are classified.** The runner derives `error_type` from the harness's own structured events and
diagnostics (never tool output): `provider_auth`, `provider_quota`, `provider_rate_limit`, `provider_unavailable`,
`model_not_found`, `provider_rejected` (a preflight request refused otherwise, or a request the endpoint refused for
its format: HTTP 400 or 422 naming an unknown variant or field, an unsupported or unrecognised parameter, or the
developer role, e.g. DSH's ``INVALID_REQUEST: 422 messages[0].role: unknown variant `developer` ``), or the agent's own
`agent_error`, `timeout`, `context_length`. A provider error counts only when it ended the run (the last event, or
what the CLI was still retrying at the deadline); a refused request format counts only when the model had answered
nothing before it (no tool call, token count or reply text), since later requests carry what the model produced. A provider error makes a run unscorable with an explicit reason (the run did not
measure the agent). The agent's own outcomes do not: a session that hit its deadline (`timeout`) or ended with an
error (`agent_error`, `context_length`) is judged on the submission it left and is scorable like any other run (as on
upstream `main`; the prompt tells the agent that processes are killed at the deadline). One exception is decided at
judge time from the proxy's own log, never from harness or tool output: a failed session (`agent_error`) whose model
provider became unreachable through the egress proxy before it ended (at least two connections to the provider's
hosts that the proxy could not complete, all after the last answered one, the last ending at most 300 s before the
session did; `agents.errors.model_access_lost`, read only when `egress_log.jsonl` matches the recorded hash and
chain) lost its model to the infrastructure and is unscorable like a provider error (`model provider error
(provider_unavailable)`, with the evidence in `evaluation.json` `agent_outcome`). A timed-out session is not checked.
`status` and `error_type` stay in `agent_run.json` as recorded, so jobs do not restart such a session (it keeps
`agent_error`); a replacement session is the owner's decision. A failed preflight writes `preflight.json` with its kind. Jobs retry
`provider_rate_limit` and `provider_unavailable` like infrastructure failures, and stop other provider errors in
state `provider_error` rather than `failed`. The classifications are checked against each real CLI's recorded output for 401, 402, 429
and 500 responses (`tests/fixtures/harness_errors`; for agy, recorded 401, 429 and 503 responses and a run without a
login, with 402 and 500 synthetic on the recorded schema).

`tests/test_harness_contract.py` runs each selected bundle's CLI offline in a task image against `tests/fake_model_server.py`
behind a forward proxy: preflight, proxy routing to a host only the proxy reaches, one shell-tool round, absence of
disabled tools, version pin, and a classified provider failure.

## Views and transport

| Container path | Contents | Access |
|---|---|---|
| `/abench/view` | `task.md`, `interface/`, templates and public files | read-only |
| `/abench/models`, `/abench/papers` | frozen models and filtered paper index | read-only |
| `/opt/abench/harness` | selected CLI bundle and its Node.js runtime | read-only |
| `/abench/workspace` | submission, checkpoints, `.home`, `.tmp` | writable |
| `/run/abench-egress` | proxy Unix socket | read-only |

The agent-visible filenames and paths stay compatible with task statements. Host paths and container paths are
managed separately. Named volumes and bounded tar transfers avoid host directory mounts and rootless UID-mapping
problems. Public data, model and paper caches use content hashes; mutable workspaces belong to one run.
Docker views validate the public-file allowlist against the frozen hashes, then upload those source files
directly into the data volume, preserving their agent-visible names without a temporary large-data copy.
The run's Docker client memoizes source hashes while checking filesystem metadata for changes, so later judge
stages can reuse a model cache without rereading every model byte. Content identity remains independent of
the image used to populate the volume.

Ready metadata and per-content locks persist in `ABENCH_CACHE_DIR` (default `~/.abench/cache`), scoped to the
Docker daemon/context and the volume's creation identity. If metadata is missing, the existing owned volume is
verified through a read-only offline helper before it is reused; its name alone is never trusted. A mismatch or
daemon error fails cache preparation. `sandbox.data_caches` and judge stage `data_caches` record the content digest,
byte count, cache/memo hits and hashing, upload and cold-verification durations.
Archive extraction rejects symbolic/hard links, devices, absolute paths, traversal, too many members and oversized
payloads before collection applies the submission allowlist and drops self-reported result data.

Agent containers use uid 1000, `--network none`, dropped capabilities, no new privileges, init and explicit
CPU/memory/PID/shared-memory/GPU limits. As on the original host runner, agents receive all host CPUs and nearly
all host memory (`host_scale` in `spec/container_policy.yaml`: 90% of memory); GPUs follow the case allocation.
`resource_limits.json` records the verified allocation, startup memory headroom, session deadline and declared
compute allowance for the operator; the agent prompt stays unchanged. `resources` in each case declares the reference hardware and budget class;
`spec/container_policy.yaml` supplies defaults and hard caps. Inspect checks the effective configuration, and
in-container probes verify that direct connections and DNS fail and the view is unwritable. A rootless daemon
that cannot enforce cgroup limits records that fact; enforcement failure never establishes a scorable run.

## Research egress and model endpoints

| Mode | Path | Scorable network configuration |
|---|---|---|
| `egress` | agent loopback forwarder → read-only Unix socket → bridge sidecar | yes, with successful verification |
| `none` | agent has only loopback, no sidecar | yes |
| `open` | ordinary bridge | no |

The sidecar resolves destinations, applies global and case-specific host rules, rejects private addresses,
and writes a hash-chained `egress_log.jsonl`. Downloads over 20 MiB are listed for review. Dataset/model hubs and
each case's source hosts remain blocked. `ABENCH_EGRESS_UPSTREAM` specifies an upstream proxy reachable from the
sidecar; forwarded host loopback addresses may require a relay in rootless Docker's separate network namespace.
The host's proxy configuration and the daemon/build proxy configuration are separate. Docker/buildx's host-side
registry authentication uses the standard `HTTP_PROXY` / `HTTPS_PROXY` environment. `ABENCH_BUILD_PROXY`, when
set, overrides only the build container's HTTP/HTTPS build arguments; leave it unset when both addresses agree.

`spec/models.yaml` defines model protocols, endpoints, names and credential variable names independently of the
harness. The adapter checks protocol/parameter compatibility before launch and makes a short authenticated request
through the same proxy path before the session budget starts; DSH's request on an OpenAI protocol also carries a
system prompt in the role its pi-ai route will use (`developer` or `system`), so a gateway refusing that role fails
the preflight as `provider_rejected`, with a hint naming the `compat` switch. The run allows only the configured model host.
Endpoints must use HTTPS and cannot override case/global denies. Private gateways need the explicit
`--allow-private-model-endpoint` exception, limited to that model host and port. Docker receives secret values
through inherited environment variable names; records contain names and endpoint metadata. Raw trajectories are
retained with a common summary and optional ATIF export.

Decisions are per host; TLS bodies are not inspected. Provider-side web searches are outside the logging proxy.

## Judging, metering and cleanup

Each stage × seed runs in a fresh network-none judge container using the case's profile. The host decrypts the
held-out split and keeps labels and reference values in memory. The child duplicates stdout for R/T/P protocol
bytes, redirects submission output into logs, and reads G from stdin. Pre-inputs arrive before start; held-out
post-inputs arrive only after T. P is followed by bounded output download and container removal. Declared carry
files are downloaded and uploaded into the next fresh stage. Local selfchecks use the same child protocol.
Parent and child R/T timings are recorded to expose transport overhead. Metrics, gates, baselines and bootstrap
intervals run on the host with the original scoring semantics. Task and judge containers must be confirmed
stopped before artifacts are collected; a Docker client exiting is not sufficient. Mount checks verify volume
identity as well as destination and access mode. Format-only rejection, smoke and pending cases record
`judge_isolation: not_started` plus `judge_backend_requested`; they have not executed a judge stage.

GPU metering samples only the assigned devices. CPU usage and peak memory come from the container cgroup.
A budgeted resource that cannot be metered (no nvidia-smi samples covering the session, no readable container
cgroup) leaves the budget unattested and the run unscorable, the same as exceeding it. Pro `h100_hours` is
checked against GPU busy hours summed over the four allocated cards.
The container-side timeout is backed by a host deadline; signals terminate the container and clean up only
objects carrying this run's `abench.run` label. Every agent, sidecar and judge object also carries
`abench.run_id=RUN`, so `./abench gc --run-id RUN` removes the residues of an interrupted run; it first handles the
run's directories under `runs/` as `jobs resume` does (below): it refuses while their runner is alive and records the
removal of a dead runner's still-running containers in `attempt.json`. Plain
`./abench gc` removes stopped, unused leftovers older than `--min-age-minutes` (default 10) and keeps the shared
`abench-data-*` caches unless `--caches` is given.
Stopped containers and private staging retained for a pending collection are protected from both forms of GC.
Use `./abench recover --run PATH` to finish that execution, or explicitly discard it with
`./abench gc --run-id RUN --discard-recovery`. Discard verifies daemon identity, ownership labels and stopped
state before deleting registered objects and private staging; it also handles a process interrupted between
write-ahead registration and committing its pending context. A mismatched daemon or uncertain state fails closed.
Archive-transfer deadlines cover the entire streaming operation, including blocked pipe reads and writes.
Cleanup attempts each object independently, retaining failed IDs for another attempt. The existing cleanup
container/volume counts describe successful removals; `removed`, `failed` and `remaining` preserve the detailed
outcome. The runner writes `cleanup.json` independently of `agent_run.json`, including after an authentication or
version-probe failure, without replacing the original error with a cleanup failure. Optional missing artifacts are
distinguished from daemon and transfer errors.
No agent or judge system users, sudo, iptables or host network namespaces are required.
Stopping a run never interrupts its cleanup: Docker removals, the judge stage shutdown and the runner's final cleanup
hold SIGINT/SIGTERM (and SIGHUP) until they are done and deliver the signal afterwards (`runtime/cleanup.shielded`); the
Docker CLI runs in its own session, so a terminal Ctrl-C cannot abort a removal; `abench judge`, `abench recover` and
`oj_eval.py` turn SIGTERM into an interrupt so their cleanup runs and their GPU leases are released; and jobs give a
stopped child 180 s for it before killing it. A hangup (SIGHUP, e.g. a lost terminal) is treated like SIGTERM by the
runner (from the start of its attempt), by `abench judge`, `abench recover` and `oj_eval.py`, and by the job scheduler,
which then stops its children and leaves their entries for resume as on SIGTERM; a process started under `nohup` keeps
ignoring it.

A runner that dies without running its cleanup (SIGKILL, an OOM kill, a host reboot) leaves its `docker exec` client and
agent container running until the session deadline. `attempt.json` therefore records, from its first write, the
host (`host`), the session limit (`timeout_seconds`) and the judge's own time limits (`judge_seconds`); as soon as each
exists, the Docker identity of the run (`containers`: `daemon`, owner `run_label`, `agent` and `sidecar` container IDs,
the label written before the first object is created); and, when the agent starts, `session_deadline` (the value of
`ABENCH_DEADLINE`). `jobs resume`, `abench recover --run` and `abench gc --run-id` reap such an attempt
(`agents/recovery.reap_orphan`): when it is still marked running, wrote neither `agent_run.json` nor
`collection_pending.json`, its run lock (`.operator.lock`) is free, and a container carrying its exact owner label runs
on the recorded daemon, every container and volume with that label is removed through the normal cleanup and the
removal is appended to `reaped` (`at`, `by`, `host`, `pid`, `running`, `removed`, `remaining`). A held run lock means
the runner (or a recovery) is alive, and nothing is touched. An attempt recorded on another host is not judged by the
local PID table: the command refuses and names that host, until an hour after the later of the attempt's session
deadline (before its agent phase: its start plus the session limit) and its last phase change, plus its judging time;
from then on it counts as dead and is restarted; its containers are removed only if they are on this daemon, which
they normally are not. Records written before these fields existed are handled as before. After reaping, an attempt
interrupted mid-session restarts under a new run ID as any interrupted attempt does; a stopped container retained for
collection is never reaped. A running job also reaps a runner child that exits by a signal (SIGKILL, an OOM kill, or a
stopped runner, which exits by its signal after cleaning up) before it releases the child's GPU lease. If that reap
fails, the lease stays with the entry until the job ends, so no other work lands on its cards; the entry keeps an
outcome its records give, is never retried or restarted beside the agent that may still run (`scheduler_error`
instead), and `reap_error` on the entry says why. On resume, a reap error likewise leaves an entry with an outcome as it
is, with `reap_error` beside it, and turns only an entry without one into `scheduler_error`. An unreadable
`attempt.json` stops only its own entry (`scheduler_error`).

Judging is covered the same way. Each judge stage container and input volume carries, besides its own owner label and
`abench.run_id`, the run's owner label as `abench.judge_owner` and its case as `abench.case`. The runner (in its judge
phase), `abench recover` and `abench judge` hold the run lock while judging, and record the judging in `attempt.json`
(`judging`: `owner`, `host`, `pid`, `started_at`, `judge_attempt` (its `judge_log.jsonl` entry), then `finished_at`
when it ends, whatever its outcome). When a
finished session's judging was never ended on this host, its run lock is free and one of its judge containers runs,
the same three commands remove every container and volume labelled with that `abench.judge_owner` (and carrying the
run's id and case), append the removal to `reaped` with `stage: judge`, and set `judging.reaped_at`; the session is
then judged again, never restarted. Run ids alone never select judge objects, since other cases' runs may share them.

`attempt.json` records operator-only phases and structured exception types, including setup failures. After
execution completes, the runner freezes the agent and sidecar before committing `collection_pending.json` and
retaining a private temporary directory. The context contains metering results and configuration names, not model
credentials, pass-env values, authentication input or hidden keys. Container/volume ownership is bound to the
original daemon. Collected archives are committed atomically with content-hash receipts; a partial directory or
unchanged file size/mtime is insufficient evidence for reuse. The original runner and recovery use the same run
lock, and immutable agent records are never replaced.

`./abench recover --run PATH` resumes only collection and finalization, preserving the original execution status,
wall time, CPU/GPU accounting, prompt hash and run lock. It never executes, authenticates or meters the agent
again. `--collect-only` finalizes its agent record for a later `abench judge`; jobs recognize this as judge-only
work. Native logs are withheld if the original model credential is unavailable for credential checks. Successful
cleanup removes retained staging and its registration; incomplete recovery remains available for another explicit
resume and cannot establish scoreability from partial artifacts.

`--defer-evaluation` collects the submission without a final evaluation. Complete it once with
`./abench judge --run runs/LABEL/CATEGORY/CASE/RUN --hidden-key-file KEY`. The command verifies the collected tree hash, checks
that the run's suite version still holds the case unchanged and that the case lock recorded at the start of the run
equals the case now (strict mode refuses otherwise; by default it judges with the current contract and lists the
differences as `contract_drift`), and retains the original smoke/benchmark mode, network, isolation, budget and image restrictions.
An explicit `--rejudge REASON` judges a final evaluation again and leaves a normal-looking record in the run directory:
the new `evaluation.json` names neither the reason nor the replaced record (only its `judge_attempt`, whose
`judge_log.jsonl` lines carry the reason), and the previous one is first copied to a private
host-side archive, `$ABENCH_REJUDGE_ARCHIVE/<case>/<run id>/evaluation-<n>.json` (default `~/.abench/rejudge-archive`;
files 0600, directories 0700); the new record then replaces it atomically, and a line is added to `index.jsonl` beside
the copy (`archived_at`, `record`, `reason`, `run`, `case_id`, `run_id`, `previous_verdict`, `previous_scorable`,
`previous_sha256`, `verdict`, `host`). If judging fails, or the previous record cannot be copied or replaced, the run
keeps its evaluation, nothing is archived, and the command exits with status 2 (status 1 means it was judged, with a
verdict other than `evaluated`). Every judge attempt, a re-judge's (with its reason) and a failed or refused one
included, is appended to the run's `judge_log.jsonl` (an operator record; see `spec/oj_contract.md` §4), so the
judge log, unlike `evaluation.json`, shows that a run was judged again; a failed re-judge leaves `evaluation.json` and
the run's other files byte for byte, and adds only its judge log lines (and `judge_outputs-<attempt>.json` when a
stage ran). A judge log that cannot be written never stops judging: the attempt is judged with a warning and no
entry. Report format checks count
`ltx_bibitem` bibliography entries; their enclosing section need not carry the `ltx_bibliography` class.
The run lock (`run_lock.json`, also `run_config.run_lock`) has a `case` part, compared item by item before judging:
spec and judge-code hashes, environment, the hash of the effective contract (`oj.yaml` with the data lock overlaid:
judge, seeds, submission rules, resources, frozen data), the hash of the whole `harness/` directory including the kit copies the judge executes, and the
`images.lock.yaml` entry of the judge image. Its `agent` part records the harness, CLI version, image and model
endpoint. Records from before the lock are checked against their suite version only.
It refuses to overwrite a final evaluation; old `not_evaluated` placeholders are archived as
`evaluation.deferred.json`. A `judge_error` whose `failure` (`phase`, `exception_type`, `kind`, `retryable`) marks an
infrastructure failure (Docker, transfer, connection or timeout errors, in the policy table of
`tools/agents/errors.py`) may be judged again; it is archived as `evaluation.judge-error-N.json`.

```
runs/<harness>-<model>/<category>/<case>/<run-id>/   # runs/oracle/... for calibration, runs/mock/... for the plumbing agent
  agent_run.json
  run_lock.json          # case lock checked before judging, and what ran the agent
  harness_version.json   # pinned CLI probe, including failed setup
  cleanup.json          # final Docker cleanup outcome, including failed setup
  attempt.json          # operator phases, typed failures, host and container identity; never agent-visible
  collection_pending.json # only while stopped collection/finalization needs recovery
  submission/
  submission.sha256
  retrieval_log.jsonl
  egress_log.jsonl       # egress runs
  logs/
  evaluation.json
  judge_log.jsonl        # every judge attempt: start and end lines, outcome, error; never agent-visible
  judge_outputs-<attempt>.json  # what the stages returned besides the metrics, size-capped
```

Existing record fields are retained. `sandbox` adds image/configuration/probe/limit/sidecar evidence,
`model_endpoint` records endpoint identity and source, `run_config` records harness/model/attempt/suite identity,
and `catalog` freezes case classification. Judging records `judge_isolation: container` and image attestation.
Scoring requires trusted tools, verified isolation and limits, reference
`linux/amd64` hardware and compliance with the unchanged development budgets. Other platforms/hardware can
validate a case, and their records remain unscored. Strict mode (`ABENCH_STRICT=1`) also requires locked images
and the verified CLI version; activation and the harness bundle-content lock never gate scoring
(`tools/agents/scoring.py`).

## Catalog, jobs and verification

`tools/catalog.py` combines `index.yaml`, `verify.csv`, areas and case contracts. CLI and website filtering use this
catalog. Suites freeze case membership, spec hashes, judge-code hashes (everything under `harness/` except the
shared kit copies and documentation) and profile versions. A run checks only its own case against the suite, so
changing one case blocks only that case; a suite version is never edited, and `./abench suites freeze
all@VERSION --default` records the changed cases as a new version. The default `all` suite includes all
73 cases; `--suite all` resolves the default version pinned in `spec/suites.yaml`, and that version is retained in
the run record. Difficulty and resources are
independent axes; Pro H100 hours and Budget reference-card GPU hours are reported
separately. Suite names use `MAJOR.MINOR.PATCH`: substantive task, scoring, timing, budget or agent-input changes
need a major version; engineering/documentation changes that preserve evaluation semantics use a patch. A
Docker-only migration qualifies for a patch only after protocol equivalence is verified. Legacy date-shaped names
remain readable, and `created_at` records snapshot dates independently.

```bash
./abench cases list --category data_science
./abench jobs run --category cv --agent mock --dry-run
./abench jobs run --cases TC-FT-001,DS-PIPE-002 --agent mock -n 2 --hidden-key-file ~/.abench/hidden.key
./abench jobs resume JOB_ID
./abench jobs report JOB_ID
python3 -m unittest discover -s tests
ABENCH_TEST_IMAGE=<cpu-profile-image> python3 -m unittest discover -s tests -p 'test_container_*.py'
```

Jobs allocate CPU cores and idle GPUs, reserve resource file locks across jobs, start independent child processes,
resume completed evaluations and retry infrastructure failures only. Missing hardware or credentials is reported
as skipped work. The first execution of a new job checks the plan's skips again. `jobs resume` checks again only
entries skipped for the job's own conditions (a missing credential variable, the `--max-gpu-hours` cap), so they run
once the credential is there; an entry skipped for this machine's hardware or GPU options stays skipped, since the
operator may have run its case in another job meanwhile, and resume names such entries on stderr. `jobs resume
--retry-skipped` checks every skipped entry again, so it runs once the hardware or option (`--allow-nonreference-gpu`,
`--allow-shared-gpu`, given with it) is there. A failed `nvidia-smi` query (timeout, error exit,
unreadable output) skips nothing: GPU entries wait for a later query, and after five failed queries with nothing
running the job stops with them pending and the reason in `gpu_inventory_error`. A host without `nvidia-smi` skips
GPU cases. An error while the scheduler starts, polls or finishes one entry ends only that entry, as
`scheduler_error` with the message; the other sessions continue, and resume derives its state from the run's records. Actual Docker jobs use the daemon's CPU capacity; a dry run can work without Docker and uses the
client's CPU count for its preliminary plan. With the current `host_scale` policy, a job of concurrency `-n N`
gives every agent and judge container 1/N of the daemon's CPUs and of 90% of its memory (`ABENCH_HOST_SHARE`) and
leases that share of the node; at N = 1 a trial takes the whole node. A GPU is idle (for allocation and when
judging starts) when its utilisation is below 5% and other processes hold at most 5 GiB of its memory.
The daemon node lock and GPU locks coordinate jobs on the same client with a shared lock directory
(`~/.abench/gpu-locks`). Direct `abench run`, `abench calibrate`, `abench judge` and `abench recover` take the same lease
(`jobs.gpu_lease`: a non-blocking exclusive `flock(2)` on `gpu-N.lock`) on every GPU their containers get: `--gpus`,
or for `judge` and `recover` without it, the run's own allocation. The run (calibration: its runner) takes it before
anything is created and holds it until the process ends, judge containers included; a held lock fails at once with a
message naming the GPU. A command run by a job, or under an operator's `flock gpu-N.lock` wrapper, is already covered:
the scheduler sets `ABENCH_GPU_LEASE` to the GPUs it leased for each child (empty for a CPU child), a wrapper sets it to
the card it locks, and a command whose GPUs are all listed there takes no lock of its own (the GPUs not listed are
leased). A command in one process does not lock itself out (`recover` judges in-process). `ABENCH_GPU_LEASE` is a
host-side variable: the agent's environment is built from an explicit list and never receives it. Commands without
GPUs take no lock. The node lock remains the scheduler's; separate clients without the shared directory do not
participate. Pro also requires an exclusive node.
Normal completion and resume derive the same terminal classification from the recorded result:
`provider_error` does not become `completed` just because an evaluation file exists, while a judged session that
timed out or ended with an agent error is `completed` like a successful one; `failed` is an attempt that ended
without `agent_run.json` and is not retried (a runner error, or an infrastructure failure whose retries are used
up). Deferred submissions stay `awaiting_judge`, while interrupted attempts retain their partial records and restart
under a new run ID (after the containers of a runner that died are reaped; see `attempt.json` above), using no
retry. An attempt whose runner
was stopped by SIGINT, SIGTERM or SIGHUP before `agent_run.json` (`attempt.json` failure kind `interrupted`) is one of
them: a running job restarts it at once, and resume restarts it too, including an entry an earlier resume had marked
`failed` for it. With `agent_run.json` the recorded outcome stands. Job entries record the `host` that started them; a
running entry from another host is not judged by the local PID table either.
A run with a finished `agent_run.json` is never restarted: without an evaluation it is judged again, whatever its
agent outcome (`succeeded`, `timeout` or `failed`). A submission
whose archive breaks a transfer rule at collection (a symlink or other non-regular member, a duplicate, the size or
member limit) is collected as empty; the run ends normally, `agent_run.json` names the rule and member under
`submission.rejected_at_collection`, and the evaluation is `submission_invalid` with that reason first. The
agent-writable retrieval log directory (`/abench/workspace/.abench`) is handled alike: a refused archive leaves an
empty retrieval log, and the rule and member are kept in `sandbox.retrieval_log_rejected` and
`retrieval_log.rejected_at_collection`.
A retryable judge failure becomes `rejudge`: `abench judge` judges the collected submission again in the same run
directory on newly leased GPUs, never rerunning the agent, until the retries are used up (`judge_failed`).
An interrupted stopped collection becomes `recollect` and invokes `abench recover` in the original run directory;
it consumes no new development-budget estimate. If that recovery fails, `collection_pending` waits for another
explicit resume instead of looping or repeating paid agent work. Only earlier interruptions without committed
execution evidence use a new agent attempt.

Each job has a checksummed, fsynced `job.journal.jsonl` of entry transitions alongside its compatible `job.json`
checkpoint. Status/report/resume read the checkpoint and replay only its matching journal; a truncated final event
is ignored, and complete corruption is rejected. The executor re-reads the latest state after acquiring `job.lock`,
commits launch intent before spawning a child, and checkpoints on startup and exit. This avoids rewriting a large
matrix for every entry while preserving retry counts and immutable run paths after a crash.

`--provider-concurrency N` (default 1, on jobs run/resume) caps active agent sessions per endpoint and credential
identity within that job, separately from trial/node leases. The permit ends when agent execution ends, so collection
and judging do not consume it. HTTP 429/5xx infrastructure retries keep the existing retry limit and classification
but wait 5 seconds initially, doubling up to 300 seconds between outer attempts; cooldown eligibility survives job
restarts. No provider key value is persisted, and no agent-side retry behavior or session budget is changed.
Judge stage records carry `phase_seconds` (start, held-out input delivery, run, collect) and, in Docker,
`sandbox.seconds` (input upload, data cache, create, upload, verify, attach, post, download, remove); these
infrastructure times are for finding bottlenecks and never enter a metric.
Estimates add the unchanged development budget to stage execution limits, including seeds and
baseline runs. `--max-gpu-hours` prevents starting new work that would exceed the cap.

Explicit `--allow-shared-gpu` is limited to unscored Budget validation: occupied cards need at least
24,576 MiB free and utilization no higher than 10%. A card of another model than the case's reference class
(e.g. an A6000) needs `--allow-nonreference-gpu` in strict mode; that alone does not make a run unscorable, the GPU model is
reported with the result. The default remains idle allocation, and Pro nodes remain exclusive.

## Host environment variables

Variables the operator's host-side tools read. Unset means the default. The variables an agent finds in its sandbox
(`ABENCH_VIEW_DIR`, `ABENCH_DATA_DIR`, `ABENCH_MODELS_DIR`, `ABENCH_MODEL_DIR`, `ABENCH_WORKSPACE`,
`ABENCH_CHECKPOINT_DIR`, `ABENCH_SUBMISSION_DIR`, `ABENCH_DEVICE`, `ABENCH_DEADLINE`, `ABENCH_CASE_ID`,
`ABENCH_RUN_ID`, `ABENCH_TASK`, `ABENCH_SMOKE`, `ABENCH_RETRIEVAL_LOG`, `ABENCH_PAPERS_INDEX`, `ABENCH_CUTOFF`,
`ABENCH_DEV_BUDGET_GPU_HOURS`) and the stage-protocol variables of the shared kit (`ABENCH_SEED`, and for Pro
`ABENCH_CKPT_DIR`, `ABENCH_CKPT_ROOT`, `ABENCH_RESUME_FROM`, `ABENCH_START_WEIGHTS`, `ABENCH_AUDIT_DIR`,
`ABENCH_PRO_SESSION`) are set by the runner or the stage runner and documented in the task statements, sandbox guides
and interfaces; `ABENCH_PAPERS_INDEX` is also read on the host (see the paper index above). `ABENCH_CODEX_AUTH_JSON`
and `ABENCH_PREFLIGHT_*` exist only inside an agent launch, set by the runner.

| Variable | Read by | Meaning | Default |
|---|---|---|---|
| `ABENCH_STRICT` | `tools/strictness.py` (catalog, runner, judge, images, jobs) | `1`: release mode, version locks are enforced instead of recorded and warned about | development mode |
| `ABENCH_ALLOW_SYNTHETIC` | `tools/prepare/run.py`, `tools/oj_eval.py`; set by `abench calibrate` | `1`: freeze `--synthetic N` data, and judge it as an unscorable plumbing run | refused |
| `ABENCH_<CASE>_SEED` (`ABENCH_A_LIN_SEED`, `ABENCH_X_PPO_SEED`, … one per case that generates its held-out set) | that case's `tools/prepare/<case>.py` (`SECRET_SEED_ENV`), `tools/prepare/seeds.py` | generator seed of the held-out set; escrowed beside the hidden key at the first freeze and reused from there | none: the first freeze needs it |
| `ABENCH_DOWNLOAD_CACHE` | `tools/prepare/artifacts.py` | shared cache of downloads with a pinned checksum or revision | `~/.cache/abench/downloads` |
| `ABENCH_IMAGE_<PROFILE>` (e.g. `ABENCH_IMAGE_ABENCH`) | `tools/images.py`, `tools/judge_container.py` | image used for that profile instead of the locked one; never counts as a published lock | the locked image |
| `ABENCH_IMAGE_BUILD_CACHE` | `tools/images.py` | build locks and records of image builds | `$XDG_CACHE_HOME/abench/images` (`~/.cache/abench/images`) |
| `ABENCH_BUILD_PROXY` | `tools/images.py`, `tools/harness_bundles.py` | proxy given to build containers as `HTTP(S)_PROXY` (a rootless namespace address) | the host's proxy variables |
| `ABENCH_BUILD_NETWORK` | `tools/images.py`, `tools/harness_bundles.py` | `--network` of image and bundle builds | Docker's default |
| `ABENCH_HARNESS_DIR` | `tools/harness_bundles.py` | host-local harness bundles | `~/.abench/harness` |
| `ABENCH_CACHE_DIR` | `tools/runtime/cache.py`, `tools/agents/workspace.py` | records of the content-addressed data volume cache; the host's paper index copies for Docker runs (`papers/`) | `~/.abench/cache` |
| `ABENCH_EGRESS_UPSTREAM` | `tools/runtime/agent.py`, `tools/egress_proxy.py`, `tools/agents/runner.py` | upstream HTTP proxy the egress sidecar forwards allowed connections to | direct connections |
| `ABENCH_GPU_MODE` | `tools/runtime/policy.py`, `abench doctor` | how containers get GPUs: `auto`, `cdi` or `gpus` | `auto` (Docker discovery) |
| `ABENCH_HOST_SHARE` | `tools/runtime/policy.py`; set by `abench jobs` | runs sharing the Docker host; each container gets 1/n of its CPUs, memory and `/dev/shm` | 1 |
| `ABENCH_GPU_LEASE` | `tools/jobs.py` (`gpu_lease`), `tools/agents/runner.py`; set by `abench jobs` for each child | GPUs a parent process (or a `flock` wrapper) already leased for this process | none |
| `ABENCH_CALIBRATION_CPU` | `tools/agents/runner.py`, `tools/runtime/agent.py`, `tools/judge_container.py`; set by `abench calibrate` | `1`: validate a GPU case on the CPU (no GPU allocation, not scorable) | unset |
| `ABENCH_JUDGE_DEVICE` | `tools/oj_eval.py`; set by `abench calibrate` | device the judge stages use instead of the case's; recorded, and not scorable when it differs | the case's `judge.device` |
| `ABENCH_JUDGE_IMAGE` | `tools/judge_container.py`; set by `abench calibrate --image` | judge image instead of the case's profile image (unscored validation) | the profile image |
| `ABENCH_JUDGE_BACKEND` | `tools/oj_eval.py` | judge backend when a caller names none | `host` (the CLI and the runner pass one) |
| `ABENCH_JUDGE_TOOLS_SHA256` | `tools/oj_eval.py` | expected tree hash of `tools/`; when set, a different tree is not scorable | not pinned |
| `ABENCH_RECOVERY_DIR` | `tools/agents/lifecycle.py` | registry of runs retained for collection recovery | `~/.abench/recovery` |
| `ABENCH_REJUDGE_ARCHIVE` | `tools/abench.py` (`judge --rejudge`) | where replaced evaluations are kept | `~/.abench/rejudge-archive` |
| `ABENCH_CODEX_AUTH_FILE` | `tools/agents/credentials.py` | ChatGPT subscription login (`auth.json`) of the Codex harness | `~/.codex/auth.json` |
| `ABENCH_SLOW_TESTS` | `tests/` | `1`: also run the slow tier (reference submissions through case pipelines) | fast tier only |
| `ABENCH_TEST_IMAGE` | `tests/test_container_agent.py`, `tests/test_container_judge.py` | local CPU profile image for the opt-in real-Docker tests | those tests are skipped |

## Rootless Docker behind a host proxy

Container creation and file copies are outside the timed interval of a stage; the stage protocol keeps both the
parent's and the child's time measurements. A rootless daemon records whether cgroup limits are enforced
(`resources_enforced`; a judge without them is not scorable). GPUs are given to containers through native NVIDIA CDI
or `--gpus` (`ABENCH_GPU_MODE`), so no registered NVIDIA runtime is needed.

A rootless daemon reaches a proxy on the host loopback through its gateway once a user-level systemd drop-in allows it.
The drop-in
(`~/.config/systemd/user/docker.service.d/<name>.conf`, then `systemctl --user daemon-reload` and
`systemctl --user restart docker`) lets the rootless namespace reach a proxy on the host loopback through its
gateway; the addresses below are placeholders:

```ini
[Service]
Environment="DOCKERD_ROOTLESS_ROOTLESSKIT_DISABLE_HOST_LOOPBACK=false"
Environment="HTTP_PROXY=http://192.0.2.1:7890"
Environment="HTTPS_PROXY=http://192.0.2.1:7890"
Environment="NO_PROXY=localhost,127.0.0.1,::1"
```

Runs then set `ABENCH_EGRESS_UPSTREAM=http://192.0.2.1:7890`. Builds keep the host-side registry authentication on
the host proxy and give the build containers the namespace address:

```sh
HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890 ABENCH_BUILD_PROXY=http://192.0.2.1:7890 ABENCH_BUILD_NETWORK=host ./abench images build --profile abench
```
