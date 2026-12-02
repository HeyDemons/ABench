# ABench

ABench evaluates research agents: start from an anchor paper, study related work, and improve a method within a
fixed compute budget. The agent receives the task, interface, report templates and public training data. After
its session ends, an independent judge evaluates the submitted code and checkpoint on a held-out split. Labels,
reference values and the hidden-set key stay outside the agent environment.

There are **73 cases in 20 tracks**, grouped into five [categories](spec/categories.yaml): `llm_opt`, `llm_post`,
`cv`, `data_science` and `pro`. The default selection is `--suite all`; [suite definitions](spec/suites.yaml) pin
its version, which is retained in each run record. [verify.csv](verify.csv) records data readiness, calibration,
activation and blockers.

## Set up a host

Use Python 3.10+ and Docker Engine (rootful or rootless) on Linux. GPU cases also need NVIDIA support in Docker.
All current cases use the versioned `abench` task image, including the scientific Python,
PyTorch/CUDA compiler, Hugging Face, FlashAttention, diffusion and simulation dependencies. CPU and GPU allocations
remain case-specific. The unified image is built for `linux/amd64` only, so container runs need a `linux/amd64`
Docker host. On macOS, Docker Desktop on Apple silicon reports `linux/arm64`, where `images build --profile abench`
refuses the native platform; a Mac can still download and freeze data (`prepare --steps download,freeze`), run the unit
tests and the host smoke check below. Harness CLIs are pinned in
[spec/env/images.yaml](spec/env/images.yaml), built once per host, and mounted into the task image as read-only
bundles with their own Node.js runtime.

```bash
python3 -m pip install numpy pyyaml
cp .env.example .env                         # fill in the model credential for your harness
python3 tools/hidden_store.py keygen ~/.abench/hidden.key
./abench images build --profile abench
./abench images build --agent dsh
docker pull python:3.11.13-slim-bookworm       # egress fallback image from spec/env/images.yaml
```

`prepare` imports further packages per case, only when that case is prepared: `pandas` (also for the example case
`DS-GBM-001` below), `pyarrow`, `scipy`, `h5py`, `Pillow`, `soundfile`, `nibabel`, `tokenizers`, `transformers`,
`torch`, `diffusers` and `pytorch-fid`. Install the ones your cases need.

Install the `abench` task image and the harness bundles you use; one task image serves every case and harness.
`abench@1.1.0` is one Dockerfile on `python:3.11.13-slim-bookworm`, with the CUDA toolkit copied from the pinned
`nvidia/cuda` development image; it keeps every package version of `abench@1.0.0` (`keep_versions`) and adds LIBERO,
MuJoCo, robosuite, h5py, gsplat (CUDA kernels prebuilt) and num2words. MuJoCo renders offscreen with EGL on the
session's GPU (`MUJOCO_GL=egl`). The one exception is E-VLA-003, which runs in `abench-lerobot@1.0.0`: the task image
plus lerobot 0.4.4, whose requirements move six of its pins.
Egress uses the source image named in the image manifest. Image locks, the bundle's CLI version and its content
lock are recorded with every run. By default (development lock policy) a missing or mismatched lock, CLI version or
frozen suite identity is warned about and recorded, not enforced; `ABENCH_STRICT=1` (release mode) requires matching
task/egress image locks, the verified CLI version and an unchanged suite member. The default suites are `all@2.4.3`
and `calibration@2.4.1`. All cases share the one task image: a run recorded in an earlier image is judged again
in the current one, with the environment change recorded as `contract_drift` (strict mode refuses such a run).
Keep the hidden key outside the repository. See
[operator setup](spec/sandbox_runner.md#operator-setup) for image locks, proxies and Docker verification.

Install the [offline paper index](tools/paper_search/README.md) from the arXiv metadata snapshot, then run:

```bash
./abench doctor
```

Before a formal run, require working isolation and paper-index checks. The index provides titles and abstracts;
agents read full papers through the logged research proxy. Dataset/model hubs and each case's source hosts stay
blocked. A model harness run without an index is refused (`--allow-no-papers` overrides that in development
mode, never under `ABENCH_STRICT=1`); check the `paper_index` result in `doctor`.

## Prepare and run a case

The example uses the CPU case `DS-GBM-001` and the `dsh` harness. Once the host is ready, download, verify and
freeze the case; `prepare` also calibrates and activates it, the case author's check of the reference:

```bash
./abench prepare --cases DS-GBM-001 --raw-root ~/abench-raw
```

`prepare` skips finished work and reports cases that need operator input. A run scores once the case's data is
frozen; calibration and activation are not a precondition (`--steps download,freeze` stops before them). GPU
calibration needs `--gpus`; strict mode also needs `--allow-nonreference-gpu` for a different GPU model. Activation
requires all configured reference seeds, finite metrics and hard gates to pass. See
[reference calibration](spec/validation/reference-calibration.md) for failed-run recovery.
[Preparation details](spec/sandbox_runner.md#prepare-and-calibrate) cover manual sources,
synthetic validation and the lower-level commands.

To reproduce an existing release on another machine, transfer its frozen inputs:

```bash
# Publisher: exports public data, encrypted test data, models and the matching data lock.
./abench data export --cases A-LIN-002 --out A-LIN-002-data.tar.gz \
  --hidden-key-file ~/.abench/hidden.key

# Recipient: same case code/specification and the matching evaluator key, provisioned separately.
./abench data import --bundle A-LIN-002-data.tar.gz --hidden-key-file ~/.abench/hidden.key
./abench data verify --cases A-LIN-002 --hidden-key-file ~/.abench/hidden.key
```

The bundle includes neither authentication credentials nor hidden-set keys or generator seeds. Import verifies
every file hash, the case definition and the authenticated hidden plaintext before publishing it. It refuses to
overwrite a different frozen data release. `--without-models` exports a smaller bundle when the recipient already
has exactly matching frozen model directories. The publisher's `data_release_id` can be supplied to import with
`--expected-id`; verification prints each case's `data_identity`. Compare these identities as well as the suite
and code version when comparing results. Evaluation and batch reports also record `data_identity` for new runs;
historical runs remain usable without this optional field.

Generated test sets no longer acquire a new random seed during preparation. A rebuild reuses the private seed
escrow beside the evaluator key. The first freeze of a new data release requires an explicitly supplied generator
seed; a conflicting seed is refused. To reproduce a published release on a new machine, import its bundle rather
than generating another test set. Rebuilding an existing locked release refuses changed input hashes before
publication; an exact rebuild retains its activation/calibration. Data freezing and preparation do not promise
bitwise equality of model training across GPU/software environments; data identity and training variation are
separate checks.

Run the plumbing agent once after preparing a case or changing the host, then run the research agent. Records name
the evaluator's `tools/` tree; to pin a reviewed one, export its hash first (optional; a different tree then does not
score):

```bash
export ABENCH_JUDGE_TOOLS_SHA256="$(python3 -c 'import sys; sys.path.insert(0,"tools"); import oj_eval; print(oj_eval.tree_hash(oj_eval.TOOLS))')"
./abench run --case DS-GBM-001 --agent mock
./abench run --case DS-GBM-001 --agent dsh
./abench summarize runs/dsh-deepseek-flash/data_science/DS-GBM-001/RUN_ID
```

Runs are stored under `runs/<harness>-<model>/<category>/<case>/<run-id>/`; `mock` and `oracle` use their own labels.
When `--base-url` or `--claude-model` changes a configuration's endpoint, the model part (also `run_config.model` and
job reports) reads `<configuration>+custom`; an `ANTHROPIC_BASE_URL` that differs from the configuration is refused.
Each record retains the agent trajectory, submission, resource use, image/CLI identity, cleanup and evaluation.
`--defer-evaluation` collects a submission for later `./abench judge --run PATH`.

Raw run records and host-local image locks contain private deployment information. To share selected structured
metadata, create a separate publication copy:

```bash
python3 tools/redact_records.py PATH/evaluation.json --out exports/evaluation.public.json
```

The filter supports JSON, YAML and JSONL; it removes deployment identities and recognized credentials, including
known secret values from the record, process environment and local `.env`. Measurements, software/hardware models,
image digests and fixed `/abench` paths are retained. Each output object is marked `sanitized_public_copy` and
unscorable; it cannot replace original attestation evidence. Existing files and symlinks are refused. This tool
handles structured operator metadata, not raw logs or native session transcripts, which remain private.

To publish source without the private identities retained in older Git commits, export the reviewed working tree
as a separate archive:

```bash
python3 tools/export_public.py --out exports/abench-public.tar.gz --include-untracked
```

The archive contains current source bytes and a per-file manifest. It excludes Git history, run records, frozen
data, local image locks and private configuration. `--include-untracked` includes new source files before they are added to Git;
ignored files remain excluded. Source symlinks, recognized credentials and deployment identities stop the export.
The existing development history and private files stay in place.

**Scoring and validation are distinct.** Scoring requires real frozen data, trusted tools, verified Docker
isolation, `linux/amd64`, and attested resource budgets; with `ABENCH_STRICT=1` it also requires matching image and
CLI locks (by default they are recorded and warned about). Reference calibration (activation) is recorded as
`reference_calibrated` and does not gate scoring. Synthetic runs, host smoke and reference calibration runs are
unscored; every case, including `TC-FT-001` and `DS-PIPE-002`, is on the leaderboard. A GPU model different from the reference is
recorded and can score (strict mode needs the explicit flag); shared GPU validation is
unscored and Pro runs require an exclusive four-GPU node. See the [evaluation contract](spec/oj_contract.md).

Without Docker, use a process-and-format smoke check:

```bash
./abench run --case TC-FT-001 --agent mock --backend host --smoke
```

## Choose a harness and model

| `--agent` | Harness | Default model | Credential variable | Protocols |
|---|---|---|---|---|
| `claude` | Claude Code | `claude-opus-5-5` | `ANTHROPIC_API_KEY` | anthropic |
| `codex` | Codex CLI | `gpt-6-astra` | `OPENAI_API_KEY` | openai-responses |
| `gemini` | Gemini CLI | `gemini-4-argon` | `GEMINI_API_KEY` | gemini |
| `dsh` | DeepSeek Harness | `deepseek-flash` | `DEEPSEEK_API_KEY` | anthropic, openai-chat, openai-responses, gemini |
| `zcode` | ZCode | `glm-5.3` | `ZAI_API_KEY` | openai-chat, openai-responses, anthropic |
| `agy` | Antigravity CLI | `agy-neon-high` | `ABENCH_AGY_AUTH_FILE` (subscription login) | antigravity |

`./abench harnesses` lists pinned versions and capabilities. Each harness uses its own bundle; no per-harness
image is built. [spec/models.yaml](spec/models.yaml) defines endpoints
and parameters independently of harnesses; use `--model`, `--effort` and `--base-url` to choose a compatible route.
The runner verifies the CLI before authentication and metering. Provider-side web tools are disabled, native
sessions are retained, and provider failures are classified separately from agent failures.
[Harness details](spec/sandbox_runner.md#harnesses) describe these controls.

`ABENCH_ALLOW_PROVIDER_TOOLS=1` turns the provider-side tools on for a separate run series. Such runs are filed as
`runs/<harness>-<model>+provider-tools/` and grouped apart in job reports, and their provider tool use does not make
them unscorable. A job keeps the setting it was created with when it resumes.

```bash
ABENCH_ALLOW_PROVIDER_TOOLS=1 ./abench jobs run --category data_science --agent dsh --model deepseek-flash
```

Codex can also use a ChatGPT subscription login instead of an API key:

```bash
export ABENCH_CODEX_AUTH_FILE="$HOME/.codex/auth.json"  # created by codex login
./abench run --case TC-FT-001 --agent codex --model codex-chatgpt \
  --effort low --smoke --defer-evaluation --timeout-seconds 300
```

Keep `auth.json` outside the repository with mode `0600`. On a remote host, use `codex login --device-auth`
or transfer your existing login cache over SSH. The runner installs it privately in the container and writes
refreshed credentials back to the source cache. One run at a time may use the same cache, including across NFS
hosts. The subscription preflight uses the real CLI; its egress policy permits `chatgpt.com` and token refresh
at `auth.openai.com`. Set `ABENCH_EGRESS_UPSTREAM=http://host:port` if the server needs an HTTP proxy.
The default `--model gpt-6-astra` continues to use `OPENAI_API_KEY`.

The Antigravity CLI runs only with an Antigravity subscription login. The account owner logs in once on the
server, with file storage instead of the desktop keyring, self-update off (the bundle directory is writable on the
host) and a HOME kept for this purpose; `agy` prints a sign-in URL and asks for the code. A server without direct
internet access needs `HTTPS_PROXY` for this step:

```bash
./abench images build --agent agy               # the pinned agy binary; bin/agy also runs on the host
mkdir -p "$HOME/.abench/agy-home" && chmod 700 "$HOME/.abench/agy-home"
HOME="$HOME/.abench/agy-home" AGY_CLI_FORCE_FILE_TOKEN_STORAGE=true AGY_CLI_DISABLE_AUTO_UPDATE=true \
  ~/.abench/harness/agy-*/bin/agy
export ABENCH_AGY_AUTH_FILE="$HOME/.abench/agy-home/.gemini/antigravity-cli/antigravity-oauth-token"
./abench run --case TC-FT-001 --agent agy --smoke --defer-evaluation --timeout-seconds 300
```

The runner refuses a token file that is readable by others or inside the repository. It installs the file
privately in the container, writes the refreshed file back, and lets one run at a time use the same file, including
across NFS hosts. The model id carries the effort level, so `--effort` is refused. The egress policy permits only
the exact hosts listed under `harness_allow.agy` in [spec/egress_policy.yaml](spec/egress_policy.yaml), taken
from the hosts a logged-in check observed. Provider-side tools (`search_web`, `read_url_content`, browser,
image generation, marketplace and MCP tools) are denied by a hook, and a run in which one ran anyway is
unscorable (unless the run allowed them with `ABENCH_ALLOW_PROVIDER_TOOLS=1`). The operator is responsible for checking that the subscription's terms allow this use.

## Run batches

```bash
./abench cases list --category cv
./abench jobs run --category llm_opt --agent dsh --dry-run
./abench jobs run --cases TC-FT-001,DS-PIPE-002 --agent mock -n 2
./abench jobs resume JOB_ID -n 2
./abench jobs status JOB_ID
./abench jobs report JOB_ID
```

Selection shares the catalog with the website: `--suite`, `--category`, `--difficulty`, `--resources`, `--area`,
`--type`, `--subset` and `--cases`. Repeat `--agent`/`--model` for a matrix and use `--attempts` for repeats. Jobs
lease resources, preserve interrupted attempts and retry infrastructure failures; a judge-only failure reuses the
collected submission. `jobs resume` keeps entries skipped for the machine's hardware or GPU options (their case may
have run in another job meanwhile) and says so; `--retry-skipped` checks them again. Entries skipped for a missing
credential or the GPU-hour cap are always checked again. [Scheduling and
recovery](spec/sandbox_runner.md#catalog-jobs-and-verification) has the details.

If collection fails after the agent ends, `jobs resume` collects that same stopped execution again. For a single
run, use `./abench recover --run PATH` (or add `--collect-only`, then judge separately). This never starts the agent
or its budget meter again. Pending collection is protected from ordinary garbage collection; explicitly discard it
with `./abench gc --run-id RUN_ID --discard-recovery` when it is no longer needed.

`--provider-concurrency` limits simultaneous agent sessions per endpoint/account within a job (default 1).
Transient provider failures use an outer cooldown before another attempt. `jobs status` and `jobs resume` replay
the durable per-entry journal; `job.json` remains a compatible checkpoint written at startup and exit.
`./abench jobs` exits with 1 when an entry ends as `failed` or `scheduler_error`, and with 0 otherwise.

## Develop and verify

```bash
python3 -m pip install --group dev    # development tools (pip 25.1 or newer); see pyproject.toml
make check                            # lint, unit tests and the generated-contract checks below
```

`make check` runs `make lint` (`ruff check tools tests`), `make test` and `make generated`, which are:

```bash
python3 -m unittest discover -s tests
python3 tools/validate_task_statement.py --strict
python3 tools/build_standard_cases.py --check
python3 tools/render_design_report.py --check
python3 tools/verify_registry.py --check
python3 tools/test_split.py --check
python3 tools/images.py generate --check
```

Unit tests cover behavior; the other commands check generated contracts, reference reports (rendered from their YAML
sources), registry, testing split and Dockerfiles.
`make test` skips the slow tier, the tests that run reference submissions through case pipelines end to end (minutes);
`make test-all` (or `ABENCH_SLOW_TESTS=1`) includes it, and CI runs both tiers.
`make test-strict` runs the unit tests again under `ABENCH_STRICT=1` (release lock policy), as CI does.
`python3 -m pytest tests -q` runs the same suite with the same counts and can report the slowest tests
(`--durations=20`); CI uses `unittest`.
Docker integration checks are opt-in; see [operator setup](spec/sandbox_runner.md#verify-both-sides).

| Reference | Contents |
|---|---|
| [Sandbox runner](spec/sandbox_runner.md) | Host setup, images, isolation, networking, records and recovery |
| [OJ contract](spec/oj_contract.md) | Views, stage protocol, scoring and provenance |
| [Report contract](spec/report_contract.md) | Reports, bibliography and reference integrity |
| [Task statements](spec/task_statement_standard.md) | Task authoring and agent-visible contracts |
| [Offline paper search](tools/paper_search/README.md) | Index preparation and search behavior |
| [Testing plan](TESTING.md) | Case work list by research area |
| [Website](site/README.md) | Static catalog and local viewing |

`cases/` contains generated task contracts, case harnesses and reference submissions; `spec/` defines their
versioned inputs. `tools/agents/` implements adapters, `tools/harness_bundles.py` packages their CLIs,
`tools/runtime/` implements container execution, and
`tools/catalog.py` supplies the CLI, jobs and website. Changes to tasks, budgets, scoring or agent-visible inputs require a new suite version
before release; during development a changed case still runs and its drift is recorded. Published image versions
and historical records stay immutable.
