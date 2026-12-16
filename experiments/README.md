# Reproduce the Slurm studies

The [main reader](../versions/residual_binding/reader.py) has a fixed inference head bank. The experiments in this directory test what can be read from its outputs and how attention changes with the task. Some downstream diagnostics fit additional classifiers on labeled development examples. Each study specifies what information those classifiers receive.

| Study | Implementation and protocol | Tables and figures |
| --- | --- | --- |
| Attention and implicit roles | [Roles](roles/README.md) | [PDF](../results/roles/Role-Attention.pdf), [figures](../results/roles/figures), [tables](../results/roles/tables) |
| Concept recovery, ordered sentences, arithmetic, suppression and swaps | [Implicit concepts](implicit/README.md) | [Report](../results/implicit-report/REPORT.md), [tables](../results/implicit-report) |
| Trailing spaces, filtering and the Gemma poetry cohort | [Format audit](format/README.md) | [Paired results](../results/format-audit-v1/REPORT.md) |

## CPU replay from saved measurements

From the repository root, use Python 3.12 and a clean environment. The following commands reproduce all three studies.

```sh
python3.12 -m venv .venv-replay
. .venv-replay/bin/activate
python -m pip install -r experiments/roles/requirements.txt
python experiments/replay.py all
```

Replace `all` with `roles`, `implicit` or `format` to run one study. The format audit needs the archived implicit study for its comparisons. The [replay script](replay.py) fetches only the required compressed measurements from [the pinned data commit](https://github.com/georgejammal/prefix-lens/tree/a96df873e793d34155b909cd172a73faedd2a19d/records), about 183 MiB for the complete set. It checks each file against [the SHA-256 manifest](records.json) before extraction. No cluster access, model checkpoints or API tokens are required. The default working directory is `runs/<study>`. For another replay choose a new empty directory with `--out`.

The generated CSV files are in the run's `outputs` directory. The attention report is in `output/pdf/Attention-and-Roles`. The implicit study includes an offline example viewer at `outputs/implicit-report/examples.html`. Replays compare the generated tables with the published ones. The Slurm accounting ledgers describe the original jobs and are separate from the predictions.

To verify the full archive via Git and run offline after downloading the dependencies, use the following from a checkout.

```sh
git fetch --no-tags origin refs/heads/measurements-v1
mkdir -p runs/cache
git archive a96df873e793d34155b909cd172a73faedd2a19d records | tar -xf - -C runs/cache
python experiments/replay.py all --offline --out runs/offline
```

## Collect fresh measurements on Slurm

These commands describe a new experiment. The replay above does not submit jobs. Stage the experiment code on a shared filesystem once, from the checkout on your cluster.

```sh
python experiments/replay.py prepare --out runs/gpu
```

The staged code is under `runs/gpu/work`. It links to the repository’s fitted OLMo and Qwen readers and the [vendored J++ helpers](../third_party/jpp_lens/README.md). The [batch driver](slurm.sbatch) expects to be submitted from the checkout root. Set `STUDY_PYTHON` to an absolute Python executable in your GPU environment and set `HF_HOME` to your populated model cache. Use the account, time limit, memory and GPU options appropriate to your site. Only the driver invokes srun.

The original native runs used the root [requirements](../requirements.txt) plus pandas. The V100 jobs used PyTorch 2.7.1+cu118 and the [Volta fallback](implicit/volta.py) for unsupported BF16 operations. It accumulates those operations in FP32 and rounds the outputs back to BF16. The attention collector uses this specific runtime. Keep the two environments separate. The loader pins the model and map revisions. Do not mix fresh measurements with the replay directories or reuse one output directory across incompatible checkpoints. Completed batches are reused.

For Gemma, provide an absolute path in `IP_GEMMA_READY` to a local JSON object containing `model`, `lens` and `revision`. The first two fields are paths to the [Gemma 4 31B snapshot](https://huggingface.co/google/gemma-4-31B/tree/5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89) and the [frozen J++ maps](https://huggingface.co/koayon/jpp-lenses/blob/237dab6ea0e611d964bf407f13ba1655f1a6ae43/gemma-4-31b/lens.pt). Use revision `5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89` and keep the map commit in the lens path. Model checkpoints and the two hardware-specific Gemma reader fits are external to the CPU replay. See the [calibration steps](implicit/README.md) before collecting fresh Gemma outputs.

| Driver arguments | Purpose |
| --- | --- |
| `main MODEL`, `transfer MODEL` | Collect the period and both question endpoints in separate output trees on V100 |
| `intervene olmo` | Exchange attention between city spans after preparing the OLMo donor bank |
| `native MODEL STAGES...`, `volta MODEL STAGES...` | Run the requested implicit benchmark stages in the appropriate runtime |
| `calibrate gemma` | Fit the native Gemma reader and evaluate the initial tasks |
| `voice MODEL`, `flip MODEL` | Run the independent V100 voice and paired-event experiments |
| `format MODEL`, `poetry gemma` | Collect native prompt-format and poetry control predictions |

The archived runs use OLMo 3 7B Instruct, Qwen3.6 27B and Gemma 4 31B. Model keys are `olmo`, `qwen` and `gemma`. Inspect the [implicit job ledger](../results/implicit-report/allocations.csv) and [attention job ledger](../results/roles/allocations.csv) for the actual resource allocations. Wall times include setup and loading.
