# Running RoadSight on CSC Roihu

How this codebase gets from a local machine onto CSC's Roihu supercomputer
(GH200 GPUs) via VSCode Remote-SSH, and how the Ultralytics hyperparameter
search in `tune/tune.py` runs there as a Slurm job that outlives both the SSH
session and the 24h certificate.

**Allas (CSC's object storage) is not wired up yet.** The dataset comes from
Roboflow and code comes from GitHub, so nothing currently depends on it. It
remains the right place to archive gitignored training output (`*.pt`,
`wandb/`, `run/`) once a real search has produced something worth keeping —
see [§6](#6-allas-deferred).

---

## 1. SSH access to Roihu

Roihu requires an SSH key **and** a signed, 24h-lived certificate — a plain
key alone is rejected.

1. Generate a key on the local machine (never on Roihu — the private key has
   to live wherever VSCode's Remote-SSH client runs from):
   ```
   ssh-keygen -a 100 -t ed25519
   ```
2. Upload the public key at [my.csc.fi](https://my.csc.fi) → SSH keys, then
   sign it there to get a certificate (valid 24h; CSC's certificate helper
   tool can automate the daily re-sign — see
   [docs.csc.fi/support/tutorials/roihu](https://docs.csc.fi/support/tutorials/roihu/)).
3. Save the downloaded certificate as `~/.ssh/id_ed25519-cert.pub` (same
   basename as the key, `-cert.pub` suffix — that naming is required).
4. `~/.ssh/config`:
   ```
   Host roihu
       HostName roihu-gpu.csc.fi
       User <csc-username>
       IdentityFile ~/.ssh/id_ed25519
       CertificateFile ~/.ssh/id_ed25519-cert.pub
       IdentityAgent none
   ```
   `IdentityAgent none` matters: without it, ssh routes signing through the
   desktop's gnome-keyring agent, which can hang indefinitely trying to show
   an unlock dialog that never renders over a remote/headless session,
   instead of just prompting for the passphrase. Setting it to `none` makes
   ssh (and VSCode) prompt directly.
5. Verify the certificate anytime with `ssh-keygen -L -f
   ~/.ssh/id_ed25519-cert.pub` — it decodes the expiry and your CSC username
   (the `Principals` field) without needing to log in.

**First connection / host key**: verify Roihu's host key fingerprint against
CSC's published table
([docs.csc.fi/computing/connecting](https://docs.csc.fi/computing/connecting/))
before accepting it — `ssh-keyscan -t ed25519 roihu-gpu.csc.fi | ssh-keygen
-lf -` and compare.

## 2. VSCode Remote-SSH

Install the **Remote - SSH** extension, then Remote Explorer → SSH Targets →
`roihu`. If it doesn't show up in the list, reload the window
(`Ctrl+Shift+P` → "Developer: Reload Window") — the extension caches
`~/.ssh/config` at startup and won't pick up an entry added after VSCode was
already open.

Don't run training from the VSCode integrated terminal — it executes on the
shared login node, not a GPU allocation. Everything GPU-bound goes through
Slurm (`sbatch`/`srun`), below.

## 3. GitHub access on Roihu

The repo is private, so cloning needs auth. Rather than a repo-scoped deploy
key (read-only, doesn't cover push), we added an SSH key generated *on Roihu*
to the **GitHub account** directly, so Roihu can push and pull like any other
dev machine:

```
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_github_deploy -N '' -C 'roihu-roadsight-deploy'
```

added at github.com/settings/ssh/new, with `~/.ssh/config` on Roihu pointing
`github.com` at that key:

```
Host github.com
    HostName github.com
    User git
    IdentityFile ~/.ssh/id_ed25519_github_deploy
    IdentitiesOnly yes
```

Then the usual `git clone https://anonymous.4open.science/r/roadsight-XXXX`.

## 4. Dataset

`dataset_prepare.py` pulls from Roboflow using `codebase/.env` (gitignored —
copy it over separately, e.g. `scp codebase/.env roihu:~/roadsight/codebase/.env`),
but it *also* requires `roadsight/images/sorted/` (the original, full-res
images — gitignored, not in the Roboflow export either) to already exist
alongside the repo. That's local-only data and has to be synced explicitly:

```
rsync -az images/sorted/ roihu:~/roadsight/images/sorted/
```

With both in place:
```
cd codebase && python3 dataset_prepare.py
```
Roboflow export supplies the labels and backfills any image with no local
original; `images/sorted` supplies everything else. Output: `data/data.yaml`,
`data/metadata.json`, `data/tags.json`, and the `train/valid/test` splits.

## 5. Python environment

Roihu provides CUDA-enabled PyTorch as a module rather than something to
`pip install` from scratch:

```
module load python-pytorch/2.10    # torch 2.10.0+cu130
pip install --user -r <(grep -v '^torch$' codebase/requirements.txt)
```

Excluding `torch` from the pip install avoids fighting the module's own
build. Everything lands under `$PYTHONUSERBASE` (`~/.local/<arch>`), which
`/etc/profile.d/zz-csc-env.sh` puts on `PATH` automatically.

**Non-interactive SSH gotcha**: that profile script — and therefore the
`module` command — only activates for interactive shells (`if [ -z "$PS1"
]; then return; fi`). Running a one-off command over `ssh host "..."` is
non-interactive, so `module` comes back "command not found" unless you force
it:
```
export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
```
Inside an actual `sbatch` script this isn't needed — Slurm's batch shell
sources the profile normally.

## 6. Allas (deferred)

Not configured. The mental model to keep straight: Roihu has its own
home/scratch filesystem, which is what GPU nodes actually read from during a
job — Allas is S3-style object storage, not something a training script reads
from directly. The intended split, whenever this gets set up:

- Roihu's own filesystem — code + live dataset during a job.
- Allas — durable archive for what's gitignored and would otherwise vanish
  when scratch gets cleaned or an allocation ends: `codebase/run/`,
  `wandb/`, `bench/best.pt`.

Setup would be `module load allas && allas-conf project_XXXXXXX`
(interactive — needs the CSC password, so it has to be run by hand, not
scripted) followed by `rclone` against the `s3allas-project_XXXXXXX:` remote
(Roihu defaults to the S3 protocol, unlike Puhti/Mahti's Swift-based
`allas:`).

## 7. Slurm partitions

| Partition | Max walltime | Notes |
|---|---|---|
| `gputest` | 15 min | quick smoke tests |
| `gpuinteractive` | 12h | |
| `gpumedium` / `gpularge` | 1-12:00:00 (36h) | differ only in max node count per job |

All GPU partitions draw from the same 126-node GH200 pool (`rg[1101-3144]`),
so queue depth varies a lot by partition even though the hardware is shared —
worth checking `squeue -p <partition> -h | wc -l` across partitions before
submitting if one looks backed up. `gpumedium` was seen with 200+ jobs queued
while `gpuinteractive` had 10, for example.

Submit with `--account=project_XXXXXXX` (the <project-name> project; GPU/CPU/
storage billing units are tracked per-project, check balances with
`csc-projects`).

## 8. Running the tuning search

`tune/tune.py` runs Ultralytics' `Tuner` against the search space in
`tune/tune.yaml` (300 trials, ~76h estimated on a local RTX 2080 Ti — less
expected on a GH200, but still longer than any single partition's 36h cap).
It's resumable by construction: the output directory
(`run/tune/RoadSight-tune-<model>/<session>`) is stable across invocations,
and `Tuner` counts existing rows in that directory's `tune_results.ndjson` to
decide which trial to start from. Running it again after a partial search
just continues.

`tune/roihu_tune.sbatch` (**not yet run** — the full search hasn't been
submitted) wraps this in a self-resubmitting chain: each 36h chunk runs
`tune.py`, then checks the trial count against the 300 target and
resubmits itself via `sbatch` if incomplete, capped at 8 links (~12 days) as
a runaway safety net. This runs entirely under Slurm, independent of the SSH
session, VSCode, or the 24h certificate — closing the laptop doesn't stop it.

`tune/smoke_test.sbatch` is the cheap version: a 1-epoch Ultralytics train on
the bundled `coco8` dataset plus import checks for `torch`/CUDA, `wandb`
(offline mode, no credentials needed), and `roboflow` — meant to catch
environment problems before committing 36h+ of GPU budget to the real search.

### Known gotcha: cluster-wide kernel update (as of 2026-08-25)

As of this writing, every `rg*` GPU node across all four GPU partitions shows
`draining`/`drained` with reason `kernel-update` (`sinfo -R`) — a CSC-side
maintenance event, not anything wrong with the job or environment. Jobs
queue normally and will start once nodes return to service; no action
needed beyond leaving them queued.
