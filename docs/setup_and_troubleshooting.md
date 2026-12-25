# Setup and Troubleshooting

How this project's environment was set up, every problem hit along the way, what caused it, and how it was fixed.

## Final working setup

| Item                  | Value                                                         |
| --------------------- | ------------------------------------------------------------- |
| Project location      | External SSD (exFAT): `/Volumes/SANDISK SSD/ml/sklearn-hrflow` |
| Python                | 3.12, managed by `uv`                                         |
| Virtual environment   | `~/.venvs/sklearn-hrflow` (internal disk, **not** `.venv`)    |
| Shell setting         | `export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/sklearn-hrflow"` in `~/.zshenv` |
| Editor                | VS Code, interpreter `~/.venvs/sklearn-hrflow/bin/python`     |

### Setup steps, in order

```bash
# 1. Create the project
uv init --python 3.12

# 2. Keep the virtual environment off the exFAT SSD (see Problem 2)
echo '
# uv: keep project venvs off the exFAT SSD (sklearn-hrflow)
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/sklearn-hrflow"' >> ~/.zshenv
source ~/.zshenv

# 3. Install dependencies (recorded in pyproject.toml and uv.lock)
uv add scikit-learn numpy pandas matplotlib seaborn joblib
uv add --dev jupyterlab pytest ruff

# 4. Create the folder structure
mkdir -p data/raw data/processed notebooks src models tests reports

# 5. Verify
uv run python -c "import sklearn; print(sklearn.__version__)"
uv run main.py
```

### Daily use

```bash
uv run python src/salary_prediction.py     # run a script (no activation needed)
uv run jupyter lab                         # notebooks
uv run pytest                              # tests
uv run ruff check .                        # lint

# Only if you prefer an activated shell:
source ~/.venvs/sklearn-hrflow/bin/activate
```

`uv run` always uses the project environment, so activating is optional.

---

## Problem 1 — Hidden `._*` files appearing everywhere

**Symptom:** after `uv init`, files like `._main.py`, `._pyproject.toml`, `._.gitignore` appeared next to every real file.

**Cause:** the SSD is formatted as **exFAT**. exFAT can't store macOS extended attributes (metadata like Finder tags and quarantine flags), so macOS saves them in separate hidden "AppleDouble" files named `._<filename>`. They are recreated whenever a file is written to the drive.

**Fix:** they can't be prevented on exFAT, so keep them out of git. Added to `.gitignore`:

```gitignore
# macOS metadata (exFAT AppleDouble files)
._*
.DS_Store
```

---

## Problem 2 — `matplotlib` / `seaborn` crash on import

**Symptom:**

```
Cannot decode configuration file '.../matplotlib/mpl-data/stylelib/.__classic_test_patch.mplstyle' as utf-8.
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb0 in position 37: invalid start byte
```

**Cause:** same exFAT issue. Installing packages into `.venv` on the SSD created ~8,900 `._*` files inside it. matplotlib loads every `*.mplstyle` file in its style folder, found the binary `._classic_test_patch.mplstyle`, tried to read it as text and crashed. seaborn imports matplotlib, so it failed too.

Deleting the `._*` files (e.g. with `dot_clean`) only works until the next install, because macOS recreates them.

**Fix:** keep the code on the SSD but put the virtual environment on the internal disk (APFS, which supports extended attributes natively):

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/sklearn-hrflow"   # in ~/.zshenv
rm -rf .venv ._.venv
uv add scikit-learn numpy pandas matplotlib seaborn joblib
```

`UV_PROJECT_ENVIRONMENT` tells uv where the project's environment lives instead of the default `.venv`.

**Caveat:** this variable is global — every uv project would use this one environment. For a second project, either change the path or use a per-project tool like [direnv](https://direnv.net/) with an `.envrc` file.

**Why not a symlink** (`.venv → ~/.venvs/...`)? exFAT doesn't support symlinks.

---

## Problem 3 — Packages installed but `dependencies = []`

**Symptom:** packages were in the environment, but `pyproject.toml` still had `dependencies = []` and `uv.lock` listed only the project itself.

**Cause:** either `uv add` failed and rolled back its changes to `pyproject.toml` (likely because of Problem 2), or packages were installed with `uv pip install`, which installs without recording anything.

**Why it matters:** the next `uv sync` / `uv run` removes anything not recorded, and nobody else (or a new machine) could rebuild the environment.

**Fix:** re-run `uv add ...` after fixing the environment location. Always use `uv add`, never `uv pip install`, for project dependencies.

---

## Problem 4 — A `.venv` keeps reappearing on the SSD

**Symptom:** after everything worked, a new `.venv` folder (700 MB – 1.7 GB) kept showing up in the project, and running `uv run` showed:

```
warning: `VIRTUAL_ENV=/Users/.../.venvs/sklearn-hrflow` does not match the project environment path `.venv` and will be ignored; use `--active` to target the active environment instead
Using CPython 3.12.12
Creating virtual environment at: .venv
warning: Failed to hardlink files; falling back to full copy. This may lead to degraded performance.
```

**What each warning means:**

- **`VIRTUAL_ENV ... does not match ... .venv`** — the environment was activated (`VIRTUAL_ENV` was set), but in that terminal `UV_PROJECT_ENVIRONMENT` was **not** set, so uv fell back to its default `.venv`. uv doesn't automatically use whatever environment is activated; it uses the project's configured one.
- **`Failed to hardlink files; falling back to full copy`** — uv keeps a package cache on the internal disk and normally *hardlinks* files from it into the environment (instant, no extra space). Hardlinks can't cross between two different disks, so it copied all 110 packages instead. Harmless by itself, but a clear sign uv was building on the SSD.

**Cause:** the setting was originally in `~/.zshrc`, which zsh only loads for **interactive** terminals. Two things skipped it:

1. **Non-interactive shells** — shells started by tools (Claude Code's shell and its `!` commands, editor tasks, extensions) don't load `~/.zshrc` at all.
2. **Restored terminals** — VS Code restores terminals from previous sessions, and a restored terminal keeps its old environment variables; closing and reopening the panel doesn't start a fresh shell. Running `source ~/.zshrc` in one tab also only affects that tab.

**Permanent fix:** the setting was moved to **`~/.zshenv`**, which every zsh loads — interactive or not:

```bash
# ~/.zshenv
# uv: keep project venvs off the exFAT SSD (sklearn-hrflow)
# In .zshenv (not .zshrc) so non-interactive shells get it too.
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/sklearn-hrflow"
```

and removed from `~/.zshrc` so it's only set in one place. Verified with `zsh -c 'echo $UV_PROJECT_ENVIRONMENT'` (non-interactive) and `zsh -ic '...'` (interactive) — both print the path. Already-open terminals still need restarting once.

**How to check:**

```bash
echo $UV_PROJECT_ENVIRONMENT    # should print .../.venvs/sklearn-hrflow
```

If it prints nothing:

```bash
source ~/.zshenv                # fixes the current terminal
```

and in VS Code: Cmd+Shift+P → **Terminal: Kill All Terminals**, then open a new one, so old terminals aren't restored.

**Extra safety net:** `.vscode/settings.json` (not committed — it contains machine-specific paths):

```json
{
  "python.defaultInterpreterPath": "~/.venvs/sklearn-hrflow/bin/python",
  "terminal.integrated.env.osx": {
    "UV_PROJECT_ENVIRONMENT": "~/.venvs/sklearn-hrflow"
  }
}
```

Use the full absolute path (`/Users/<you>/...`) in the real file; VS Code doesn't expand `~` in every setting.

**Workarounds that always work, whatever the terminal has loaded:**

```bash
UV_PROJECT_ENVIRONMENT=~/.venvs/sklearn-hrflow uv run python src/salary_prediction.py
uv run --active python src/salary_prediction.py     # if the right env is activated
```

**Cleanup** whenever a stray `.venv` appears (it's a disposable copy):

```bash
rm -rf .venv ._.venv
```

---

## Problem 5 — `source .venv/bin/activate` fails

**Cause:** there is no `.venv` in this project anymore (by design, see Problem 2).

**Fix:**

```bash
source ~/.venvs/sklearn-hrflow/bin/activate
```

Optional shortcut in `~/.zshrc`:

```bash
alias hrflow='source ~/.venvs/sklearn-hrflow/bin/activate'
```

---

## Problem 6 — Prompt shows `(sklearn-hrflow) (base)`

**Cause:** Conda auto-activates its `base` environment in every new terminal. `(sklearn-hrflow)` is the project environment; `(base)` is Conda's.

**Is it a problem?** Not really — the most recently activated environment comes first on `PATH`, so `python` is the project's. Check with:

```bash
which python    # should end in .venvs/sklearn-hrflow/bin/python
```

**Optional fix:**

```bash
conda deactivate                                 # this terminal only
conda config --set auto_activate_base false      # permanently (Conda stays installed)
```

---

## Problem 7 — Pylance: `Import "sklearn.linear_model" could not be resolved`

**Cause:** VS Code was using a different Python interpreter than the project environment, so it couldn't find scikit-learn. The code itself was fine — it ran correctly with `uv run`.

**Fix:** Cmd+Shift+P → **Python: Select Interpreter** → **Enter interpreter path** → `~/.venvs/sklearn-hrflow/bin/python`. If the warning stays, run **Developer: Reload Window**.

`python.defaultInterpreterPath` in `.vscode/settings.json` only applies if no interpreter was chosen before, so selecting it manually is the reliable step.

---

## Git and GitHub setup

### `.gitignore` additions

```gitignore
# macOS metadata (exFAT AppleDouble files)
._*
.DS_Store

# Data and trained models (keep folder structure)
data/raw/*
data/processed/*
models/*
!data/raw/.gitkeep
!data/processed/.gitkeep
!models/.gitkeep

# Editor settings (machine-specific paths)
.vscode/
```

- **Data and models are ignored** because datasets and trained model files are often large and regenerable. The `!` lines are exceptions so the empty folders still exist in the repo.
- **`.gitkeep`** — git doesn't track empty folders, so an empty `.gitkeep` file is placed in each one (`data/raw`, `data/processed`, `models`, `notebooks`, `src`, `tests`, `reports`). It's a convention, not a git feature.
- **`.vscode/`** — contains absolute paths specific to one machine.

### Creating the GitHub repo

```bash
git add . && git commit -m "Initial project setup"
gh repo create sklearn-hrflow --private --source=. --push
gh repo edit --description "..." --add-topic scikit-learn,machine-learning,...
gh repo edit --visibility public --accept-visibility-change-consequences
```

### Privacy note for a public repo

Commit author emails are visible on public repos. To hide it on future commits, enable **Keep my email addresses private** at <https://github.com/settings/emails> and set the no-reply address:

```bash
git config user.email "<id>+<username>@users.noreply.github.com"
```
