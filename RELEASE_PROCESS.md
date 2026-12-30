# Release Process

This guide is intended for maintainers of Keras and its pluggable backend
packages. Steps below require maintainer permissions to push release branches
and publish GitHub releases.

## Overview

Publishing a GitHub release triggers `.github/workflows/publish-to-pypi.yml` on
the `release: [published]` event, which builds and uploads the package to PyPI
via trusted publishing. Because the workflow runs on `published`, you can safely
save a release as a **draft** to prepare and review release notes, then click
**Publish release** whenever you are ready (for both pre-releases and stable
releases).

Starting with Keras 3.16, `keras` declares optional extras for pluggable
backends in `pyproject.toml`, and each pluggable backend declares a compatible
`keras` dependency in its own `pyproject.toml`:

| Repository | Default branch | Version file | Coupled `pyproject.toml` field |
| :--- | :--- | :--- | :--- |
| [`keras-team/keras`](https://github.com/keras-team/keras) | `master` | `keras/src/version.py` | `[project.optional-dependencies]` (`openvino`, `mlx`, `onnxruntime`) |
| [`keras-team/keras-openvino`](https://github.com/keras-team/keras-openvino) | `main` | `keras_openvino/__init__.py` | `dependencies` (`keras~=...`) |
| [`keras-team/keras-mlx`](https://github.com/keras-team/keras-mlx) | `main` | `keras_mlx/__init__.py` | `dependencies` (`keras~=...`) |
| [`keras-team/keras-onnxruntime`](https://github.com/keras-team/keras-onnxruntime) | `main` | `keras_onnxruntime/__init__.py` | `dependencies` (`keras~=...`) |

Each pluggable backend repo also has its own concise `RELEASE_PROCESS.md` for
repo-specific commands and standalone backend patch releases.

## Version and dependency coupling rules

Under PEP 440, `~=X.Y.0` expands to `>=X.Y.0, ==X.Y.*`:

- **`X.Y.0.dev0` does NOT satisfy `~=X.Y.0`** (`3.17.0.dev0 < 3.17.0`). If
  `keras==X.Y.0.dev0` pins `keras-mlx~=X.Y.0`, `keras-openvino~=X.Y.0`, or
  `keras-onnxruntime~=X.Y.0`, then `pip install "keras[mlx]==X.Y.0.dev0"`,
  `pip install "keras[openvino]==X.Y.0.dev0"`, and
  `pip install "keras[onnxruntime]==X.Y.0.dev0"` fail until stable `X.Y.0`
  exists.
- **`~=X.Y.0.dev0` allows pre-releases** (`X.Y.0.dev0`, `X.Y.0.dev1`, ...,
  `X.Y.0`, `X.Y.1`). Keeping `.dev0` in `pyproject.toml` on a stable `X.Y.0`
  release opts `pip` into pre-releases for that dependency, so `.dev0` must be
  stripped from **both** the version file and `pyproject.toml` before
  publishing stable `X.Y.0`.
- **Patch versions `X.Y.Z` (and `X.Y.Z.devN`, `Z > 0`) DO satisfy `~=X.Y.0`**,
  so standalone patch releases keep `~=X.Y.0` in `pyproject.toml`.

Use this matrix for every release stage:

| Stage / Release type | `keras` (`version.py` \| `pyproject.toml` extras) | `keras-openvino` / `keras-mlx` / `keras-onnxruntime` (`__init__.py` \| `pyproject.toml` dep) |
| :--- | :--- | :--- |
| Default branch (`master` / `main`) | `X.(Y+1).0.dev0` \| `~=X.(Y+1).0.dev0` | `X.(Y+1).0.dev0` \| `keras~=X.(Y+1).0.dev0` |
| Minor dev pre-release (`vX.Y.0.devN` on `rX.Y`) | `X.Y.0.devN` \| `~=X.Y.0.dev0` *(bump to `devN` only if coupled)* | `X.Y.0.devN` \| `keras~=X.Y.0.dev0` *(bump to `devN` only if coupled)* |
| Minor stable release (`vX.Y.0` on `rX.Y`) | `X.Y.0` \| `~=X.Y.0` *(strip `.dev0` in both files)* | `X.Y.0` \| `keras~=X.Y.0` *(strip `.dev0` in both files)* |
| Standalone `keras` patch (`vX.Y.Z` on `rX.Y`) | `X.Y.Z` (or `X.Y.Z.devN` → `X.Y.Z`) \| **keep `~=X.Y.0`** | No release needed |
| Standalone backend patch (`vX.Y.Z` on `rX.Y`) | No release needed | `X.Y.Z` (or `X.Y.Z.devN` → `X.Y.Z`) \| **keep `keras~=X.Y.0`** |
| Coordinated patch (`vX.Y.Z` on `rX.Y`) | `X.Y.Z` \| bump affected extra to `~=X.Y.Z` *(use `.devN` if cutting a dev pre-release first)* | `X.Y.Z` \| bump `keras~=X.Y.Z` *(use `.devN` if cutting a dev pre-release first)* |

---

## Creating a major or minor release (`X.Y.0`)

Major and minor releases are coordinated across `keras`, `keras-openvino`,
`keras-mlx`, and `keras-onnxruntime`. Every minor series uses a shared release
branch named `rX.Y` (for example, `r3.17`) that is also reused for all future
`X.Y.Z` patches.

### 1. Cut the `rX.Y` release branches

Ensure `upstream` points to `keras-team/<repo>` in each clone, then cut `rX.Y`
from each repo's default branch:

```shell
# In keras (default branch: master)
git fetch upstream
git checkout --no-track -b rX.Y upstream/master
git push -u upstream rX.Y

# In keras-openvino, keras-mlx, and keras-onnxruntime (default branch: main)
git fetch upstream
git checkout --no-track -b rX.Y upstream/main
git push -u upstream rX.Y
```

Confirm that on `rX.Y`, all four repos already have:

- Version file (`keras/src/version.py` or `<pkg>/__init__.py`):
  `__version__ = "X.Y.0.dev0"`
- `pyproject.toml`: `~=X.Y.0.dev0` in `keras` extras (`keras-openvino~=X.Y.0.dev0`,
  `keras-mlx~=X.Y.0.dev0`, `keras-onnxruntime~=X.Y.0.dev0`) and in each
  backend's `keras~=X.Y.0.dev0` dependency.

If any repo does not match, open and merge a PR into `rX.Y` to align both files
before proceeding.

### 2. Publish and test the dev pre-release (`vX.Y.0.dev0`)

Development pre-releases are ignored by default by `pip` unless pinned, letting
the team test PyPI wheels and extras end-to-end before publishing stable `X.Y.0`.

1. In each repo (`keras`, then `keras-openvino`, `keras-mlx`, and
   `keras-onnxruntime`), create a GitHub release targeting branch **`rX.Y`**:
   - **Tag:** `vX.Y.0.dev0`
   - **Title:** `Keras X.Y.0.dev0` (or `Keras OpenVINO X.Y.0.dev0` /
     `Keras MLX X.Y.0.dev0` / `Keras ONNX Runtime X.Y.0.dev0`)
   - **Set as a pre-release:** checked
   - **Set as the latest release:** unchecked
   - Save as a draft if you want to review notes first, then click
     **Publish release**.
2. Wait for the `Publish to PyPI` workflow to succeed in all four repos.
3. Verify installation and basic execution in fresh virtual environments:

   ```shell
   # Base Keras pre-release
   pip install "keras==X.Y.0.dev0"

   # Pluggable backend extras (must resolve X.Y.0.dev0 cleanly)
   pip install "keras[openvino]==X.Y.0.dev0"
   KERAS_BACKEND=openvino python -c "import keras, keras_openvino; print(keras.__version__, keras_openvino.__version__)"

   pip install "keras[mlx]==X.Y.0.dev0"
   KERAS_BACKEND=mlx python -c "import keras, keras_mlx; print(keras.__version__, keras_mlx.__version__)"

   pip install "keras[onnxruntime]==X.Y.0.dev0" "keras-onnxruntime[cpu]==X.Y.0.dev0"
   KERAS_BACKEND=onnxruntime python -c "import keras, keras_onnxruntime; print(keras.__version__, keras_onnxruntime.__version__, keras_onnxruntime.get_execution_providers())"
   ```

   Also run smoke tests across the built-in backends (`tensorflow`, `jax`,
   `torch`, `numpy`).
4. If bugs are found during testing:
   - Land the fix on `master` (`keras`) or `main` (`keras-openvino` /
     `keras-mlx` / `keras-onnxruntime`) first.
   - Cherry-pick the commit(s) onto `rX.Y` via a PR (PRs into `rX.Y` run CI;
     direct pushes to `rX.Y` do not trigger `actions.yml`).
   - Bump the version file on `rX.Y` to `X.Y.0.dev1` (and bump `pyproject.toml`
     to `~=X.Y.0.dev1` only if a cross-repo fix requires the newer dev build).
   - Publish `vX.Y.0.dev1` and re-test until ready.

### 3. Prepare and publish the stable release (`vX.Y.0`)

1. Open a version-bump PR targeting **`rX.Y`** in **all four repos** that
   removes the `.dev0` suffix from **both** the version file and
   `pyproject.toml`:

   - **`keras`:**
     - `keras/src/version.py`: `__version__ = "X.Y.0"`
     - `pyproject.toml`:
       ```toml
       onnxruntime = ["keras-onnxruntime~=X.Y.0"]
       openvino = ["keras-openvino~=X.Y.0"]
       mlx = ["keras-mlx~=X.Y.0"]
       ```
   - **`keras-openvino`:**
     - `keras_openvino/__init__.py`: `__version__ = "X.Y.0"`
     - `pyproject.toml`: `"keras~=X.Y.0"`
   - **`keras-mlx`:**
     - `keras_mlx/__init__.py`: `__version__ = "X.Y.0"`
     - `pyproject.toml`: `"keras~=X.Y.0"`
   - **`keras-onnxruntime`:**
     - `keras_onnxruntime/__init__.py`: `__version__ = "X.Y.0"`
     - `pyproject.toml`: `"keras~=X.Y.0"`

2. Confirm CI is green and merge all four `rX.Y` PRs **before** publishing any
   release.
3. Draft the release notes for all four repos (targeting **`rX.Y`**, tag
   `vX.Y.0`, **"Set as a pre-release" unchecked**, **"Set as the latest
   release" checked**).
4. Publish the four releases **back-to-back** (`keras`, immediately followed
   by `keras-openvino`, `keras-mlx`, and `keras-onnxruntime`) so there is no
   window where `pip install "keras[openvino]"`, `pip install "keras[mlx]"`, or
   `pip install "keras[onnxruntime]"` fails to resolve `X.Y.0`.
5. Wait for all four `Publish to PyPI` workflows to succeed, then verify in
   fresh virtual environments that `pip install keras`,
   `pip install "keras[openvino]"`, `pip install "keras[mlx]"`, and
   `pip install "keras[onnxruntime]"` all resolve to `X.Y.0` (with no `.dev`
   wheels pulled).

### 4. Bump `master` / `main` to the next dev version (`X.(Y+1).0.dev0`)

Immediately after `vX.Y.0` is published, open **one atomic PR per repo**
targeting `master` (`keras`) or `main` (`keras-openvino`, `keras-mlx`,
`keras-onnxruntime`) to bump **both** the version file and `pyproject.toml` to
`X.(Y+1).0.dev0`:

- **`keras`** (target `master`):
  - `keras/src/version.py`: `__version__ = "X.(Y+1).0.dev0"`
  - `pyproject.toml`: `onnxruntime = ["keras-onnxruntime~=X.(Y+1).0.dev0"]`,
    `openvino = ["keras-openvino~=X.(Y+1).0.dev0"]`,
    `mlx = ["keras-mlx~=X.(Y+1).0.dev0"]`
- **`keras-openvino`** (target `main`):
  - `keras_openvino/__init__.py`: `__version__ = "X.(Y+1).0.dev0"`
  - `pyproject.toml`: `"keras~=X.(Y+1).0.dev0"`
- **`keras-mlx`** (target `main`):
  - `keras_mlx/__init__.py`: `__version__ = "X.(Y+1).0.dev0"`
  - `pyproject.toml`: `"keras~=X.(Y+1).0.dev0"`
- **`keras-onnxruntime`** (target `main`):
  - `keras_onnxruntime/__init__.py`: `__version__ = "X.(Y+1).0.dev0"`
  - `pyproject.toml`: `"keras~=X.(Y+1).0.dev0"`

Updating both files in a single PR guarantees the next minor release branch
starts with valid dev specifiers on day one.

---

## Creating a patch release (`X.Y.Z`, `Z > 0`)

After `vX.Y.0` ships, `rX.Y` stays at the last released stable version
(`X.Y.0`, `X.Y.1`, ...) with no `.dev0` suffix. Patch releases are cut directly
from `rX.Y` — never create a new `rX.Y.Z` branch, and **do not** bump
`master`/`main`.

### 1. Cherry-pick fixes onto `rX.Y`

Land each fix on `master` (or `main` in a backend repo) first, then cherry-pick
it onto a PR branch based on `upstream/rX.Y` and open a PR targeting `rX.Y` so
CI runs against the release branch:

```shell
git fetch upstream
git checkout --no-track -b release-X.Y.Z upstream/rX.Y
git cherry-pick <commit-sha>
```

### 2. Bump version numbers (standalone vs. coordinated)

- **Standalone `keras` patch** (no pluggable backend release needed):
  - Update **only** `keras/src/version.py` to `"X.Y.Z"`.
  - **Keep** `pyproject.toml` extras at `keras-openvino~=X.Y.0`,
    `keras-mlx~=X.Y.0`, and `keras-onnxruntime~=X.Y.0` so
    `pip install "keras[openvino]"`, `pip install "keras[mlx]"`, and
    `pip install "keras[onnxruntime]"` continue resolving against existing
    `X.Y.0` backend releases.
- **Standalone backend patch** (no `keras` release needed):
  - Follow the backend repo's `RELEASE_PROCESS.md` (`keras-openvino`,
    `keras-mlx`, or `keras-onnxruntime`). Only its `__init__.py` bumps to
    `"X.Y.Z"`; its `pyproject.toml` keeps `"keras~=X.Y.0"`.
- **Coordinated patch** (only when a backend patch depends on a fix introduced
  in `keras==X.Y.Z`):
  - In `keras` on `rX.Y`, bump `keras/src/version.py` to `"X.Y.Z"` and bump
    only the affected backend extra in `pyproject.toml` to `~=X.Y.Z`.
  - In the affected backend repo on `rX.Y`, bump `__init__.py` to `"X.Y.Z"`
    and `pyproject.toml` to `"keras~=X.Y.Z"`.
  - Merge all affected `rX.Y` PRs before publishing.

### 3. Optional dev pre-release (`vX.Y.Z.dev0`)

For larger or coordinated patches where you want PyPI validation before the
final release, first merge a PR into `rX.Y` setting the version file to
`"X.Y.Z.dev0"` (and `~=X.Y.Z.dev0` in `pyproject.toml` **only** for a
coordinated patch; standalone patches keep `~=X.Y.0`). Publish GitHub
pre-release `vX.Y.Z.dev0`, test via `pip install "keras==X.Y.Z.dev0"` (and
extras if applicable), then merge the final `X.Y.Z` PR into `rX.Y`.

### 4. Publish the patch release (`vX.Y.Z`)

1. Confirm CI is green on the `rX.Y` PR and merge it.
2. Draft and publish the GitHub release targeting **`rX.Y`**:
   - **Tag:** `vX.Y.Z`
   - **Title:** `Keras X.Y.Z`
   - **Set as a pre-release:** unchecked
   - **Set as the latest release:** checked **only** if `rX.Y` is the newest
     minor release series (leave unchecked when patching an older series such as
     `r3.12` after `3.16` is out).
   - For a coordinated patch, publish `keras` and the updated backend(s)
     back-to-back.
3. Verify the `Publish to PyPI` workflow succeeds and test installing the new
   version in a fresh environment.

---

## Nightly releases

Nightly packages are built from `master` (`keras-nightly`) and `main`
(`keras-openvino-nightly`, `keras-mlx-nightly`, `keras-onnxruntime-nightly`) by
each repo's `.github/workflows/nightly.yml` using `python pip_build.py --nightly`:

- `keras` builds `keras-nightly` with version `X.Y.0.devYYYYMMDDHH`.
- `keras-openvino`, `keras-mlx`, and `keras-onnxruntime` build
  `keras-<backend>-nightly` with version `X.Y.0.devYYYYMMDDHHMM` and
  automatically rewrite their `keras~=...` dependency to `keras-nightly~=...`.

No manual version bumps are needed for nightlies beyond keeping `master`/`main`
on `X.(Y+1).0.dev0`.

---

## Pre-publish checklist

- [ ] Target branch is `rX.Y` (never `master` / `main`).
- [ ] The version file (`keras/src/version.py` or `<pkg>/__init__.py`) matches
      the release tag (without the leading `v`).
- [ ] `pyproject.toml` extras/dependencies match the version matrix above:
      `~=X.Y.0.dev0` for `vX.Y.0.dev0`, `~=X.Y.0` for `vX.Y.0` and standalone
      patches, `~=X.Y.Z` only for coordinated patches.
- [ ] CI is green on the merged `rX.Y` PR(s) in every repo being published.
- [ ] "Set as a pre-release" and "Set as the latest release" checkboxes match
      the release type.
- [ ] For minor releases, `master`/`main` is bumped to `X.(Y+1).0.dev0` in both
      the version file and `pyproject.toml` immediately after publishing.
