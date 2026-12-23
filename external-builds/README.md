# external-builds

The projects rocm-aic compiles from source, built the way TheRock builds its
external projects: a Python script per project, run inside a pinned build
image, producing wheels and tarballs that CI stores and the release publishes.

| File | What it is |
|---|---|
| `aic_projects.py` | The registry: per project its args, the repo files it reads, its deps and outputs |
| `projects/<module>.py` | One project's `checkout(ctx)` and `build(ctx)` |
| `aic_build_utils.py` | `BuildContext` and the helpers every module builds with |
| `aic_repos.py` | `checkout`: clone at the pinned refs and apply `patches/` |
| `build_prod_wheels.py` | `build`, `checkout` and `fingerprints` |
| `aic_fingerprint.py` | The fingerprint of each project's inputs |
| `check_artifact_set.py` | Checks a finished set: each output once, nothing stray, wheels built for the arch list |
| `compare_wheel_sets.py` | Compares two wheel sets member by member |
| `PORTED_FROM.json` | The Dockerfile stage each module was ported from (see "Porting rule") |

## Projects

| Project | Ported from | Job | Deps | Outputs |
|---|---|---|---|---|
| `triton` | `docker/base/Dockerfile` `build_triton` | triton | | `triton-*.whl` |
| `torch` | `docker/base/Dockerfile` `build_pytorch`, `build_torchvision` | torch | | `torch-*.whl`, `torchvision-*.whl` |
| `ucx` | `docker/base/Dockerfile` `build_nixl` | nixl | | `aic-ucx.tar.gz` |
| `nixl` | `docker/base/Dockerfile` `build_nixl` | nixl | ucx | `nixl*rocm*.whl`, `aic-nixl.tar.gz` |
| `amdhip64` | `docker/base/Dockerfile` `build_clr_patch` | amdhip64 | | `aic-amdhip64.tar.gz` |
| `vllm` | `docker/vllm/Dockerfile` `build_vllm` | vllm | triton, torch, nixl | `vllm-*.whl`, `amd_aiter-*.whl`, `llm_emu-*.whl`, `aic-vllm-extras.tar.gz`; `flash_attn-*.whl` for gfx9 arch lists |
| `lmcache` | `docker/lmcache/Dockerfile` `build_lmcache_wheel` | lmcache | torch | `lmcache-*.whl` |
| `emulate` | `docker/wheels-emulate/Dockerfile` `build` | emulate | | `vllm-*.whl` (`+empty`), `llm_emu-*.whl`, `aic-vllm-extras.tar.gz` |
| `emulate_image` | as `emulate`, on the emulate image's interpreter | emulate_image | | as `emulate` |

A variant is one artifact set: `rocm` is the first seven, `emulate` and
`emulate_image` are one project each. Projects that share a job build in one
container, in registry order. CI runs the jobs without deps first and the
others after them, each in a fresh pod.

The build image is pinned by digest in `docker/docker-bake.hcl`:
`AIC_BUILD_IMAGE` for `rocm` (built from `docker/build-image/`),
`AIC_EMULATE_WHEELS_IMAGE` and `AIC_EMULATE_PYTHON_IMAGE` for the emulate
variants. A system package a build needs goes into
`docker/build-image/install_build_deps.sh`; the scripts never install system
packages (`tests/no_apt_test.py`).

## Building a project locally

Docker and the build image are all you need. Every build reads its args from a
manifest, which `write_build_manifest.py` renders from `docker/docker-bake.hcl`:

```bash
REPO=$PWD OUT=/tmp/aic-local PROJECTS=ucx,nixl
mkdir -p "$OUT"
python3 build_tools/write_build_manifest.py --variant rocm --rocm-arch gfx950 \
  --build-image aic-build:local --allow-unpinned --output "$OUT/build_manifest.json"
docker run --rm -v "$REPO":/src:ro -v "$OUT":/aic -w /src aic-build:local bash -c "
  python3 external-builds/aic_repos.py checkout --manifest /aic/build_manifest.json \
    --projects $PROJECTS --checkout-dir /aic/src &&
  python3 external-builds/build_prod_wheels.py build --manifest /aic/build_manifest.json \
    --projects $PROJECTS --checkout-dir /aic/src --deps-dir /aic/out --output-dir /aic/out &&
  python3 external-builds/check_artifact_set.py /aic/out \
    --manifest /aic/build_manifest.json --projects $PROJECTS"
```

`aic-build:local` is `docker buildx bake -f docker/docker-bake.hcl build-image`;
leave out `--build-image` and `--allow-unpinned` to use the pinned image
instead. A project's deps must already be in `--deps-dir`: build them in the
same run (`--projects ucx,nixl`) or copy their outputs in. For the emulate
variant use `--variant emulate`, no `--rocm-arch` or `--build-image`, and the
image the manifest names in `build_images.emulate`. Outputs are owned by root.

## How CI decides what to build

`.github/workflows/rocm-aic-build-linux-wheels.yml` fingerprints every project
in the variant. The fingerprint covers the build image digest, the args the
project declares, every repo file its `context` names, the build scripts and
its deps' fingerprints, but not `BUILD_JOBS` or the commit. A project whose
fingerprint is already in the artifact store (`ghcr.io/rocm/rocm-aic/aic-artifacts`)
is fetched instead of built. A PR run reads its own namespace and `main`'s and
writes its own; only a run that builds `main`'s own commit writes `main`. The
`artifact_reuse: off` input rebuilds everything.

So a change rebuilds exactly the projects whose declared inputs it touches. A
file a build reads but its registry entry does not declare would make reuse
wrong; `ctx.context_file()` and `ctx.arg()` refuse undeclared inputs so that
cannot happen silently.

## Changing a project

- **A new pin.** Add the variable to `docker/docker-bake.hcl` and its target,
  list it in the project's `args`, and read it with `ctx.arg()`.
- **A new patch directory or file.** Add its glob to the project's `context`
  and read it with `ctx.context_glob()` or `ctx.context_file()`.
- **A build-script bug that changed outputs without changing any input.**
  Bump `FINGERPRINT_VERSION` in `aic_fingerprint.py`.

## Porting rule

Until the Dockerfiles stop compiling, each compile stage exists twice: in its
Dockerfile and in the module ported from it. `tests/ported_from_test.py` fails
when a stage in `PORTED_FROM.json` changes. Port the change to the listed
module, then set the stage's `sha256` to the value the failure prints.

## Tests

```bash
python3 -m unittest discover -s external-builds/tests -p '*_test.py'
```
