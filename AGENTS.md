# AGENTS.md

Guidance for AI coding agents and human contributors working in this repository.
For what the project is and how to run it, see [README.md](README.md) and
[docs/QUICK_START.md](docs/QUICK_START.md); for how the containers fit together,
see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Common commands

Run from the repository root. `make help` lists every target.

```bash
make build ROCM_ARCH=gfx950
make up HF_TOKEN=hf_... NVME_DATA=/path/to/nvme VLLM_MODEL=<model>
make down
make venv                            # host-side Python environment (.venv)
make list-vars                       # values make would use on this host
```

Unit tests:

```bash
python3 -m unittest -v tests.test_aic_bake_env tests.test_gen_env_reference tests.test_runtime_defaults
python3 -m unittest discover -s build_tools/github_actions/tests -p '*_test.py'
python3 -m unittest discover -s external-builds/tests -p '*_test.py'
```

## Component versions

- **Pins live in `docker/docker-bake.hcl`.** Change a version there, not in a
  Dockerfile. Any `ARG` the bake file supplies has no default in the Dockerfile.
- **The build image is pinned by digest.** `AIC_BUILD_IMAGE` in the bake file
  names the image the wheel builds compile in. To change the image, edit
  `docker/build-image/` (push to `stage/docker/<name>` to publish a trial
  image); after `main` publishes it, set the pin to the digest the
  `rocm-aic-publish-build-image.yml` run prints.
- **CI compiles in `external-builds/`.** The wheels CI builds and publishes
  come from `external-builds/projects/<name>.py`, ported from the Dockerfiles'
  compile stages. Until the Dockerfiles stop compiling, a change to one of
  those stages must be ported to its module too; `ported_from_test.py` fails
  until it is. See [external-builds/README.md](external-builds/README.md).
- **The README is generated from the pins.** Its badges and stack table are
  rewritten from the bake file by the `readme-versions` pre-commit hook.
- **Patches are numbered and minimal.** Prefer sending fixes upstream; keep
  local patches small and named for what they fix.

## Conventions

- **Install the pre-commit hooks** once with `.venv/bin/pre-commit install`
  (after `make venv`). They run `shellcheck`, `hadolint`, and regenerate the
  README versions and [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).
- **After adding or changing a build or runtime variable**, run `make env-docs`.
- **YAML files end in `.yml`**, except `.pre-commit-config.yaml`, the only
  name pre-commit looks for.
- **Spelling is checked** on Markdown. Add legitimate new terms to `.wordlist.txt`.
- **Commits** follow Conventional Commits: `type(scope): subject`, imperative,
  50 characters or fewer.
- **Do not hard-code cluster details.** Slurm/SPUR usage is described in
  [docs/SLURM_SPUR.md](docs/SLURM_SPUR.md); host names, partitions and paths
  come from variables, not the repository.
