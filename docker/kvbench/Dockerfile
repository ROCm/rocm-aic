FROM python:3.12-slim

# docker/docker-bake.hcl owns these.  The defaults stay only because compose
# also builds this image (`up --build`) and passes its own; they must equal
# bake's, which tests/test_aic_bake_env.py checks.
ARG KVBENCH_GIT_URL=https://github.com/wvaske/llm-kv-passthrough.git
ARG KVBENCH_REF=4502c29b8276a14ea08a7ab627648d31e687174c
# kvbench's [lmcache] extra is `~=0.5.1`; 0.5.7 removed lmcache.v1.cache_engine.
ARG KVBENCH_LMCACHE_VERSION=0.5.6

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl git \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 "${KVBENCH_GIT_URL}" /tmp/kvbench \
    && git -C /tmp/kvbench fetch --depth 1 origin "${KVBENCH_REF}" \
    && git -C /tmp/kvbench checkout "${KVBENCH_REF}" \
    && python -m pip install '/tmp/kvbench[lmcache]' \
        "lmcache==${KVBENCH_LMCACHE_VERSION}" \
    && rm -rf /tmp/kvbench

EXPOSE 8000

# No default command: compose supplies one (and its own healthcheck) per service.
HEALTHCHECK NONE
