# Reproducibility image for the DGP-v2 worker. Build from the repository root.
FROM mambaorg/micromamba:1.5.8@sha256:475730daef12ff9c0733e70092aeeefdf4c373a584c952dac3f7bdb739601990

USER root
ARG CONCORD_UID=1000
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MAMBA_DOCKERFILE_ACTIVATE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

COPY workflow/cluster/locks/conda-linux-64.lock /tmp/conda-linux-64.lock
RUN micromamba install -y -n base -f /tmp/conda-linux-64.lock && micromamba clean -a -y

ARG SUSIER_REVISION=e6718415e31b2e6d890e1e8870e6606db8bf080e
ARG SUSIER_TARBALL_SHA256=70a3045ba6885e3a904315dc70b6fe0f3451e6826d2237ec7b5bbf772b999af5
RUN curl -fsSL "https://codeload.github.com/stephenslab/susieR/tar.gz/${SUSIER_REVISION}" \
      -o /tmp/susieR.tar.gz && \
    echo "${SUSIER_TARBALL_SHA256}  /tmp/susieR.tar.gz" | sha256sum -c - && \
    R CMD INSTALL /tmp/susieR.tar.gz

WORKDIR /opt/concord
COPY pyproject.toml README.md LICENSE NOTICE /opt/concord/
COPY LICENSES/ /opt/concord/LICENSES/
COPY src/ /opt/concord/src/
COPY workflow/ /opt/concord/workflow/
COPY config/ /opt/concord/config/
RUN python -m pip install --no-deps . && sha256sum -c workflow/cluster/vendor.sha256

ENV PYTHONPATH=/opt/concord:/opt/concord/src
USER ${CONCORD_UID}
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "python", "-m", "workflow.cluster.run_locus"]
