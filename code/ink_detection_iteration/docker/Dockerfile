# The pipeline's environment as an image: scripts/setup.sh, run at build time without a GPU and without models.
# Build from the folder that holds both ink_detection/ and ink_detection_iteration/:
#
#   docker build -f ink_detection_iteration/docker/Dockerfile -t vesuvius-ink-iter .
#   docker run --gpus all -e HF_TOKEN=<read token> -v /big/disk:/workspace vesuvius-ink-iter doctor
#   docker run --gpus all -e HF_TOKEN=<read token> -v /big/disk:/workspace vesuvius-ink-iter download 1218
#   docker run --gpus all -e HF_TOKEN=<read token> -v /big/disk:/workspace vesuvius-ink-iter start 1218
#
# On its first start the container runs setup.sh once more with the GPU (models into /workspace/models, checks).
# data/, iterations/ and runs/ live on the mounted /workspace (docker/entrypoint.sh).
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git pigz jq \
    && rm -rf /var/lib/apt/lists/*
COPY ink_detection/ink_train /opt/vesuvius/ink_detection/ink_train
COPY ink_detection_iteration /opt/vesuvius/ink_detection_iteration
# shell scripts with LF line endings, whatever the host the build context was checked out on
RUN find /opt/vesuvius -name '*.sh' -exec sed -i 's/\r$//' {} +
RUN WORKSPACE=/opt/build bash /opt/vesuvius/ink_detection_iteration/scripts/setup.sh --no-gpu --no-models \
    && rm -rf /opt/build
WORKDIR /opt/vesuvius/ink_detection_iteration
ENTRYPOINT ["bash", "/opt/vesuvius/ink_detection_iteration/docker/entrypoint.sh"]
