FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git tar xz-utils python3.12 python3.12-venv \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && python3.12 -m venv /opt/agx-ci-venv \
    && /opt/agx-ci-venv/bin/pip install --no-cache-dir pytest pytest-timeout \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/agx-ci-venv/bin:${PATH}"
WORKDIR /work
ENTRYPOINT ["/opt/agx-ci-venv/bin/python"]
