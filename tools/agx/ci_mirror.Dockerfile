FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git tar xz-utils python3.12 python3.12-venv \
    && DEB_ARCH="$(dpkg --print-architecture)" \
    && case "${DEB_ARCH}" in \
         amd64) NODE_ARCH="x64"; NODE_SHA256="69b09dba5c8dcb05c4e4273a4340db1005abeafe3927efda2bc5b249e80437ec" ;; \
         arm64) NODE_ARCH="arm64"; NODE_SHA256="08bfbf538bad0e8cbb0269f0173cca28d705874a67a22f60b57d99dc99e30050" ;; \
         *) echo "Unsupported architecture: ${DEB_ARCH}" >&2; exit 1 ;; \
       esac \
    && NODE_TAR="node-v22.14.0-linux-${NODE_ARCH}.tar.xz" \
    && curl -fsSL "https://nodejs.org/dist/v22.14.0/${NODE_TAR}" -o "/tmp/${NODE_TAR}" \
    && echo "${NODE_SHA256}  /tmp/${NODE_TAR}" | sha256sum -c - \
    && tar -xJf "/tmp/${NODE_TAR}" -C /usr/local --strip-components=1 \
    && rm -f "/tmp/${NODE_TAR}" \
    && python3.12 -m venv /opt/agx-ci-venv \
    && /opt/agx-ci-venv/bin/pip install --no-cache-dir \
         pytest==8.3.5 pytest-timeout==2.3.1 jinja2==3.1.6 regex==2024.11.6 numpy==2.2.3 pillow==11.1.0 \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/agx-ci-venv/bin:${PATH}"
WORKDIR /work
ENTRYPOINT ["/opt/agx-ci-venv/bin/python"]
