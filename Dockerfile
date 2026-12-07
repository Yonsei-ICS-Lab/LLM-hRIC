# syntax=docker/dockerfile:1.6
# LLM-hRIC on OAI/FlexRIC: gNB + 5 nrUEs (RFsimulator), FlexRIC near-RT RIC and xApps,
# LLM rApp (Gemma 4 E2B, 4-bit), TD3-style near-RT controller and asynchronous learner.
# The OAI 5GC runs as sibling containers (docker-compose.yml).
#
# Build:  ./llm-hric.sh build   (or: docker build -t llm-hric:1.0 .)
ARG UBUNTU_IMAGE=ubuntu:22.04

###############################################################################
# build: OAI (gNB, nrUE, E2 agent) and FlexRIC (nearRT-RIC, SMs, C and Python xApps)
###############################################################################
FROM ${UBUNTU_IMAGE} AS build
ARG OAI_MARCH=haswell
ARG BUILD_JOBS=8
ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC CC=gcc-10 CXX=g++-10
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates git sudo lsb-release software-properties-common \
      build-essential gcc-10 g++-10 python3 python3-dev \
      libsqlite3-dev libpcre2-dev bison flex autoconf automake libtool \
    && rm -rf /var/lib/apt/lists/*

# OAI build dependencies (apt packages + asn1c and SIMDE at the commits pinned by build_helper)
COPY oai/cmake_targets/build_oai /oai/cmake_targets/build_oai
COPY oai/cmake_targets/tools/build_helper /oai/cmake_targets/tools/build_helper
COPY oai/oaienv /oai/oaienv
RUN cd /oai/cmake_targets && ./build_oai -I && rm -rf /var/lib/apt/lists/* /tmp/asn1c

# SWIG 4.1.1 (FlexRIC's Python SDK needs >= 4.1; Ubuntu 22.04 ships 4.0)
COPY oai/openair2/E2AP/flexric/swig /tmp/swig
RUN cd /tmp/swig && ./autogen.sh && ./configure --prefix=/usr/local --without-alllang --with-python3 \
    && make -j${BUILD_JOBS} && make install && cd / && rm -rf /tmp/swig && swig -version | grep 4.1.1

COPY oai /oai
COPY container/patch_sources.py /tmp/patch_sources.py
RUN python3 /tmp/patch_sources.py --oai /oai --part cmake --march ${OAI_MARCH}

# gNB + nrUE with the E2 agent, same service-model versions as the evaluated testbed
RUN cd /oai/cmake_targets && mkdir -p log && ./build_oai --ninja --gNB --nrUE --build-e2 --build-lib telnetsrv \
      --cmake-opt -DE2AP_VERSION=E2AP_V2 --cmake-opt -DKPM_VERSION=KPM_V2_03 \
      --cmake-opt -DAVX512=OFF --cmake-opt -DAVX2=ON --cmake-opt -DGFNI=OFF \
    || (find /oai/cmake_targets/log -type f -exec tail -n 120 {} +; exit 1)

# FlexRIC: nearRT-RIC, service models (installed to /usr/local/lib/flexric), C xApps, Python SDK
RUN mkdir -p /oai/openair2/E2AP/flexric/build && cd /oai/openair2/E2AP/flexric/build \
    && cmake -GNinja -DCMAKE_BUILD_TYPE=Debug -DE2AP_VERSION=E2AP_V2 -DKPM_VERSION=KPM_V2_03 \
         -DXAPP_DB=SQLITE3_XAPP -DXAPP_MULTILANGUAGE=ON .. \
    && ninja -j${BUILD_JOBS} && ninja install

# libe42_xapp_shared.so (Python SDK) leaves the NR RRC ASN.1 symbols to be resolved at load time;
# the monitor xApp is started with LD_PRELOAD of this library (run_e2e_rfsim.sh). FlexRIC builds
# it only as a static archive (PIC), so link the shared object from it, as on the testbed host.
RUN cd /oai/openair2/E2AP/flexric/build/examples/xApp/c/monitor/RRC_MESSAGES \
    && gcc-10 -shared -o libasn1_nr_rrc_shared.so -Wl,--whole-archive libasn1_nr_rrc.a -Wl,--no-whole-archive \
    && nm -D --defined-only libasn1_nr_rrc_shared.so | grep -q ' asn_DEF_NR_UL_DCCH_Message$'

# keep only what runs: binaries, shared objects, generated Python SDK, CMakeCache (checked by the launcher)
RUN for d in /oai/cmake_targets/ran_build/build /oai/openair2/E2AP/flexric/build; do \
      find "$d" \( -name '*.o' -o -name '*.a' -o -name '*.d' \) -delete; \
      find "$d" -type d -name CMakeFiles -prune -exec rm -rf {} +; \
    done

###############################################################################
# runtime
###############################################################################
FROM ${UBUNTU_IMAGE} AS runtime
ARG TORCH_CUDA=cu126
ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates sudo procps psmisc iproute2 iptables iputils-ping net-tools iperf3 sqlite3 \
      binutils kmod tini git \
      libconfig9 libsctp1 libssl3 libyaml-cpp0.7 libreadline8 zlib1g libsqlite3-0 libpython3.10 \
      python3 python3-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Python environment of the LLM rApp, controller and learner (versions of the evaluated testbed;
# the CUDA 12.6 build of torch 2.11.0 runs on any NVIDIA driver with CUDA 12 support)
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 \
         --index-url https://download.pytorch.org/whl/${TORCH_CUDA} \
    && /opt/venv/bin/pip install --no-cache-dir \
         transformers==5.12.1 accelerate==1.14.0 bitsandbytes==0.49.2 \
         huggingface-hub==1.20.1 safetensors==0.8.0 tokenizers==0.22.2 \
         numpy==1.26.4 PyYAML==6.0.3 matplotlib==3.10.9 pillow==10.2.0 sentencepiece==0.2.1 \
         jinja2==3.1.6 requests==2.31.0 protobuf==3.20.3

# Docker CLI only: the traffic generator runs iperf3 inside the 5GC ext-dn container (docker exec)
COPY --from=docker:27.5.1-cli /usr/local/bin/docker /usr/local/bin/docker

COPY --from=build /oai /oai
COPY --from=build /usr/local/lib/flexric /usr/local/lib/flexric
COPY --from=build /usr/local/etc/flexric /usr/local/etc/flexric
COPY container/patch_sources.py /tmp/patch_sources.py
RUN python3 /tmp/patch_sources.py --oai /oai --part launcher && rm /tmp/patch_sources.py \
    && ldconfig \
    && missing="$(ldd /oai/cmake_targets/ran_build/build/nr-softmodem \
                      /oai/cmake_targets/ran_build/build/nr-uesoftmodem \
                      /oai/cmake_targets/ran_build/build/*.so \
                      /oai/openair2/E2AP/flexric/build/examples/ric/nearRT-RIC \
                      /oai/openair2/E2AP/flexric/build/examples/xApp/c/rc_slice_ctrl/xapp_rc_slice_ctrl \
                      /oai/openair2/E2AP/flexric/build/examples/xApp/c/monitor/xapp_kpm_moni \
                      /oai/openair2/E2AP/flexric/build/examples/xApp/python3/_xapp_sdk.so \
                      /usr/local/lib/flexric/*.so 2>&1 | grep 'not found' | sort -u)"; \
       if [ -n "$missing" ]; then echo "missing shared libraries:"; echo "$missing"; exit 1; fi

COPY weights /opt/llm-hric/weights
COPY container/llm-hric container/entrypoint.sh /usr/local/bin/
COPY container/hric_tools.py container/download_gemma.py /opt/llm-hric/
RUN chmod +x /usr/local/bin/llm-hric /usr/local/bin/entrypoint.sh \
    && /opt/venv/bin/python -c "import torch, transformers, bitsandbytes, accelerate; print('python env ok', torch.__version__, torch.version.cuda)" \
    && LD_PRELOAD=/oai/openair2/E2AP/flexric/build/examples/xApp/c/monitor/RRC_MESSAGES/libasn1_nr_rrc_shared.so \
       PYTHONPATH=/oai/openair2/E2AP/flexric/build/examples/xApp/python3 /opt/venv/bin/python -c "import xapp_sdk; print('xapp_sdk ok')"

ENV ROOT_DIR=/oai \
    CONDA_BASE=/opt/venv \
    LLM_HRIC_PYTHON=/opt/venv/bin/python \
    PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    USE_SUDO=0 \
    USER=root \
    HOME=/root \
    HF_HOME=/root/.cache/huggingface \
    CORE_MODE=external \
    START_GRAFANA=0 \
    GNB_CONF=/etc/llm-hric/gnb.conf \
    RESULTS_DIR=/results \
    LLM_HRIC_WEIGHTS=/opt/llm-hric/weights/v10-gemma-options-llm_guided_ddpg-seed1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /oai/openair2/E2AP/flexric/examples/xApp/python3/llm_hric
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["sleep", "infinity"]
