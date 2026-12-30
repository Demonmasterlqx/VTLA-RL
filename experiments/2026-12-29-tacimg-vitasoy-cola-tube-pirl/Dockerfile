ARG BASE_IMAGE=ccr.ccs.tencentyun.com/vtla/vtla:0.12.0
FROM ${BASE_IMAGE}

COPY workspace/ /root/VTLA-RL/
COPY source_manifest.json /opt/vtla/source-manifest.json

RUN rm -rf /root/VTLA-RL/Tabero_X/benchmarks/datasets/realworld/config/gentle_grasp_0.5_griper_pos_random_delta_adaptive_stage_1_3_+-1cm/stage3 \
    && mkdir -p /isaac-sim/kit/data/Kit/Isaac-Sim/5.1/pip3-envs/default /opt/vtla \
    && printf '%s\n' '0.12.1' > /opt/vtla/version

LABEL org.vtla.experiment="2026-12-29-tacimg-vitasoy-cola-tube-pirl" \
      org.vtla.base="0.12.0" \
      org.vtla.version="0.12.1" \
      org.opencontainers.image.version="0.12.1" \
      org.opencontainers.image.base.name="ccr.ccs.tencentyun.com/vtla/vtla:0.12.0"
