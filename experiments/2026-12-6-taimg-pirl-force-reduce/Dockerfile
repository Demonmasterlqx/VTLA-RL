FROM ccr.ccs.tencentyun.com/vtla/vtla:0.11.0
COPY workspace/ /root/VTLA-RL/
COPY source_manifest.json source_revisions.json removed_sources.json /opt/vtla/
RUN /root/VTLA-RL/RLinf/.venv/bin/python -c "import json,pathlib; root=pathlib.Path('/root/VTLA-RL'); [(root/p).unlink(missing_ok=True) for p in json.load(open('/opt/vtla/removed_sources.json'))]" \
    && cp -a /root/VTLA-RL/T2-VLA/src/openpi/models_pytorch/transformers_replace/. /root/VTLA-RL/RLinf/.venv/lib/python3.11/site-packages/transformers/ \
    && cp -a /root/VTLA-RL/T2-VLA/src/openpi/models_pytorch/transformers_replace/. /root/VTLA-RL/T2-VLA/.venv/lib/python3.11/site-packages/transformers/ \
    && mkdir -p /isaac-sim/kit/data/Kit/Isaac-Sim/5.1/pip3-envs/default \
    && printf '%s\n' '0.11.2' > /opt/vtla/version
LABEL org.vtla.experiment="2026-12-6-taimg-pirl-force-reduce" org.vtla.base="0.11.0" org.vtla.version="0.11.2" org.opencontainers.image.version="0.11.2"
