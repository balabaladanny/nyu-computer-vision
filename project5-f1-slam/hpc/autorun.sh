#!/bin/bash
# Started by ~/.jupyter/jupyter_server_config.py when a Jupyter session starts (an idle GPU is shut down after 10-20 min).
USER=${USER:-$(id -un)}; cd /scratch/$USER/p5 && nvidia-smi >/dev/null 2>&1 && bash gpu.sh
