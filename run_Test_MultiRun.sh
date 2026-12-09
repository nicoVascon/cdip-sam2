#!/bin/bash

# cd ${CDIP_WORKSPACE}/Segmentation/YOLO_SAM2
cd "$(dirname "$(readlink -f "$0")")"  # this folder (cdip-sam2)
# . ./venv/bin/activate
. ../../venvs/venv_SAM2_py3.8/bin/activate  # venvs/ folder of the cdip root

CUDA_VISIBLE_DEVICES=0 python3 run_Test_MultiRun.py