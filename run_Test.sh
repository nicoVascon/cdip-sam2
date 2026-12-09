#!/bin/bash
# YOLO + SAM 2 test on the CVC-ClinicDB test set (box prompts from YOLO), one run per rate: Test.py writes the mIoU /
# mDice in <output_dir>/results.json and the figures in <output_dir>.
# Fill the two lists below with the paths of your own models (one entry per rate, in the order of bpp_list):
#   checkpoint_list:    YOLO checkpoints of cdip-detection (compressed-domain YOLO: weights/best.pt of the run,
#                       ProMIC: phase_2/weights/best.pt, baseline: phase_1/weights/best.pt; pixel domain: the YOLO
#                       trained on the decoded images of the rate)
#   SAM2_weights_list:  SAM 2 checkpoints of cdip-segmentation (checkpoints/best_model.pt of the run, ProMIC: phase_2/,
#                       baseline: phase_1/; pixel domain: the SAM 2 trained on the decoded images of the rate)
# mode: "latRep" (compressed domain, JPEG AI latents) or "imgDom" (decoded images).
# Paths can use the CDIP_* variables exported below (e.g. "${CDIP_RESULTS}/Segmentation/SAM2/results/...").

cd "$(dirname "$(readlink -f "$0")")"  # this folder (cdip-sam2): the SAM 2 weights are loaded from ./checkpoints
. ../../venvs/venv_SAM2_py3.8/bin/activate  # venvs/ folder of the cdip root
eval "$(python3 -m cdip_core.paths)"  # exports the CDIP_* folders of cdip_paths.yaml

mode="latRep"
experiment="ProMIC"
bpp_list=("100" "075" "050" "025" "012")
checkpoint_list=()
SAM2_weights_list=()
output_root="${CDIP_RESULTS}/Segmentation/YOLO_SAM2_Results"

if [ ${#checkpoint_list[@]} -ne ${#bpp_list[@]} ] || [ ${#SAM2_weights_list[@]} -ne ${#bpp_list[@]} ]; then
  echo "Set checkpoint_list and SAM2_weights_list in $0 (one path per rate of bpp_list)"
  exit 1
fi

for i in "${!bpp_list[@]}"; do
  bpp="${bpp_list[$i]}"
  output_dir="${output_root}/${mode}_${bpp}bpp_${experiment}"
  echo "Running with bpp=$bpp"
  echo "  checkpoint=${checkpoint_list[$i]}"
  echo "  SAM2_weights=${SAM2_weights_list[$i]}"
  echo "  output_dir=$output_dir"

  # --plot_gt_bbxs also draws the ground-truth boxes in the saved figures (no effect on the metrics)
  python3 Test.py \
    --dataset "CVC-ClinicDB" \
    --checkpoint_add "${checkpoint_list[$i]}" \
    --use_${mode} \
    --bpp "$bpp" \
    --output_dir "$output_dir" \
    --SAM2_weights "${SAM2_weights_list[$i]}" \
    --plot_gt_bbxs
done
