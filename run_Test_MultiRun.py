"""YOLO + SAM 2 test on the CVC-ClinicDB test set (box prompts from YOLO) of the 5 data-loader-seed runs of an
experiment: runs ``Test.py`` once per rate and seed (mean ± std of Table 8 / "FullCD" results).

Fill the two dicts with the paths of your own models, then run ``run_Test_MultiRun.sh`` (from this folder):
- ``SAM2_paths_dict``: experiment -> rate ("100" ... "012") -> seed ("seed_1" ... "seed_5" = data-loader seeds 101 ...
  105) -> SAM 2 checkpoint of cdip-segmentation (``checkpoints/best_model.pt`` of the run; ProMIC: ``phase_2/``,
  baseline: ``phase_1/``);
- ``YOLO_paths_dict``: experiment -> rate -> YOLO checkpoint of cdip-detection that gives the box prompts
  (ProMIC: ``phase_2/weights/best.pt``, baseline: ``phase_1/weights/best.pt``).
Experiments of the paper: "ProMIC (2 Phases)" and "CD_Baseline". Build the paths with ``cdip_paths``, e.g.
``cdip_paths.RESULTS + "/Segmentation/SAM2/results/optuna/<study>/trial_<n>/phase_2/checkpoints/best_model.pt"``.
Each run writes ``results.json`` (mIoU, mDice) in its output folder.
"""
import os
import subprocess
from datetime import datetime
from cdip_core import paths as cdip_paths

# e.g. {"ProMIC (2 Phases)": {"100": {"seed_1": "...", ..., "seed_5": "..."}, ...}, "CD_Baseline": {...}}
SAM2_paths_dict = {}

# e.g. {"ProMIC (2 Phases)": {"100": ".../weights/best.pt", ...}, "CD_Baseline": {...}}
YOLO_paths_dict = {}

exp_name = "ProMIC (2 Phases)"
bpp_list = ["100", "075", "050", "025", "012"]
if exp_name not in SAM2_paths_dict or exp_name not in YOLO_paths_dict:
    raise SystemExit("Fill SAM2_paths_dict and YOLO_paths_dict in run_Test_MultiRun.py for %r" % exp_name)
for bpp in bpp_list:
    exp_SAM2_bpp_paths = SAM2_paths_dict[exp_name][bpp]
    exp_YOLO_bpp_path = YOLO_paths_dict[exp_name][bpp]
    for seed in exp_SAM2_bpp_paths:
        SAM2_path = exp_SAM2_bpp_paths[seed]
        seed = int(seed.split("_")[1]) + 100
        output_dir = (cdip_paths.RESULTS + "/Segmentation/YOLO_SAM2_Results/MultiRun/LatRep_%sbpp_%s_seed%d"
                      % (bpp, exp_name.replace(" ", "_").replace("(", "").replace(")", ""), seed))
        os.makedirs(output_dir, exist_ok=True)
        command = [
            "python3", "Test.py",
            "--dataset", "CVC-ClinicDB",
            "--checkpoint_add", exp_YOLO_bpp_path,
            "--use_latRep",
            "--bpp", bpp,
            "--output_dir", output_dir,
            "--SAM2_weights", SAM2_path,
            "--plot_gt_bbxs",  # also draws the ground-truth boxes in the saved figures (no effect on the metrics)
        ]
        print(f"Running test for bpp: {bpp}, seed: {seed}")
        print("Command:", " ".join(command))
        start_time = datetime.now()
        subprocess.run(command)
        end_time = datetime.now()
        print(f"Completed test for bpp: {bpp}, seed: {seed} in {end_time - start_time}\n")
