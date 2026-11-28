@echo off
REM Full-val FP32 eval. Set NUSCENES_DATA_ROOT to your nuScenes trainval root.
cd /d %~dp0..\..
python deploy\eval\eval_nuscenes.py ^
  --mode fp32 ^
  --checkpoint ckpt\sparsedrive_stage2.pth ^
  --tag fp32_val ^
  --version v1.0-trainval ^
  --ann-file data\infos\nuscenes_infos_val.pkl ^
  --data-root %NUSCENES_DATA_ROOT% ^
  > _eval_fp32_val.log 2>&1
