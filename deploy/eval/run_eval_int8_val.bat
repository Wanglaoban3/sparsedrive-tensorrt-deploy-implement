@echo off
REM Full-val INT8-QAT eval. Set NUSCENES_DATA_ROOT to your nuScenes trainval root.
cd /d %~dp0..\..
python deploy\eval\eval_nuscenes.py ^
  --mode quant ^
  --checkpoint ckpt\sparsedrive_stage2_qat.pth ^
  --skip-json deploy\artifacts\sparsedrive_ptq_sensitivity.json ^
  --skip-k 28 ^
  --tag int8qat_val ^
  --version v1.0-trainval ^
  --ann-file data\infos\nuscenes_infos_val.pkl ^
  --data-root %NUSCENES_DATA_ROOT% ^
  > _eval_int8_val.log 2>&1
