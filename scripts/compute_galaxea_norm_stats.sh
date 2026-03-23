#! /usr/bin/bash
# This script computes normalization statistics for Galaxea Open-World datasets using nora-1.5/utils/compute_norm_stats.py.
#
# Usage:
#    ./compute_agibot_world_norm_stats.sh [--batch-size N] <lerobot_dataset_path1> [<lerobot_dataset_path2> ...]
#
# Example:
#    ./compute_agibot_world_norm_stats.sh --batch-size 32 /path/to/task_* 
# 


BATCH_SIZE=32
while [[ $# -gt 0 ]]; do
  case $1 in
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    *)
      break
      ;;
  esac
done

python nora-1.5/utils/compute_norm_stats.py \
    --is-local \
    --chunk-size 25 \
    --resample-chunk-size 50 \
    --batch-size "$BATCH_SIZE" \
    --action-keys '["action.left_arm", "action.right_arm"]' \
    --delta-state-keys '{"action.left_arm": "observation.state.left_arm", "action.right_arm": "observation.state.right_arm"}' \
    "$@"
