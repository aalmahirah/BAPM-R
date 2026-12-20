#!/bin/bash
# batch.sh DATASET_DIR  -> runs 20 seeds x methods
D=$1
for SEED in $(seq 0 19); do
  /home/claude/exp/tools/run1.sh $D run_baseline.py baseline $SEED
  /home/claude/exp/tools/run1.sh $D run_bapmr.py bapmr $SEED
  /home/claude/exp/tools/run1.sh $D run_baseline_aug.py baseline_aug $SEED
  AUG_LEVELS=Mild /home/claude/exp/tools/run1.sh $D run_baseline_aug.py baseline_aug_mild $SEED
done
echo BATCH_DONE
