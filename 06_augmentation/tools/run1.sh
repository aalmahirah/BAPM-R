#!/bin/bash
# run1.sh DATASET_DIR SCRIPT TAG SEED
D=$1; S=$2; T=$3; SEED=$4
R=$D/runs/$T/seed_$SEED; mkdir -p $R
for f in $D/*prepared*.csv; do ln -sf $f $R/; done
cd $R && AUG_LEVELS=${AUG_LEVELS:-Mild,Moderate,Severe} RUN_DIR=$R SEED=$SEED ${PY:-python3} -I $D/$S > log.txt 2>&1; echo "$T $SEED exit=$?"
