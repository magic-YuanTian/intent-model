#!/bin/bash
# Round 1 of the model variants (base encoder, read task only, dev sets).
#   lane H (GPU $1, full batches): the runs that need more memory or cannot be chunked
#   lanes M1 (GPU $1) and M2 (GPU $2): light runs with JOINT_MICRO=8 (the same update in chunks of 8, about 2.6 GB)
# A run that dies with out-of-memory (the GPUs are shared) is tried again, up to 6 times.
cd "$(dirname "$0")"; G=${1:-5}; G2=${2:-4}
r() { g=$1; t=$2; shift 2
      for k in 1 2 3 4 5 6; do
        ./run_variant.sh $t $g "$@" > .cache/var_$t.log 2>&1 && break
        grep -q OutOfMemory .cache/var_$t.log || { echo "FAILED $t"; break; }
        echo "out of memory $t, try $k"; sleep 300
      done; echo "finished $t $(date +%H:%M)"; }
( r $G VHINT READ_CTX=hint; r $G VSCH READ_CTX=sch READ_LEN=192; r $G VSH READ_CTX=sch+hint READ_LEN=192
  r $G VBI JOINT_ARCH=bi; r $G VLATE JOINT_ARCH=late; r $G VRD JOINT_RDROP=1; r $G VFGM JOINT_FGM=1 ) &
( r $G RBs JOINT_MICRO=8 JOINT_TORCH_SEED=11; r $G VLS JOINT_MICRO=8 JOINT_LOSS=ls; r $G VFOC JOINT_MICRO=8 JOINT_LOSS=focal; r $G VBIN JOINT_MICRO=8 JOINT_LOSS=binary ) &
( r $G2 VLLRD JOINT_MICRO=8 JOINT_LLRD=0.9; r $G2 VMEAN JOINT_MICRO=8 JOINT_POOL=mean
  r $G2 VNLI JOINT_MICRO=8 JOINT_MODEL=MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli; r $G2 VMB JOINT_MICRO=8 JOINT_MODEL=answerdotai/ModernBERT-base ) &
wait
echo ROUND1 DONE
