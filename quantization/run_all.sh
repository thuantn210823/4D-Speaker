#!/usr/bin/env bash
# Export -> int8 quantization -> evaluation for every model, then one summary table.
#
#   bash run_all.sh                                   # all models, default data
#   MODELS="redimnet2_b3_cnc2_lm campplus_cn_common" bash run_all.sh
#   DATA=/path/manifest.csv RESULTS=/tmp/res bash run_all.sh
#
# Outputs: cache/<model>/onnx/<model>_{fp32,int8_minmax,int8_pct[,int8_pct_conv]}.onnx
#          $RESULTS/<model>.json, $RESULTS/summary.{md,csv}, $RESULTS/<model>.log
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
DATA=${DATA:-../data/Vietnam-Celeb-eval-smoke/manifest.csv}
RESULTS=${RESULTS:-../cache/onnx_benchmark/results}
MODELS=${MODELS:-"campplus_cn_common campplus_cn_en_common campplus_cn_3dspeaker eres2netv2_common \
eres2net_large_3dspeaker redimnet2_b2_vox2_lm redimnet2_b3_cnc2_lm redimnet2_b6_cnc2_lm"}
N_CALIB=${N_CALIB:-3}          # calibration utterances per speaker (left out of the evaluation)
mkdir -p "$RESULTS"

for m in $MODELS; do
  log="$RESULTS/$m.log"
  echo "=== $m (log: $log)"
  # big models need smaller calibration batches on an 8 GB machine
  case $m in
    redimnet2_b6*) CAL="--calib_bs 3 --flush 2" ;;
    *)             CAL="--calib_bs 4 --flush 6" ;;
  esac
  {
    $PY export_onnx.py --model "$m"
    $PY quantize_onnx.py --model "$m" --data "$DATA" --n_calib_per_spk "$N_CALIB" --method minmax $CAL
    $PY quantize_onnx.py --model "$m" --data "$DATA" --n_calib_per_spk "$N_CALIB" --method percentile $CAL
    variants="fp32 int8_minmax int8_pct"
    if [[ $m == redimnet2_* ]]; then   # also: only Conv quantized, attention MatMuls kept fp32
      $PY quantize_onnx.py --model "$m" --data "$DATA" --n_calib_per_spk "$N_CALIB" --method percentile --ops Conv $CAL
      variants="$variants int8_pct_conv"
    fi
    $PY evaluate.py --model "$m" --data "$DATA" --n_calib_per_spk "$N_CALIB" --onnx $variants \
        --out_json "$RESULTS/$m.json"
  } > "$log" 2>&1 || { echo "FAILED: $m (see $log)"; continue; }
  grep -E "^(system|pytorch|onnx_)" "$log" || true
done

$PY summarize.py "$RESULTS"/*.json --out "$RESULTS/summary" > /dev/null
echo "summary: $RESULTS/summary.md"
