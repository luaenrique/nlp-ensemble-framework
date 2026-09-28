#!/usr/bin/env bash
# submit_hybrid.sh — submete um job SLURM por stream do exp-27 (um por GPU).
#
#   ./submit_hybrid.sh smoke      # 4 streams, 3 bracos, 1 seed  (~45 min por job)
#   ./submit_hybrid.sh pilot      # 20 streams, 2 bracos, 3 seeds (~2h por job)
#
# Um job por combo: o escalonador distribui pelas GPUs livres sozinho.
set -euo pipefail
cd "$(dirname "$0")"

PRESET="${1:-smoke}"
case "$PRESET" in
  smoke)
    COMBOS="airbnb-3-1 airbnb-1-1 yelp-1-1 yelp-1-2"
    ARMS="signal,hyb05,hyb10"; SEEDS="0" ;;
  pilot)
    COMBOS=""
    for s in 1 2 3 4 5; do COMBOS="$COMBOS airbnb-$s-1 airbnb-$s-2"; done
    for s in 1 2 3 4 5; do COMBOS="$COMBOS yelp-$s-1 yelp-$s-2"; done
    # controle junto: runs do exp-23/26 nao sao reaproveitaveis (GPU nao e
    # bit-reproduzivel entre execucoes; ver docstring do 27-hybrid-exp.py)
    ARMS="signal,hyb05,hyb10"; SEEDS="0,1,2" ;;
  *)
    COMBOS="$PRESET"; ARMS="${EXP27_ARMS:-hyb05,hyb10}"; SEEDS="${EXP27_SEEDS:-0,1,2}" ;;
esac

n=0
for combo in $COMBOS; do
  # SLURM separa --export por virgula, entao os valores viajam com '+'
  # (o 27-hybrid-exp.py aceita os dois separadores).
  sbatch --job-name="h-$combo" \
         --export=ALL,COMBO="$combo",EXP27_ARMS="${ARMS//,/+}",EXP27_SEEDS="${SEEDS//,/+}" \
         job_hybrid.sh
  n=$((n+1))
done
echo "$n jobs submetidos (preset=$PRESET, bracos=$ARMS, seeds=$SEEDS)"
echo "acompanhe: squeue -u \$USER   |   tail -f experiment27_hybrid/logs/*.log"
