#!/usr/bin/env bash
# run_hybrid.sh — roda o exp-27 (deteccao hibrida) em paralelo, UM stream por GPU.
#
#   ./experiments/run_hybrid.sh smoke 4        # smoke test, 4 GPUs
#   ./experiments/run_hybrid.sh pilot 8        # pilot enxuto, 8 GPUs
#   ./experiments/run_hybrid.sh "airbnb-3-1 yelp-1-2" 2
#
# Cada combo e um processo proprio, preso a uma GPU por CUDA_VISIBLE_DEVICES, e
# escreve so em experiment27_hybrid/<combo>/ + summary_<combo>.csv. Zero conflito.
# RESUMIVEL: per_window ja existente e pulado, entao pode re-rodar a vontade.
set -uo pipefail
cd "$(dirname "$0")/.."

PRESET="${1:-smoke}"
NGPU="${2:-1}"
RESULTS_DIR="${EXP27_RESULTS_DIR:-experiment27_hybrid}"
LOGDIR="$RESULTS_DIR/logs"
mkdir -p "$LOGDIR"

# ── presets ───────────────────────────────────────────────────────────────────
# smoke: 4 streams onde o hibrido TEM de aparecer se a ideia presta.
#   airbnb-3-1 = o pior stream do consolidado (-37.9 vs benchmark)
#   airbnb-1-1 = class swap tipico      yelp-1-1 = class swap onde ja vamos bem
#   yelp-1-2   = class shift (o regime mais fraco, -19.9)
# Inclui o braco de controle (signal) para a comparacao ser auto-contida.
SMOKE_COMBOS="airbnb-3-1 airbnb-1-1 yelp-1-1 yelp-1-2"
SMOKE_ARMS="signal,hyb05,hyb10"
SMOKE_SEEDS="0"

# pilot: class swap + class shift no airbnb e no yelp binario (onde perdemos).
# COM braco de controle: o smoke mostrou que os runs do exp-23/26 NAO sao
# reaproveitaveis (o fine-tuning LoRA na GPU nao e bit-reproduzivel, e ao longo
# de ~130 adaptacoes as trajetorias divergem). Controle e hibrido tem de rodar no
# mesmo processo pra comparacao ser pareada.
PILOT_COMBOS=""
for s in 1 2 3 4 5; do PILOT_COMBOS="$PILOT_COMBOS airbnb-$s-1 airbnb-$s-2"; done
for s in 1 2 3 4 5; do PILOT_COMBOS="$PILOT_COMBOS yelp-$s-1 yelp-$s-2"; done
PILOT_ARMS="signal,hyb05,hyb10"
PILOT_SEEDS="0,1,2"

case "$PRESET" in
  smoke) COMBOS="$SMOKE_COMBOS"; ARMS="$SMOKE_ARMS"; SEEDS="$SMOKE_SEEDS" ;;
  pilot) COMBOS="$PILOT_COMBOS"; ARMS="$PILOT_ARMS"; SEEDS="$PILOT_SEEDS" ;;
  *)     COMBOS="$PRESET"
         ARMS="${EXP27_ARMS:-hyb05,hyb10}"
         SEEDS="${EXP27_SEEDS:-0,1,2}" ;;
esac

read -r -a COMBO_ARR <<< "$(echo "$COMBOS" | xargs)"
N_COMBOS=${#COMBO_ARR[@]}
N_ARMS=$(($(echo "$ARMS"  | tr ',' ' ' | wc -w)))
N_SEEDS=$(($(echo "$SEEDS" | tr ',' ' ' | wc -w)))

echo "exp-27 hibrido | preset=$PRESET"
echo "  streams=$N_COMBOS  bracos=$ARMS  seeds=$SEEDS  -> $((N_COMBOS*N_ARMS*N_SEEDS)) runs"
echo "  GPUs=$NGPU  saida=$RESULTS_DIR/  logs=$LOGDIR/"
echo

# ── fila: no maximo NGPU processos, um por GPU ────────────────────────────────
declare -a PIDS=(); declare -a NAMES=()
i=0; fail=0
for combo in "${COMBO_ARR[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$NGPU" ]; do wait -n 2>/dev/null || true; done
  gpu=$(( i % NGPU ))
  log="$LOGDIR/${combo}.log"
  echo "[launch] $combo -> GPU $gpu  (log: $log)"
  CUDA_VISIBLE_DEVICES="$gpu" COMBO="$combo" \
    EXP27_ARMS="$ARMS" EXP27_SEEDS="$SEEDS" EXP27_RESULTS_DIR="$RESULTS_DIR" \
    python experiments/27-hybrid-exp.py > "$log" 2>&1 &
  PIDS+=($!); NAMES+=("$combo")
  i=$((i+1))
done

for idx in "${!PIDS[@]}"; do
  if wait "${PIDS[$idx]}"; then
    echo "[ok]   ${NAMES[$idx]}"
  else
    echo "[FAIL] ${NAMES[$idx]}  -> ver $LOGDIR/${NAMES[$idx]}.log"
    fail=$((fail+1))
  fi
done

echo
if [ "$fail" -gt 0 ]; then
  echo "$fail de $N_COMBOS streams falharam."
  exit 1
fi
echo "todos os $N_COMBOS streams terminaram. Summaries: $RESULTS_DIR/summary_*.csv"
