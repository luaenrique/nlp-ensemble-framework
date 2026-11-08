#!/usr/bin/env bash
# check_yelp_kd3.sh: deu erro no exp-28? Roda na VM, nao precisa de GPU.
#
#   ./check_yelp_kd3.sh            # preset top5 (5 configs)
#   ./check_yelp_kd3.sh headline   # 1 config
#   ./check_yelp_kd3.sh full       # 16 configs
set -uo pipefail
cd "$(dirname "$0")"

PRESET="${1:-top5}"
case "$PRESET" in
  headline) NCFG=1 ;;
  top5)     NCFG=5 ;;
  full)     NCFG=16 ;;
  *) echo "preset invalido: $PRESET"; exit 1 ;;
esac
RES="${EXP28_RESULTS_DIR:-experiment28_yelp_kd3}"
NSEEDS=5
EXPECTED=$((28 * NCFG * NSEEDS))

echo "=============================================================="
echo " exp-28 yelp kd3 | preset=$PRESET | esperado: $EXPECTED runs"
echo "=============================================================="

# ── 1) o que ainda esta na fila ──────────────────────────────────────────────
echo
echo "--- 1. fila ---"
if command -v squeue >/dev/null 2>&1; then
  n=$(squeue -u "$USER" -h -o "%j" 2>/dev/null | grep -c "yelp-kd3" || true)
  if [ "$n" -eq 0 ]; then
    echo "  nada na fila (terminou ou nunca foi submetido)"
  else
    squeue -u "$USER" -o "%.14i %.14j %.2t %.10M %R" | grep -E "JOBID|yelp-kd3"
  fi
else
  echo "  squeue indisponivel"
fi

# ── 2) codigos de saida ──────────────────────────────────────────────────────
echo
echo "--- 2. tarefas que falharam (sacct, ultimos 3 dias) ---"
if command -v sacct >/dev/null 2>&1; then
  bad=$(sacct -u "$USER" -S "$(date -d '3 days ago' +%F 2>/dev/null || date -v-3d +%F)" \
        --name=yelp-kd3,yelp-kd3-agg -X -n -P -o JobID,State,ExitCode 2>/dev/null \
        | grep -Ev "COMPLETED|RUNNING|PENDING" || true)
  total=$(sacct -u "$USER" -S "$(date -d '3 days ago' +%F 2>/dev/null || date -v-3d +%F)" \
          --name=yelp-kd3 -X -n -P -o JobID 2>/dev/null | wc -l | tr -d ' ')
  echo "  tarefas yelp-kd3 registradas nos ultimos 3 dias: $total"
  if [ "$total" -eq 0 ]; then
    echo "  -> NENHUMA rodou. O submit nao chegou a enfileirar nada."
  fi
  if [ -z "$bad" ]; then
    echo "  nenhuma falha registrada"
  else
    echo "$bad" | sed 's/^/  /'
    echo
    echo "  -> veja o .err da tarefa:  ls logs/yelp-kd3_*.err"
  fi
else
  echo "  sacct indisponivel"
fi

# ── 3) erros nos logs ────────────────────────────────────────────────────────
echo
echo "--- 3. tracebacks e OOM nos logs ---"
if ls logs/yelp-kd3_*.err >/dev/null 2>&1; then
  hits=$(grep -lE "Traceback|CUDA out of memory|SystemExit|Killed|srun: error" \
         logs/yelp-kd3_*.err logs/yelp-kd3_*.out 2>/dev/null | sort -u || true)
  if [ -z "$hits" ]; then
    echo "  nenhum"
  else
    for f in $hits; do
      echo "  == $f"
      grep -E "COMBO=|Traceback|Error|error:|CUDA out of memory|Killed" "$f" \
        | tail -5 | sed 's/^/     /'
    done
  fi
else
  echo "  sem logs ainda em logs/"
fi

# ── 4) quanto ja terminou de verdade ─────────────────────────────────────────
echo
echo "--- 4. progresso (arquivos per_window em disco) ---"
done_n=$(find "$RES" -path "*/per_window/*rolling_kd3*.csv" 2>/dev/null | wc -l | tr -d ' ')
echo "  $done_n de $EXPECTED runs  ($((done_n * 100 / EXPECTED))%)"

echo
echo "--- 5. streams incompletos ---"
inc=0
for d in "$RES"/*/; do
  [ -d "$d/per_window" ] || continue
  ds=$(basename "$d")
  n=$(ls "$d/per_window" 2>/dev/null | grep -c "rolling_kd3" || true)
  exp=$((NCFG * NSEEDS))
  if [ "$n" -lt "$exp" ]; then
    printf "  %-12s %2d/%d\n" "$ds" "$n" "$exp"
    inc=$((inc + 1))
  fi
done
[ "$inc" -eq 0 ] && echo "  nenhum, todos completos"

# ── 6) CSV truncado ──────────────────────────────────────────────────────────
echo
echo "--- 6. arquivos truncados ---"
# Compara contra o baseline do PROPRIO stream, nao contra um numero fixo: nem
# todos os streams tem o mesmo comprimento (yelp-4-ss e yelp5-4-ss tem 1994
# janelas porque o arquivo-fonte e ~100 instancias menor, o que nao e erro).
trunc=0
for d in "$RES"/*/; do
  [ -d "$d/per_window" ] || continue
  ref="$d/per_window/jina-v2_baseline_w100_s0.csv"
  [ -f "$ref" ] || continue
  want=$(($(wc -l < "$ref") - 1))
  for f in "$d"/per_window/*rolling_kd3*.csv; do
    [ -f "$f" ] || continue
    n=$(($(wc -l < "$f") - 1))
    if [ "$n" -ne "$want" ]; then
      echo "  $f -> $n linhas (esperado $want)"
      trunc=$((trunc + 1))
    fi
  done
done
[ "$trunc" -eq 0 ] && echo "  nenhum"

# ── 7) agregacao ─────────────────────────────────────────────────────────────
echo
echo "--- 7. consolidacao ---"
if [ -f "$RES/comparison_thesis/summary_thesis.csv" ]; then
  echo "  pronta: $RES/comparison_thesis/summary_thesis.csv"
  echo "  -> rode: python experiments/make_table_all_datasets.py"
else
  echo "  ainda nao rodou."
  echo "  Se a agregacao ficou em DependencyNeverSatisfied, alguma tarefa do array"
  echo "  falhou. Corrija, re-submeta o array (ele pula o que ja terminou) e rode"
  echo "  'sbatch job_yelp_kd3_agg.sh' na mao."
fi
echo
