#!/usr/bin/env bash
# submit_yelp_kd3.sh — exp-28 (yelp com k_drift=3) como JOB ARRAY + agregacao
# encadeada por --dependency=afterok.
#
#   ./submit_yelp_kd3.sh                 # config manchete, 8 tarefas por vez
#   ./submit_yelp_kd3.sh headline 12     # mesma coisa, 12 em paralelo
#   ./submit_yelp_kd3.sh full 8          # grade completa de 16 configs (CARO)
#
# Submete 1 array de 28 tarefas (uma por stream), limitado a N simultaneas pelo
# sufixo %N do --array. Depois submete a consolidacao com dependencia no array
# inteiro: ela so roda se TODAS as tarefas terminarem com sucesso.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

PRESET="${1:-headline}"
MAXPAR="${2:-8}"
NCOMBOS=28
SEEDS="${EXP28_SEEDS:-0+1+2+3+4}"

case "$PRESET" in
  headline) FULL=0; NCFG=1  ;;   # Jina-v2 / convex_hull / JSD / W100
  full)     FULL=1; NCFG=16 ;;   # 2 encoders x 2 selections x 2 metrics x 2 windows
  *) echo "preset invalido: $PRESET (use headline ou full)"; exit 1 ;;
esac

NSEEDS=$(echo "$SEEDS" | tr '+,' '  ' | wc -w)
TOTAL=$(( NCOMBOS * NCFG * NSEEDS ))
echo "exp-28 yelp kd3 | preset=$PRESET"
echo "  $NCOMBOS streams x $NCFG configs x $NSEEDS seeds = $TOTAL runs"
echo "  array de $NCOMBOS tarefas, no maximo $MAXPAR simultaneas"
echo "  estimativa: ~$(( TOTAL * 16 / 60 ))h de GPU no total"
echo

# ── 1) array dos experimentos (paralelo, limitado a %MAXPAR) ─────────────────
ARRAY_ID=$(sbatch --parsable \
  --array=0-$((NCOMBOS-1))%${MAXPAR} \
  --export=ALL,EXP28_SEEDS="$SEEDS",EXP28_FULL_GRID="$FULL" \
  job_yelp_kd3.sh)
echo "[1/2] array submetido: job $ARRAY_ID (tarefas 0-$((NCOMBOS-1)))"

# ── 2) agregacao, so depois que TODAS as tarefas terminarem OK ───────────────
if [ "$FULL" = "1" ]; then
  AGG_ENC="modernbert+jina-v2"; AGG_W="100+200"
  AGG_SEL="convex_hull+convex_hull_per_class"; AGG_MET="mmd+jsd"
else
  AGG_ENC="jina-v2"; AGG_W="100"; AGG_SEL="convex_hull"; AGG_MET="jsd"
fi
# tudo com '+': --export do SLURM quebra em virgula e se perde com espacos
AGG_SEEDS=$(echo "$SEEDS" | tr ',' '+')

AGG_ID=$(sbatch --parsable \
  --dependency=afterok:"$ARRAY_ID" \
  --export=ALL,EXP28_AGG_ENCODERS="$AGG_ENC",EXP28_AGG_WINDOWS="$AGG_W",EXP28_AGG_SELECTIONS="$AGG_SEL",EXP28_AGG_METRICS="$AGG_MET",EXP28_AGG_SEEDS="$AGG_SEEDS" \
  job_yelp_kd3_agg.sh)
echo "[2/2] agregacao submetida: job $AGG_ID (afterok:$ARRAY_ID)"
echo
echo "acompanhe:  squeue -u \$USER"
echo "logs:       tail -f logs/yelp-kd3_${ARRAY_ID}_*.out"
echo
echo "a agregacao SO roda se as 28 tarefas terminarem OK. Se alguma falhar ela"
echo "fica em DependencyNeverSatisfied: corrija, re-submeta o array (ele pula o"
echo "que ja terminou) e rode 'sbatch job_yelp_kd3_agg.sh' na mao."
