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
  top5)     FULL=0; NCFG=5  ;;   # as 5 melhores configs (ver abaixo)
  full)     FULL=1; NCFG=16 ;;   # 2 encoders x 2 selections x 2 metrics x 2 windows
  *) echo "preset invalido: $PRESET (use headline, top5 ou full)"; exit 1 ;;
esac

NSEEDS=$(echo "$SEEDS" | tr '+,' '  ' | wc -w)
TOTAL=$(( NCOMBOS * NCFG * NSEEDS ))
# o script pula per_window ja existente, entao a estimativa desconta o que esta
# pronto: sem isso o preset full anuncia 600h quando faltam 358h
RES="${EXP28_RESULTS_DIR:-experiment28_yelp_kd3}"
DONE=$(find "$RES" -path "*/per_window/*rolling_kd3*.csv" 2>/dev/null | wc -l | tr -d ' ')
[ "$DONE" -gt "$TOTAL" ] && DONE=$TOTAL
LEFT=$(( TOTAL - DONE ))
echo "exp-28 yelp kd3 | preset=$PRESET"
echo "  $NCOMBOS streams x $NCFG configs x $NSEEDS seeds = $TOTAL runs"
echo "  ja em disco: $DONE   a rodar: $LEFT"
echo "  array de $NCOMBOS tarefas, no maximo $MAXPAR simultaneas"
echo "  estimativa: ~$(( LEFT * 16 / 60 ))h de GPU, ~$(( LEFT * 16 / 60 / MAXPAR ))h de relogio"
echo

# ── 1) array(s) dos experimentos (paralelo, limitado a %MAXPAR) ──────────────
# O preset top5 cobre as 5 melhores configuracoes sem pagar a grade de 16. Elas
# nao formam um produto cartesiano limpo, entao vai em dois arrays:
#   A: Jina x {global, per-class} x {MMD, JSD} x W100   -> 4 configs
#   B: Jina x per-class x JSD x W200                    -> 1 config
# A J/gl/JSD/W100 ja foi rodada pelo preset headline e e pulada automaticamente.
# As 5 sao o top-5 medido em k=5; o ranking e identico entre k=3 e k=5 no airbnb
# e nos 44 streams, entao o risco de uma config de fora entrar e baixo. Declarar
# isso na legenda da tabela.
if [ "$PRESET" = "top5" ]; then
  A_ID=$(sbatch --parsable --array=0-$((NCOMBOS-1))%${MAXPAR} \
    --export=ALL,EXP28_SEEDS="$SEEDS",EXP28_FULL_GRID=0,EXP28_WINDOWS=100,EXP28_SELECTION=convex_hull+convex_hull_per_class,EXP28_METRICS=mmd+jsd \
    job_yelp_kd3.sh)
  B_ID=$(sbatch --parsable --array=0-$((NCOMBOS-1))%${MAXPAR} \
    --export=ALL,EXP28_SEEDS="$SEEDS",EXP28_FULL_GRID=0,EXP28_WINDOWS=200,EXP28_SELECTION=convex_hull_per_class,EXP28_METRICS=jsd \
    job_yelp_kd3.sh)
  ARRAY_ID="$A_ID"
  DEP="afterok:$A_ID:$B_ID"
  echo "[1/2] arrays submetidos: $A_ID (W100, 4 configs) e $B_ID (W200, 1 config)"
else
  ARRAY_ID=$(sbatch --parsable \
    --array=0-$((NCOMBOS-1))%${MAXPAR} \
    --export=ALL,EXP28_SEEDS="$SEEDS",EXP28_FULL_GRID="$FULL" \
    job_yelp_kd3.sh)
  DEP="afterok:$ARRAY_ID"
  echo "[1/2] array submetido: job $ARRAY_ID (tarefas 0-$((NCOMBOS-1)))"
fi

# ── 2) agregacao, so depois que TODAS as tarefas terminarem OK ───────────────
if [ "$FULL" = "1" ]; then
  AGG_ENC="modernbert+jina-v2"; AGG_W="100+200"
  AGG_SEL="convex_hull+convex_hull_per_class"; AGG_MET="mmd+jsd"
elif [ "$PRESET" = "top5" ]; then
  AGG_ENC="jina-v2"; AGG_W="100+200"
  AGG_SEL="convex_hull+convex_hull_per_class"; AGG_MET="mmd+jsd"
else
  AGG_ENC="jina-v2"; AGG_W="100"; AGG_SEL="convex_hull"; AGG_MET="jsd"
fi
# tudo com '+': --export do SLURM quebra em virgula e se perde com espacos
AGG_SEEDS=$(echo "$SEEDS" | tr ',' '+')

AGG_ID=$(sbatch --parsable \
  --dependency="$DEP" \
  --export=ALL,EXP28_AGG_ENCODERS="$AGG_ENC",EXP28_AGG_WINDOWS="$AGG_W",EXP28_AGG_SELECTIONS="$AGG_SEL",EXP28_AGG_METRICS="$AGG_MET",EXP28_AGG_SEEDS="$AGG_SEEDS" \
  job_yelp_kd3_agg.sh)
echo "[2/2] agregacao submetida: job $AGG_ID (dependency=$DEP)"
echo
echo "acompanhe:  squeue -u \$USER"
echo "logs:       tail -f logs/yelp-kd3_${ARRAY_ID}_*.out"
echo
echo "a agregacao SO roda se as 28 tarefas terminarem OK. Se alguma falhar ela"
echo "fica em DependencyNeverSatisfied: corrija, re-submeta o array (ele pula o"
echo "que ja terminou) e rode 'sbatch job_yelp_kd3_agg.sh' na mao."
