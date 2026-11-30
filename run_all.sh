#!/usr/bin/env bash
# Executa o experimento de ponta a ponta.
#
#   ./run_all.sh data     # 01 + 02 + 03 (dados)
#   ./run_all.sh rain     # 04 (geracao A e B)
#   ./run_all.sh train    # 05 (quatro treinos)
#   ./run_all.sh eval     # 06 (avaliacao + bootstrap)
#   ./run_all.sh all      # tudo, em sequencia
#
# Variaveis uteis: PYTHON=python3.11

set -euo pipefail

cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
STAGE="${1:-all}"

# DEVICE=0 ./run_all.sh rain   -> forca a GPU 0 (padrao: deteccao automatica)
device_args() {
  if [ -n "${DEVICE:-}" ]; then
    printf '%s' "--device ${DEVICE}"
  fi
}

run() {
  echo
  echo ">>> $*"
  "$@"
}

case "$STAGE" in
  data)
    run "$PYTHON" scripts/01_count_rain.py
    run "$PYTHON" scripts/02_convert_labels.py --verify-size 20
    run "$PYTHON" scripts/03_build_splits.py
    ;;
  rain)
    run "$PYTHON" scripts/04_generate_rain.py --method A --resume $(device_args)
    run "$PYTHON" scripts/04_generate_rain.py --method B --resume $(device_args)
    ;;
  train)
    for model in baseline methodA methodB upper; do
      run "$PYTHON" scripts/05_train.py --model "$model" $(device_args)
    done
    ;;
  eval)
    run "$PYTHON" scripts/06_eval_bootstrap.py $(device_args)
    ;;
  all)
    "$0" data
    "$0" rain
    "$0" train
    "$0" eval
    ;;
  *)
    echo "Etapa desconhecida: $STAGE (use data, rain, train, eval ou all)" >&2
    exit 1
    ;;
esac

echo
echo "Etapa '$STAGE' concluida."
