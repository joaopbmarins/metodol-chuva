# Experimento: chuva sintética 2D vs. modulada por profundidade

Compara dois geradores chuva sintética para medir quanto da queda de
desempenho do YOLOv8 em chuva **real** cada um recupera, usando o BDD100K.

| Modelo | Treino | Papel |
|--------|--------|-------|
| `baseline` | imagens limpas | controla o efeito do treino extra |
| `methodA` | imagens limpas + chuva 2D (OpenCV) | método A |
| `methodB` | imagens limpas + chuva modulada por profundidade (Depth Anything V2 Small) | método B |
| `upper` | imagens de chuva real | limite superior |

Teste: apenas chuva real do split `val`, mais um conjunto limpo para obter
`m_limpo`.

## 1. Requisitos

Python 3.10+ e, idealmente, uma GPU (Colab ou Kaggle servem).

```bash
cd experimento
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Dados

Baixe o BDD100K em <http://bdd-data.berkeley.edu/download.html> e descompacte
mantendo as imagens em `data/bdd100k/images/100k/{train,val}`. Os rótulos podem
estar em qualquer um dos dois formatos abaixo; o formato é detectado
automaticamente, sem conversão manual.

**Release 2018 (um JSON por imagem):**

```
data/bdd100k/images/100k/train/*.jpg
data/bdd100k/images/100k/val/*.jpg
data/labels/100k/train/*.json
data/labels/100k/val/*.json
```

Cada JSON traz `attributes.weather` e os objetos em `frames[0].objects[]`. As
classes `person`, `bike` e `motor` são normalizadas para `pedestrian`, `bicycle`
e `motorcycle`; categorias `area/*` e `lane/*` são descartadas.

**Release `det_20`:**

```
data/bdd100k/labels/det_20/det_{train,val}.json
data/bdd100k/labels/bdd100k_labels_images_{train,val}.json
```

Aqui o clima e as caixas vêm em arquivos separados, unidos pelo nome da imagem.

Contagens por clima no dataset:

| split | clear | partly cloudy | rainy | overcast | undefined | snowy | foggy |
|-------|------:|--------------:|------:|---------:|----------:|------:|------:|
| train | 37.412 | 4.886 | 5.083 | 8.784 | 8.134 | 5.571 | 130 |
| val | 5.346 | 738 | 738 | 1.239 | 1.157 | 769 | 13 |

`undefined` fica fora do conjunto limpo **e** do conjunto de chuva. Como `val`
tem só 738 imagens `rainy`, `dataset.n_test` é 650. Para descartar imagens
taggeadas incorretamente, liste um nome por linha em `data/exclude_test.txt`
(`dataset.exclude_test`), por exemplo `abc123.jpg`.

## 3. Execução

```bash
./run_all.sh data     # 01 conta o clima, 02 converte rótulos, 03 monta conjuntos
./run_all.sh rain     # 04 gera A e B
./run_all.sh train    # 05 treina os quatro modelos
./run_all.sh eval     # 06 avalia e faz o bootstrap
./run_all.sh all      # tudo em sequência
```

Antes de gerar as 2.000 imagens, faça a inspeção visual:

```bash
python scripts/04_generate_rain.py --depth-check data/bdd100k/images/100k/train/0000f77c-6257be58.jpg
python scripts/04_generate_rain.py --preview 5
```

- `--depth-check` confirma o sentido do mapa de profundidade (maior = mais perto)
  e salva `results/samples/depth_check.png`.
- `--preview` gera pares limpo/A/B reduzidos a 640 px. Confira se os riscos
  continuam visíveis: o YOLO treina em 640 e riscos de 1 px podem desaparecer.

A geração usa `--resume` por padrão no `run_all.sh`, então pode ser interrompida
e retomada. Para forçar uma GPU: `DEVICE=0 ./run_all.sh rain` (idem para `train`
e `eval`).

## 4. Saídas

```
results/
  metrics.csv            mAP por modelo e conjunto, com IC 95%
  fraction.csv           F_queda e F_real, com IC 95%
  per_class_ci.csv       AP por classe em chuva real, com IC 95%
  results.json           tudo em um arquivo
  samples/               amostras qualitativas para a Seção 3
  preds/                 cache de detecções (permite refazer o bootstrap sem reinferir)
runs/<modelo>/           saída do Ultralytics (pesos, curvas, args)
```

## 5. Métricas

Com `m` = mAP50-95:

```
F_queda = (m_método - m_chuva) / (m_limpo  - m_chuva)
F_real  = (m_método - m_chuva) / (m_real   - m_chuva)
```

- `m_limpo`  = `baseline` avaliado em `clean_test`
- `m_chuva`  = `baseline` avaliado em `rain_test`
- `m_real`   = `upper` avaliado em `rain_test`
- `m_método` = `methodA` ou `methodB` avaliados em `rain_test`

O bootstrap reamostra imagens com reposição. Como todos os modelos são avaliados
nas **mesmas** imagens de chuva, a reamostragem é pareada: cada iteração usa a
mesma multiplicidade para todos os modelos, o que dá um IC correto para a razão.

## 6. Decisões metodológicas

- **A e B têm o mesmo comprimento médio de risco.** Em B o tamanho é
  `s(d) / E[s]`, então a única diferença entre os métodos é a correlação entre
  tamanho do risco e profundidade — não a quantidade de chuva.
- **A e B compartilham a semente por imagem**: mesmas posições, ângulos,
  opacidades e intensidade (400/900/1500 riscos).
- **`clean_val` é a validação dos quatro modelos**, para que a parada antecipada
  use o mesmo critério. É um holdout de `clean_train` e nunca entra no teste.
- **`overcast` não entra no "limpo"**: só `clear` e `partly cloudy`, para não
  misturar mudança de iluminação com o efeito da chuva.
- **AP implementado localmente** (`scripts/ap_eval.py`), porque o `yolo val` só
  devolve mAP agregado. Use `--verify` no script 06 para comparar com o
  Ultralytics e `python tests/test_ap_eval.py` para checar o avaliador isolado.
- **mAP é a média macro só sobre classes com anotação no conjunto avaliado**
  (ex.: `train` não entra em `clean_test`). Classes ausentes do GT, ou ausentes
  de uma reamostragem do bootstrap, ficam como `NaN` e são ignoradas na média —
  em vez de entrarem como AP = 0.

## 7. GPU (CUDA)

Confira o driver com `nvidia-smi` e instale o PyTorch com CUDA (gere o comando em
<https://pytorch.org/get-started/locally/>). Depois valide dentro do venv:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

Se imprimir `False`, o treino ainda roda, mas muito mais devagar, e a geração do
método B cai para CPU. Em Apple Silicon o mesmo caminho automático usa MPS
(`torch.backends.mps`), sem CUDA.


