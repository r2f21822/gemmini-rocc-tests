# i-SiLU no Gemmini: YOLOv5n com ativação no acelerador

Projeto de iniciação científica (UFRGS). Roda a ativação SiLU da YOLOv5n no acelerador
[Gemmini](https://github.com/ucb-bar/gemmini) **sem mudar o hardware**, reaproveitando o
circuito inteiro do i-GELU (estilo I-BERT) que o Gemmini já tem, com outras constantes.

## Ideia

O i-GELU do Gemmini calcula, sobre o acumulador `q` (escala `S`):

    q_erf = sign(q) * [(min(|q|, -qb) + qb)^2 + qc]
    saida = q * (q_erf + qc)

com `qb = -c/S` e `qc = 1/(alfa*S^2)`. Em números reais, isso é `x * (1 + L(x)) / 2`, onde
`L` é uma parábola cortada. Com `c = 4,93` e `alfa = -0,0310`, a mesma conta aproxima a SiLU
(erro máximo de 0,039 em relação à SiLU). A SiLU vira um apelido de software (`ISILU`) para o
modo IGELU (código 3) com constantes novas.

Na convolução, a conta final estoura INT32 para as escalas reais do acumulador (~1e-4). Por
isso a i-SiLU é aplicada em **dois passos**: a conv sai em INT8 (escala da pré-ativação) e
esse INT8 volta ao acumulador e sai pelo `mvout` com a i-SiLU (|q| <= 127, cabe em INT32).

## Resultados (YOLOv5n, coco128)

| Configuração | mAP50 | mAP50-95 |
|---|---|---|
| SiLU, float (original) | 0,551 | 0,350 |
| i-SiLU, float | 0,449 | 0,283 |
| i-SiLU em dois passos, rede toda em INT8/INT32 | 0,407 | 0,246 |
| i-SiLU em um passo (estoura INT32) | 0,000 | 0,000 |

No Spike, a YOLOv5n inteira (imagem 320x320) dá resultado **bit a bit igual** ao modelo
NumPy: 86 de 86 tensores e as mesmas detecções.

## Onde está cada parte

Esta pasta (`isilu/`) fica dentro do fork
[r2f21822/gemmini-rocc-tests](https://github.com/r2f21822/gemmini-rocc-tests), branch
`isilu-yolo`, feito a partir do `ucb-bar/gemmini-rocc-tests` (base `7ac28e7`). No mesmo fork:

- `include/gemmini.h`: a i-SiLU (`ISILU`, `isilu_consts`, `tiled_conv_auto_isilu`,
  `tiled_isilu_auto`, `tiled_conv_auto_isilu2`) e a sigmoide (`ISIGMOID`, código 5);
- `bareMetalC/`: os testes (`tiled_matmul_ws_isilu`, `isilu_acc`, `conv_isilu`, `conv_isilu2`,
  `tiled_matmul_ws_isigmoid`, `tiled_matmul_ws_igelu_spike`) e o `yolov5n.c` gerado, com o
  `yolo_cpu.h`.

Em outro fork:
- [r2f21822/libgemmini](https://github.com/r2f21822/libgemmini): fork do
  `ucb-bar/libgemmini` (base `ea8f7ed`) com a ativação sigmoide (código 5) no modelo do Spike.

Nesta pasta:

| Arquivo | O que faz |
|---|---|
| `isilu.py` | modelo NumPy da ativação do Gemmini (i-GELU / i-SiLU), bit a bit |
| `isilu_torch.py` | i-SiLU em PyTorch, para medir o mAP (`ISILU=1 python val.py ...`) |
| `compara_spike.py` | compara a saída do teste `isilu_acc` no Spike com o modelo NumPy |
| `yolo_int.py` | YOLOv5n inteira do jeito do Gemmini: calibração, mAP, teste e gerador do C |
| `yolo_cpu.h` | partes da YOLO na CPU (max-pool, upsample, concat, cabeça e NMS) |
| `compara_yolo.py` | compara a saída da YOLO no Spike com o modelo NumPy |
| `inspeciona_pt.py` | mostra como um `.pt` da YOLOv5 foi salvo/quantizado |
| `val_py.patch` | linhas acrescentadas ao `val.py` da YOLOv5 (`ISILU=1` e `QINT=...`); aplique com `git apply` |

## Como reproduzir

Requer o [Chipyard](https://github.com/ucb-bar/chipyard) com o Gemmini (commit `b82d49c`,
anterior ao MxGemmini), os dois forks e o [YOLOv5](https://github.com/ultralytics/yolov5)
em `~/yolov5`, com o `val_py.patch` aplicado. Os comandos abaixo supõem esta pasta copiada
para `~/isilu`.

    cd ~/yolov5
    python ~/isilu/yolo_int.py calibra                       # escalas -> yolov5n_q.pt
    python ~/isilu/yolo_int.py gera --imgsz 320              # yolov5n_params.h, yolov5n.c
    # copie os arquivos gerados para gemmini-rocc-tests/bareMetalC/, compile e rode:
    spike --extension=gemmini yolov5n-baremetal > yolov5n.log
    python ~/isilu/compara_yolo.py yolov5n.log ~/isilu/gerado/yolov5n_esperado.txt

O `yolov5n_params.h` (pesos da YOLOv5) não está no repositório: ele é gerado pelo `gera`.

## Créditos

- **Gemmini**: H. Genc et al., "Gemmini: Enabling Systematic Deep-Learning Architecture
  Evaluation via Full-Stack Integration", DAC 2021. Código: `ucb-bar/gemmini`,
  `ucb-bar/gemmini-rocc-tests`, `ucb-bar/libgemmini` (UC Berkeley).
- **Chipyard**: A. Amid et al., IEEE Micro 2020. Código: `ucb-bar/chipyard`.
- **I-BERT** (i-GELU inteiro): S. Kim et al., "I-BERT: Integer-only BERT Quantization",
  ICML 2021.
- **YOLOv5**: Ultralytics, `ultralytics/yolov5` (AGPL-3.0). Os pesos `yolov5n.pt` são da
  Ultralytics.
- A quantização por camada com escala por MSE parte do `ptq_yolov5n.py` usado na versão
  anterior do projeto.

## Licença

Os scripts desta pasta (`isilu/`) importam o código da YOLOv5 (AGPL-3.0) e são distribuídos sob
a mesma licença, AGPL-3.0. O resto do fork, incluindo as mudanças em `include/gemmini.h` e
`bareMetalC/`, segue a licença do repositório original (`LICENSE` na raiz).
