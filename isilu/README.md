# i-SiLU no Gemmini: YOLOv5n com a ativação no acelerador

Projeto de iniciação científica (UFRGS). Roda a ativação SiLU da YOLOv5n no acelerador
[Gemmini](https://github.com/ucb-bar/gemmini) **sem mudar o hardware**, reaproveitando o
circuito inteiro do i-GELU (estilo I-BERT) que o Gemmini já tem, com outras constantes.

## Ideia

O i-GELU do Gemmini calcula, sobre o acumulador `q` (escala `S`):

    q_erf = sign(q) * [(min(|q|, -qb) + qb)^2 + qc]
    saida = q * (q_erf + qc)

com `qb = -c/S` e `qc = 1/(alfa*S^2)`. Em números reais, isso é `x * (1 + L(x)) / 2`, onde
`L` é uma parábola cortada. Com `c = 4,93` e `alfa = -0,0310`, a mesma conta aproxima a SiLU
(erro máximo de 0,039). A SiLU vira um apelido de software (`ISILU`) para o modo IGELU
(código 3) com constantes novas: nada muda no Spike nem no RTL.

Na convolução, a conta final estoura INT32 para as escalas reais do acumulador (~1e-4). Por
isso a i-SiLU é aplicada em **dois passos**: a conv sai em INT8 (escala da pré-ativação), e
esse INT8 volta ao acumulador e sai pelo `mvout` com a i-SiLU (|q| <= 127, cabe em INT32).

## Resultados

YOLOv5n no coco128 (128 imagens, 640x640) no PC:

| Configuração | mAP50 | mAP50-95 |
|---|---|---|
| SiLU, float (original) | 0,551 | 0,350 |
| i-SiLU, float | 0,449 | 0,283 |
| i-SiLU em dois passos, rede toda em INT8/INT32 | 0,407 | 0,246 |
| i-SiLU em um passo (estoura INT32) | 0,000 | 0,000 |

No Spike, a YOLOv5n inteira ( testando apenas com bus.jpg, 320x320) dá resultado **bit a bit igual** ao modelo
NumPy: 86 de 86 tensores e as mesmas detecções. Detalhes em `resultados_y2.txt` e
`resultados_y3.txt`.

## Resultados no RTL (Verilator)

Simulação ciclo a ciclo do RTL do Gemmini, com a configuração `GemminiNormRocketConfig`
(o `GemminiRocketConfig` padrão com `has_normalizations = true`, que liga o circuito i-GELU;
branch `isilu-norm` em [r2f21822/gemmini](https://github.com/r2f21822/gemmini/tree/isilu-norm)).
Os logs estão em `isilu/resultados_rtl/`.

Os três primeiros testes abaixo são **isolados**: cada um roda uma única operação (um matmul
ou uma camada de convolução + i-SiLU) com dados aleatórios, e só as escalas imitam as da
YOLOv5n quantizada. A **rede completa**, com os pesos reais e uma imagem, está na subseção
"YOLOv5n completa no RTL".

**Correção.** A saída do RTL é idêntica à do Spike e à referência da CPU:

| Teste | O que faz | Resultado no RTL |
|---|---|---|
| `tiled_matmul_ws_isilu` | matmul 30×30×30 + i-SiLU | `PASS`, `CONSTS -24 -806` |
| `conv_isilu2` | conv 17×17×18→19 + i-SiLU em dois passos, escalas reais da YOLOv5n | 0 diferenças em 5.491 saídas |
| `conv_isilu2` (um passo) | i-SiLU direto no acumulador | 4.483 de 5.491 saídas erradas (estouro do INT32, como no Spike) |

**Ciclos de uma camada** (`conv_isilu_ciclos`): conv 3×3 de 20×20×32 → 20×20×32 (12.800 saídas),
com a conv sempre no Gemmini e a SiLU feita de três jeitos. As três versões dão saída idêntica bit a bit.

| Versão | Conv | SiLU | Camada | Relativo |
|---|---|---|---|---|
| A: i-SiLU no Gemmini | 18.484 | 2.639 | **21.123** | 1× |
| B: SiLU na CPU por tabela de 256 entradas | 18.484 | 140.492 | **158.976** | 7,5× mais lenta |
| C: i-SiLU na CPU (mesma conta inteira) | 18.484 | 1.117.902 | **1.136.386** | 53,8× mais lenta |

A SiLU custa ~0,2 ciclo por elemento no Gemmini, contra ~11 na CPU com tabela. Com a SiLU na CPU,
a ativação ocupa 88% do tempo da camada; no Gemmini, 12%. A montagem da tabela (22.517 ciclos)
não entra na versão B, porque pode ser feita uma vez só. O tempo da conv sozinha é obtido por
diferença: (conv + i-SiLU no Gemmini) − (i-SiLU no Gemmini medida sozinha). Configuração com um
núcleo Rocket e a matriz 16×16 padrão do Gemmini.

### YOLOv5n completa no RTL

A rede inteira (imagem `bus.jpg` em 128×128, 60 convoluções, somas residuais, SPPF, upsample,
concat, cabeça e NMS) rodou no Verilator em duas versões geradas pelo `yolo_int.py gera`, que
só diferem em onde a SiLU é feita: `yolov5n.c` (i-SiLU no Gemmini) e `yolov5n_silucpu.c`
(`--silu cpu`: SiLU na CPU por tabela de 256 entradas por conv, montada pelo gerador com o mesmo
modelo bit a bit). As convoluções estão no Gemmini nas duas. Nas duas versões, os 86 tensores
(imagem + 85 intermediários) são idênticos aos do modelo em Python e as 3 detecções são as mesmas.

| Parte (ciclos no RTL) | i-SiLU no Gemmini | SiLU na CPU (tabela) |
|---|---|---|
| Convoluções (Gemmini) | 1.320.209 (27%) | 1.338.470 (14%) |
| **SiLU** | **128.420 (3%)** | **4.954.314 (50%)** |
| Somas residuais | 30.231 (1%) | 36.506 (0,4%) |
| Concat, maxpool, upsample (CPU) | 2.974.543 (60%) | 2.994.758 (30%) |
| Cabeça + NMS (CPU) | 519.229 (10%) | 518.056 (5%) |
| **Total** | **4.972.632** | **9.842.104** |

- A SiLU no Gemmini é 38,6× mais rápida que a tabela na CPU, e a rede inteira fica **1,98× mais
  rápida**. O ganho é menor que o de uma camada (7,5×) porque as partes na CPU não mudam (Amdahl).
- Com a i-SiLU no Gemmini, o gargalo passa a ser concat/maxpool/upsample na CPU (60%). Próximos
  passos naturais: concat por endereçamento (a conv escreve direto na fatia do tensor concatenado)
  e o maxpool do SPPF no Gemmini.
- A pequena diferença nas convoluções (~1%) entre as versões vem do estado do cache/memória; o
  código das convs é o mesmo.
- No RTL a rede rodou com **uma imagem** (`bus.jpg`, 128×128), pequena para caber em algumas
  horas de simulação. Os ciclos quase não dependem do conteúdo da imagem: convs, i-SiLU, somas,
  concat, maxpool e upsample fazem as mesmas contas para qualquer imagem do mesmo tamanho; só
  a cabeça + NMS (~10%) varia com o número de caixas. A equivalência em muitas imagens está no
  Spike (128 imagens do coco128 em 640×640, bit a bit, passo 5); o RTL mostra que o circuito dá
  o mesmo resultado que o Spike. Em 640, a proporção entre as partes pode mudar.
- Os ciclos de cada parte são medidos com `read_cycles()` em volta de cada operação; os
  checksums impressos não entram no total.

Logs: `isilu/resultados_rtl/yolov5n_128_rtl.log`, `yolov5n_silucpu_128_rtl.log` e o esperado
`yolov5n_128_esperado.txt`.

## Onde está cada parte

### Pasta `isilu/` (scripts em Python e resultados)

| Arquivo | O que faz |
|---|---|
| `isilu.py` | Modelo de referência da i-SiLU em NumPy: calcula as constantes (`qb`, `qc`) a partir da escala e faz a mesma conta inteira do circuito i-GELU do Gemmini, bit a bit. É a "resposta certa" usada pelos outros scripts. |
| `isilu_torch.py` | A i-SiLU em float (PyTorch), para trocar a SiLU da YOLOv5 e medir o efeito da aproximação no mAP (tarefa Y1). |
| `yolo_int.py` | Script principal da YOLO inteira (INT8/INT32) do jeito do Gemmini. Subcomandos: `calibra` (escolhe as escalas de quantização e salva `yolov5n_q.pt`), `testa` (compara float × inteiro numa imagem), `gera` (escreve `yolov5n_params.h`, `yolov5n.c` ou, com `--silu cpu`, `yolov5n_silucpu.c`, e `yolov5n_esperado.txt`), `lote` (gera o arquivo com várias imagens e as saídas esperadas) e `instala` (usado pelo `val.py` para medir o mAP do modelo inteiro). |
| `compara_spike.py` | Compara a saída dos testes da i-SiLU no Spike com o `isilu.py`, valor por valor, e conta os estouros de INT32 (tarefa Y2). |
| `compara_yolo.py` | Compara a saída da `yolov5n` no Spike (checksum de cada tensor e detecções) com o `yolov5n_esperado.txt`. |
| `compara_lote.py` | Compara a saída do lote (várias imagens rodando sob o `pk`) com o `lote_esperado.txt`, imagem por imagem. |
| `inspeciona_pt.py` | Mostra o que há dentro de um arquivo `.pt` (tipo dos pesos, camadas). Foi usado para conferir o checkpoint da YOLOv5n. |
| `val_py.patch` | Alteração no `val.py` da YOLOv5: com `ISILU=1`, troca a SiLU pela i-SiLU em float; com `QINT=...`, roda o modelo inteiro do `yolo_int.py`. |
| `resultados_y2.txt` | Saídas guardadas dos testes da tarefa Y2 (i-SiLU no Spike, bit a bit com o modelo). |
| `resultados_y3.txt` | Saídas guardadas da tarefa Y3 (YOLOv5n no Spike e mAP). |
| `resultados_lote.txt` | Saída do lote de 128 imagens no Spike, comparada com o modelo. |
| `resultados_rtl/` | Logs do Verilator (RTL): `tiled_matmul_ws_isilu-baremetal.log`, `conv_isilu2_rtl.log`, `conv_isilu_ciclos_rtl.log`, `yolov5n_128_rtl.log`, `yolov5n_silucpu_128_rtl.log` e o esperado da rede, `yolov5n_128_esperado.txt`. |

### Pasta `bareMetalC/` (testes em C que rodam no Spike e no Verilator)

| Arquivo | O que faz |
|---|---|
| `tiled_matmul_ws_isilu.c` | Matmul 30×30×30 com a i-SiLU no Gemmini, comparado com a CPU. |
| `isilu_acc.c` | Passa 4.096 valores do acumulador pela i-SiLU no Gemmini e imprime as saídas, para o `compara_spike.py`. |
| `conv_isilu.c` | Três convoluções de formatos diferentes com a i-SiLU em um passo, Gemmini comparado com a CPU. |
| `conv_isilu2.c` | Convolução com a i-SiLU em dois passos nas escalas reais da YOLOv5n, Gemmini comparado com a CPU; mostra também o estouro do jeito de um passo. |
| `conv_isilu_ciclos.c` | Ciclos de uma camada (conv 20×20×32 → 32) com a SiLU no Gemmini, na CPU por tabela e na CPU pela conta inteira; confere que as três dão a mesma saída. |
| `tiled_matmul_ws_isigmoid.c` | Matmul com a sigmoide (código de ativação 5, só no Spike). |
| `tiled_matmul_ws_igelu_spike.c` | Matmul com o i-GELU original, para conferir o Spike. |
| `yolov5n.c` | YOLOv5n completa com a i-SiLU no Gemmini (gerado pelo `yolo_int.py gera`). |
| `yolov5n_silucpu.c` | A mesma rede com a SiLU na CPU por tabela (gerado com `gera --silu cpu`), para comparar ciclos. |
| `yolo_cpu.h` | Partes da rede que rodam na CPU: concat, maxpool, upsample, decodificação + NMS e o checksum dos tensores. |

O `yolov5n_params.h` (pesos, imagem e buffers) é gerado pelo `gera` e não fica no repositório.

### Outros arquivos e repositórios

| Onde | O que faz |
|---|---|
| `include/gemmini.h` | Acrescenta a ativação `ISILU` (o i-GELU do Gemmini com as constantes da SiLU), `isilu_consts`, a i-SiLU na referência da CPU (`scale_and_sat`) e as funções `tiled_conv_auto_isilu`, `tiled_isilu_auto` e `tiled_conv_auto_isilu2` (dois passos). |
| [r2f21822/libgemmini](https://github.com/r2f21822/libgemmini/tree/isigmoid-spike), branch `isigmoid-spike` | Modelo do Gemmini no Spike com a sigmoide (código 5). A i-SiLU não precisa de mudança no Spike. |
| [r2f21822/gemmini](https://github.com/r2f21822/gemmini/tree/isilu-norm), branch `isilu-norm` | `GemminiNormRocketConfig`: o Gemmini padrão com o circuito de normalização (i-GELU) ligado, para o Verilator. |

## Como rodar a YOLO com a i-SiLU

São quatro etapas. Quem já tem o Chipyard com o Gemmini instalado começa na etapa 2.

### 1. Chipyard e Gemmini (versão anterior ao MxGemmini)

Siga a instalação do [Chipyard](https://chipyard.readthedocs.io) (conda + `build-setup.sh`;
o passo do FireMarshal pode ser pulado). Depois, fixe o Gemmini no commit usado aqui. A branch
`master` atual do Gemmini é o MxGemmini, que não serve: **não faça `git pull` nele**.

    git clone https://github.com/ucb-bar/chipyard.git ~/chipyard
    cd ~/chipyard
    ./build-setup.sh riscv-tools
    source env.sh
    cd generators/gemmini
    git checkout b82d49c
    git submodule update --init --recursive

Em todo terminal novo, rode `source ~/chipyard/env.sh` antes de compilar ou de usar o Spike.

### 2. Trocar os dois submódulos pelos forks

    cd ~/chipyard/generators/gemmini/software/gemmini-rocc-tests
    git remote add rafa https://github.com/r2f21822/gemmini-rocc-tests.git
    git fetch rafa
    git checkout -b isilu-yolo rafa/isilu-yolo

    cd ../libgemmini
    git remote add rafa https://github.com/r2f21822/libgemmini.git
    git fetch rafa
    git checkout -b isigmoid-spike rafa/isigmoid-spike
    make install          # reinstala o plugin do Gemmini no Spike (libgemmini.so)

Para conferir, compile e rode os testes:

    cd ../gemmini-rocc-tests
    ./build.sh
    cd build/bareMetalC
    for t in tiled_matmul_ws_igelu_spike tiled_matmul_ws_isilu isilu_acc conv_isilu conv_isilu2 tiled_matmul_ws_isigmoid; do
      spike --extension=gemmini ${t}-baremetal > $t.log 2>&1; echo "$t saida $?"
    done

Todos devem terminar com `saida 0`. (O `yolov5n` ainda não compila: falta o
`yolov5n_params.h`, gerado na etapa 4.)

### 3. YOLOv5 e o ambiente Python

Use um ambiente conda separado do Chipyard:

    git clone https://github.com/ultralytics/yolov5.git ~/yolov5
    cd ~/yolov5
    git apply ~/chipyard/generators/gemmini/software/gemmini-rocc-tests/isilu/val_py.patch
    conda create -n yolo python=3.11
    conda activate yolo
    pip install -r requirements.txt
    cp -r ~/chipyard/generators/gemmini/software/gemmini-rocc-tests/isilu ~/isilu

Os comandos a seguir supõem os scripts em `~/isilu` e a YOLOv5 em `~/yolov5`. Os pesos
`yolov5n.pt` e o coco128 são baixados sozinhos na primeira execução.

### 4. Gerar a YOLO, compilar e rodar no Spike

No ambiente `yolo`, dentro de `~/yolov5`:

    python ~/isilu/yolo_int.py calibra                  # escalas -> ~/isilu/yolov5n_q.pt
    python ~/isilu/yolo_int.py testa --camadas          # confere numa imagem (opcional)
    python ~/isilu/yolo_int.py gera --img data/images/bus.jpg --imgsz 320

O `gera` escreve em `~/isilu/gerado/` o `yolov5n_params.h` (imagem, pesos INT8, bias INT32 e
buffers), o `yolov5n.c` e o `yolov5n_esperado.txt` (o que o modelo NumPy calcula). Depois, no
ambiente do Chipyard:

    source ~/chipyard/env.sh
    cd ~/chipyard/generators/gemmini/software/gemmini-rocc-tests
    cp ~/isilu/gerado/yolov5n_params.h ~/isilu/gerado/yolov5n.c bareMetalC/
    ./build.sh
    cd build/bareMetalC
    spike --extension=gemmini yolov5n-baremetal > yolov5n.log
    python3 ~/isilu/compara_yolo.py yolov5n.log ~/isilu/gerado/yolov5n_esperado.txt

O esperado é `Spike == modelo NumPy: SIM`. Para usar outra imagem ou 640x640, mude `--img` e
`--imgsz` no `gera` e repita a etapa 4. Os ciclos que o `yolov5n` imprime são contados pelo
Spike e não medem o tempo real do Gemmini; para isso, é preciso o Verilator com
`has_normalizations = true`.


### 5. Conferir nas 128 imagens: o mAP do Gemmini é o mesmo do modelo

O mAP da tabela de resultados é medido no PC, com o `yolo_int.py`, que faz em Python as mesmas
contas inteiras do Gemmini. Este teste mostra que o Gemmini (no Spike) dá **exatamente** as
mesmas saídas que esse modelo em todas as 128 imagens do coco128. Como o mAP é calculado a
partir dessas saídas, as detecções e o mAP do Gemmini são os mesmos do modelo.

Num programa bare-metal, a imagem fica embutida no código. Para não compilar 128 vezes, o
`yolov5n` roda sob o **pk** (proxy kernel do Spike), que permite ler arquivos: um único
programa lê as 128 imagens de um arquivo e imprime, para cada uma, a soma e o hash das 3
saídas da cabeça.

No ambiente `yolo`, dentro de `~/yolov5` (o `gera` e o `lote` precisam usar o mesmo `--imgsz`):

    python ~/isilu/yolo_int.py gera --img data/images/bus.jpg --imgsz 640
    python ~/isilu/yolo_int.py lote --n 128 --imgsz 640

O `lote` grava em `~/isilu/gerado/` as imagens já em INT8 (`imagens.bin`, 157 MB) e as saídas
que o modelo calcula para cada uma (`lote_esperado.txt`). Depois, no ambiente do Chipyard:

    source ~/chipyard/env.sh
    cd ~/chipyard/generators/gemmini/software/gemmini-rocc-tests
    cp ~/isilu/gerado/yolov5n_params.h ~/isilu/gerado/yolov5n.c bareMetalC/
    ./build.sh
    cd build/bareMetalC
    spike --extension=gemmini pk yolov5n-pk ~/isilu/gerado/imagens.bin 128 > lote.log
    python3 ~/isilu/compara_lote.py lote.log ~/isilu/gerado/lote_esperado.txt

O Spike leva cerca de 10 s por imagem (uns 18 minutos para as 128). Para um teste rápido, troque
o `128` por `2`. O esperado é:

    Iguais bit a bit (as 3 saídas da cabeça): 128 de 128
    Gemmini (Spike) == modelo NumPy em todas as imagens: SIM

Resultado obtido: 128 de 128 (`resultados_lote.txt`).

**Detalhe da memória virtual.** Sob o pk, as páginas de memória só passam a existir no primeiro
acesso. Se o primeiro acesso a uma página for do Gemmini, a instrução dele é interrompida e
refeita, e uma conv pode acumular parte da soma duas vezes: a primeira imagem saía diferente e
as seguintes, certas. Por isso, antes do lote, o programa toca todas as páginas com a CPU
(`toca_memoria()` no `yolov5n.c`), como os testes do Gemmini fazem no Linux com `mlockall`.

**Ressalva.** No lote, as imagens entram em 640x640 quadradas; o `val.py` usa retângulos
(modo `rect`). A conta da rede é a mesma, mas o mAP exato com imagens quadradas pode diferir em
alguns milésimos do da tabela.

### 6. Rodar no Verilator (RTL)

A configuração com o circuito de normalização está na branch `isilu-norm` do fork do Gemmini:

```shell
cd ~/chipyard/generators/gemmini
git remote add rafa https://github.com/r2f21822/gemmini.git
git fetch rafa && git checkout -b isilu-norm rafa/isilu-norm
```

Compilar o simulador (em um notebook leva ~30 min; use no `-j` o número de núcleos, ou menos se
houver pouca memória) e rodar os testes. `run-binary-fast` não imprime cada instrução, e
`TIMEOUT_CYCLES` aumenta o limite padrão de 10 milhões de ciclos:

```shell
source ~/chipyard/env.sh
cd ~/chipyard/sims/verilator
make -j4 CONFIG=GemminiNormRocketConfig
B=../../generators/gemmini/software/gemmini-rocc-tests/build/bareMetalC
make CONFIG=GemminiNormRocketConfig run-binary-fast LOADMEM=1 BINARY=$B/tiled_matmul_ws_isilu-baremetal
make CONFIG=GemminiNormRocketConfig run-binary-fast LOADMEM=1 TIMEOUT_CYCLES=40000000 BINARY=$B/conv_isilu_ciclos-baremetal
make CONFIG=GemminiNormRocketConfig run-binary-fast LOADMEM=1 TIMEOUT_CYCLES=60000000 BINARY=$B/conv_isilu2-baremetal
```

O simulador roda a ~3 mil ciclos por segundo: o primeiro teste leva minutos, o
`conv_isilu_ciclos` ~30 min e o `conv_isilu2` algumas horas (a referência da convolução na CPU
é lenta). Os logs ficam em `output/chipyard.harness.TestHarness.GemminiNormRocketConfig/`.

Para rodar a YOLOv5n completa no RTL, gere as duas versões para **uma imagem** (no exemplo,
`bus.jpg` em 128×128, pequena para caber em algumas horas de simulação; para outra imagem, troque
o `--img`). Cada simulação roda a rede uma vez, para essa imagem. A equivalência em muitas
imagens (128 do coco128, em 640×640) foi feita no Spike, no passo 5. Use o ambiente `yolo` para
gerar e o do Chipyard para compilar. O `yolov5n_silucpu` já está no `Makefile`:

```shell
conda activate yolo
cd ~/isilu
python yolo_int.py gera --img ~/yolov5/data/images/bus.jpg --imgsz 128
python yolo_int.py gera --img ~/yolov5/data/images/bus.jpg --imgsz 128 --silu cpu
source ~/chipyard/env.sh
T=~/chipyard/generators/gemmini/software/gemmini-rocc-tests
cp gerado/yolov5n.c gerado/yolov5n_silucpu.c gerado/yolov5n_params.h $T/bareMetalC/
cd $T && ./build.sh
```

Confira as duas no Spike (os tensores têm de ser iguais ao esperado) e rode no Verilator. As
duas simulações podem rodar ao mesmo tempo (cada uma usa um núcleo e ~1 GB) e levam algumas
horas cada:

```shell
cd ~/chipyard/sims/verilator
B=../../generators/gemmini/software/gemmini-rocc-tests/build/bareMetalC
nohup make CONFIG=GemminiNormRocketConfig run-binary-fast LOADMEM=1 TIMEOUT_CYCLES=150000000 \
  BINARY=$B/yolov5n-baremetal > yolov5n_128_rtl.log 2>&1 &
nohup make CONFIG=GemminiNormRocketConfig run-binary-fast LOADMEM=1 TIMEOUT_CYCLES=150000000 \
  BINARY=$B/yolov5n_silucpu-baremetal > yolov5n_silucpu_128_rtl.log 2>&1 &
```

No fim de cada log saem as detecções e a tabela de ciclos por parte. Para conferir os tensores
do RTL com o modelo:

```shell
for v in yolov5n yolov5n_silucpu; do
  f=output/chipyard.harness.TestHarness.GemminiNormRocketConfig/$v-baremetal.log
  diff <(grep "^T " $f) <(grep "^T " ~/isilu/gerado/yolov5n_esperado.txt) > /dev/null \
    && echo "$v: IGUAIS" || echo "$v: DIFERENTES"
done
```

## Créditos

- **Gemmini**: H. Genc et al., "Gemmini: Enabling Systematic Deep-Learning Architecture
  Evaluation via Full-Stack Integration", DAC 2021. Código: `ucb-bar/gemmini`,
  `ucb-bar/gemmini-rocc-tests`, `ucb-bar/libgemmini` (UC Berkeley).
- **Chipyard**: A. Amid et al., IEEE Micro 2020. Código: `ucb-bar/chipyard`.
- **I-BERT** (i-GELU inteiro): S. Kim et al., "I-BERT: Integer-only BERT Quantization",
  ICML 2021.
- **YOLOv5**: Ultralytics, `ultralytics/yolov5` (AGPL-3.0). Os pesos `yolov5n.pt` são da
  Ultralytics e não estão neste repositório.
- A quantização por camada com escala por MSE parte do `ptq_yolov5n.py` usado na versão
  anterior do projeto.

## Licença

Os scripts desta pasta (`isilu/`) importam o código da YOLOv5 (AGPL-3.0) e são distribuídos sob
a mesma licença, AGPL-3.0. O resto do fork, incluindo as mudanças em `include/gemmini.h` e
`bareMetalC/`, segue a licença do repositório original (`LICENSE` na raiz).
