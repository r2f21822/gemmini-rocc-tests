#!/usr/bin/env python3
"""yolo_int.py — YOLOv5n inteira (INT8/INT32) do jeito do Gemmini, com i-SiLU (tarefa Y3).

Cinco usos:

1) Calibrar (uma vez; gera o plano de quantização ~/isilu/yolov5n_q.pt):
       cd ~/yolov5
       python ~/isilu/yolo_int.py calibra

2) Testar numa imagem (compara float x inteiro e mostra os estouros de INT32):
       python ~/isilu/yolo_int.py testa --img data/images/bus.jpg

4) Gerar o programa C para o Spike (yolov5n_params.h, yolov5n.c, yolov5n_esperado.txt):
       python ~/isilu/yolo_int.py gera --img data/images/bus.jpg --imgsz 320
   Com --silu cpu, gera yolov5n_silucpu.c: a mesma rede, mas a SiLU de cada conv e feita
   na CPU por tabela de 256 entradas (montada aqui, offline). A saida e a mesma bit a bit,
   entao serve de base para comparar ciclos (o yolov5n_params.h e o esperado nao mudam).

5) Lote para o Spike (várias imagens num programa só, rodando sob o pk):
       python ~/isilu/yolo_int.py lote --n 128 --imgsz 640

3) Medir o mAP com o val.py (ver as linhas a acrescentar no val.py, no fim deste arquivo):
       QINT=~/isilu/yolov5n_q.pt QMODO=duas python val.py --weights yolov5n.pt \
            --data coco128.yaml --img 640 --batch-size 8

Modos (QMODO):
    float       a mesma rede, em float, percorrida por este arquivo (tem de dar o mAP original)
    float_isilu idem, com a i-SiLU em float (tem de dar o mAP da Y1)
    duas        inteira, i-SiLU em dois passos: conv -> INT8 (escala da pré-ativação) ->
                mvin no acumulador -> i-SiLU no mvout  (cabe em INT32)
    uma         inteira, i-SiLU direto no acumulador da conv (um passo só; estoura INT32
                para as escalas reais das convs, serve para medir isso)

Quantização (a mesma da versão que rodou na Kria, mais o que a rede toda inteira exige):
    - BatchNorm fundida nas convs (o DetectMultiBackend já faz)
    - pesos INT8 simétricos, uma escala por camada: w_sc = max|w|/127
    - bias INT32 na escala do acumulador: round(b / (s_in * w_sc))
    - ativações INT8 simétricas, escala por MSE (como no ptq_yolov5n.py), calibrada em
      imagens do coco128; tensores que são concatenados (ou passam por max-pool/upsample)
      dividem a mesma escala, porque no Gemmini a concatenação é só endereço
    - imagem de entrada: q = round(pixel/255 * 127), escala 1/127
    - somas residuais como no tiled_resadd_auto: MVIN_SCALE(a, sa/so) + MVIN_SCALE(b, sb/so)
    - cabeça Detect: 3 convs sem ativação no Gemmini; decodificação em float (CPU)
"""

import argparse
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent
YOLO_PATH = Path.home() / "yolov5"
for p in (str(AQUI), str(YOLO_PATH), os.getcwd()):
    if p not in sys.path:
        sys.path.insert(0, p)

import isilu  # noqa: E402  (modelo NumPy da ativação, validado bit a bit na Y2)

ALPHA = isilu.SILU_ALPHA
PLANO_PADRAO = AQUI / "yolov5n_q.pt"
AMOSTRAS_POR_IMAGEM = 5000          # valores guardados por tensor e por imagem na calibração
S_IMG = 1.0 / 127.0


# ---------------------------------------------------------------------------
# Operações inteiras do Gemmini (NumPy, mesmas contas do gemmini.h / Spike)
# ---------------------------------------------------------------------------

def f32(v):
    return np.float32(v)


def round_sat8(y):
    """ROUND_NEAR_EVEN + saturação em INT8 (ACC_SCALE / MVIN_SCALE)."""
    return np.clip(np.rint(y), -128, 127).astype(np.int64)


def acc_scale(acc, scale):
    """ACC_SCALE: float32(acc) * float32(scale), arredonda para o par, satura INT8."""
    acc32 = np.asarray(acc, dtype=np.int64).astype(np.int32)    # acc_t
    return round_sat8(acc32.astype(np.float32) * f32(scale))


def mvin_scale(x, scale):
    return round_sat8(np.asarray(x, dtype=np.int64).astype(np.float32) * f32(scale))


def isilu_mvout(q, S, s_out):
    """i-GELU com as constantes da SiLU sobre o acumulador q (escala S), saída INT8 (escala s_out).
    Devolve (saída, número de estouros de INT32)."""
    S32 = f32(S)
    qb, qc, q1 = isilu.consts_silu(S32)
    v, estouros = isilu.poly_int(q, qb, qc, q1)
    escala = f32(ALPHA * float(S32) ** 3 / 2.0 / s_out)
    return acc_scale(v, escala), estouros


def isilu_float_t(x):
    """i-SiLU em float (torch), igual ao isilu_torch.py da Y1."""
    c, a = isilu.SILU_C, isilu.SILU_ALPHA
    L = torch.sign(x) * (a * (torch.clamp(x.abs(), max=c) - c) ** 2 + 1)
    return x * (1 + L) / 2


def find_mse_scale(x_flat, n_steps=50):
    """A mesma busca do ptq_yolov5n.py."""
    max_val = float(np.abs(x_flat).max())
    if max_val == 0:
        return 1.0 / 127.0
    best_scale, best_mse = max_val / 127.0, float("inf")
    for s in np.linspace(max_val / 127.0, max_val / 10.0, n_steps):
        x_q = np.clip(np.rint(x_flat / s), -127, 127) * s
        mse = float(np.mean((x_flat - x_q) ** 2))
        if mse < best_mse:
            best_mse, best_scale = mse, float(s)
    return best_scale


class UniaoBusca:
    """Grupos de tensores que precisam ter a mesma escala."""

    def __init__(self):
        self.pai = {}

    def acha(self, a):
        self.pai.setdefault(a, a)
        while self.pai[a] != a:
            self.pai[a] = self.pai[self.pai[a]]
            a = self.pai[a]
        return a

    def une(self, *nomes):
        raizes = [self.acha(n) for n in nomes]
        for r in raizes[1:]:
            self.pai[r] = raizes[0]

    def grupos(self):
        g = {}
        for n in list(self.pai):
            g.setdefault(self.acha(n), []).append(n)
        return g


# ---------------------------------------------------------------------------
# Percurso da rede (o mesmo grafo do DetectionModel._forward_once)
# ---------------------------------------------------------------------------

def pesos_int(conv):
    w = conv.weight.detach().double()
    w_sc = float(w.abs().max()) / 127.0
    wq = torch.round(w / w_sc).clamp(-127, 127)
    b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float64)
    return wq, w_sc, b


class Percurso:
    """Percorre a YOLOv5 camada por camada, em float ou em inteiros.

    Em float, um valor é um tensor; em inteiros, é (q: np.int64, escala: float).
    Cada tensor tem um nome ("0", "2.cv1", "2.m0.cv2", "9.mp1", ...), usado para guardar
    as escalas no plano.
    """

    def __init__(self, det_model, modo, plano=None):
        self.dm = det_model
        self.modo = modo
        self.plano = plano
        self.uniao = UniaoBusca()
        self.amostras = {}         # calibração: nome -> lista de arrays
        self.maximos = {}          # calibração: nome -> max |x|
        self.estat = {}            # inteiros: nome da conv -> contadores
        self.calibrando = False
        self.pesos_cache = {}
        self.detect = None
        self.programa = None       # gerador: lista de operações, na ordem
        self.nome_de = {}          # gerador: id(array) -> nome do tensor
        self.tensores = {}         # gerador: nome -> array inteiro (NCHW)
        self.pesos_c = {}          # gerador: nome da conv -> (pesos [k*k*ic][oc], bias)

    # -- auxiliares ----------------------------------------------------------
    @property
    def inteiro(self):
        return self.modo in ("duas", "uma")

    def escala(self, nome):
        return self.plano["escalas"][self.plano["grupo"][nome]]

    def registra(self, nome, x):
        if not self.calibrando:
            return
        v = x.detach().float().flatten().numpy()
        m = float(np.abs(v).max()) if v.size else 0.0
        self.maximos[nome] = max(self.maximos.get(nome, 0.0), m)
        if v.size > AMOSTRAS_POR_IMAGEM:
            v = v[np.random.randint(0, v.size, AMOSTRAS_POR_IMAGEM)]
        self.amostras.setdefault(nome, []).append(v)

    def conta(self, nome, chave, n):
        d = self.estat.setdefault(nome, {})
        d[chave] = d.get(chave, 0) + n

    def reg(self, nome, q):
        """Gerador: lembra o nome de um tensor inteiro."""
        if self.programa is not None:
            self.nome_de[id(q)] = nome
            self.tensores[nome] = q
        return q

    def nome_in(self, q):
        return self.nome_de[id(q)]

    def pesos(self, conv):
        k = id(conv)
        if k not in self.pesos_cache:
            self.pesos_cache[k] = pesos_int(conv)
        return self.pesos_cache[k]

    # -- operações -----------------------------------------------------------
    def conv(self, mconv, x, nome, ativa=True):
        """Conv (fundida) + SiLU/i-SiLU. mconv é o nn.Conv2d."""
        if not self.inteiro:
            pre = F.conv2d(x, mconv.weight, mconv.bias, mconv.stride, mconv.padding, mconv.dilation, mconv.groups)
            self.registra(nome + ".pre", pre)
            if not ativa:
                y = pre
            elif self.modo == "float_isilu":
                y = isilu_float_t(pre)
            else:
                y = F.silu(pre)
            self.registra(nome, y)
            return y

        q, s_in = x
        wq, w_sc, b = self.pesos(mconv)
        S = s_in * w_sc
        bq = torch.round(b / S)
        acc_t = F.conv2d(torch.from_numpy(q).double(), wq, bq, mconv.stride, mconv.padding, mconv.dilation, mconv.groups)
        acc = acc_t.numpy().astype(np.int64)
        self.conta(nome, "elementos", acc.size)
        self.conta(nome, "acc_fora_int32", int(np.count_nonzero((acc > 2**31 - 1) | (acc < -2**31))))
        s_out = self.escala(nome)

        if self.programa is not None:
            op = {"op": "conv", "in": self.nome_in(q), "out": nome, "ativa": ativa,
                  "ic": q.shape[1], "ih": q.shape[2], "iw": q.shape[3],
                  "oc": acc.shape[1], "oh": acc.shape[2], "ow": acc.shape[3],
                  "k": mconv.kernel_size[0], "s": mconv.stride[0], "p": mconv.padding[0]}
            wc = wq.permute(2, 3, 1, 0).reshape(-1, wq.shape[0]).numpy().astype(np.int8)
            bc = bq.numpy().astype(np.int64)
            assert np.all(np.abs(bc) < 2**31), f"bias fora de INT32 em {nome}"
            self.pesos_c[nome] = (wc, bc.astype(np.int32))

        if not ativa:
            out = acc_scale(acc, s_in * w_sc / s_out)
            if self.programa is not None:
                op["scale"] = f32(s_in * w_sc / s_out)
                self.programa.append(op)
            return self.reg(nome, out), s_out

        if self.modo == "uma":
            out, est = isilu_mvout(acc, S, s_out)
        else:  # duas: conv -> INT8 na escala da pré-ativação -> i-SiLU
            s_mid = self.escala(nome + ".pre")
            mid = acc_scale(acc, S / s_mid)
            out, est = isilu_mvout(mid, s_mid, s_out)
            if self.programa is not None:
                op["conv_scale"] = f32(S / s_mid)
                op["s_mid"] = f32(s_mid)
                op["isilu_scale"] = f32(ALPHA * float(f32(s_mid)) ** 3 / 2.0 / s_out)
                op["s_out"] = s_out
                self.programa.append(op)
        self.conta(nome, "estouros_isilu", est)
        return self.reg(nome, out), s_out

    def soma(self, a, b, nome_a, nome_b, nome):
        """Soma residual (Bottleneck), como tiled_resadd_auto com C_scale = 1."""
        if not self.inteiro:
            y = a + b
            self.registra(nome, y)
            return y
        (qa, sa), (qb, sb) = a, b
        so = self.escala(nome)
        acc = mvin_scale(qa, sa / so) + mvin_scale(qb, sb / so)
        out = acc_scale(acc, 1.0)
        if self.programa is not None:
            self.programa.append({"op": "soma", "a": self.nome_in(qa), "b": self.nome_in(qb), "out": nome,
                                  "A_scale": f32(sa / so), "B_scale": f32(sb / so),
                                  "c": qa.shape[1], "h": qa.shape[2], "w": qa.shape[3]})
        return self.reg(nome, out), so

    def concat(self, xs, nomes, nome):
        self.uniao.une(nome, *nomes)
        if not self.inteiro:
            y = torch.cat(xs, 1)
            self.registra(nome, y)
            return y
        s = xs[0][1]
        assert all(abs(x[1] - s) < 1e-12 for x in xs), f"escalas diferentes no concat {nome}"
        out = np.concatenate([x[0] for x in xs], axis=1)
        if self.programa is not None:
            self.programa.append({"op": "concat", "ins": [self.nome_in(x[0]) for x in xs], "out": nome,
                                  "cs": [x[0].shape[1] for x in xs], "h": out.shape[2], "w": out.shape[3]})
        return self.reg(nome, out), s

    def maxpool(self, x, mp, nome_in, nome):
        self.uniao.une(nome, nome_in)
        if not self.inteiro:
            y = mp(x)
            self.registra(nome, y)
            return y
        q, s = x
        y = F.max_pool2d(torch.from_numpy(q).double(), mp.kernel_size, mp.stride, mp.padding)
        out = y.numpy().astype(np.int64)
        if self.programa is not None:
            assert (mp.kernel_size, mp.stride, mp.padding) == (5, 1, 2)
            self.programa.append({"op": "maxpool", "in": self.nome_in(q), "out": nome,
                                  "c": q.shape[1], "h": q.shape[2], "w": q.shape[3]})
        return self.reg(nome, out), s

    def upsample(self, x, up, nome_in, nome):
        self.uniao.une(nome, nome_in)
        if not self.inteiro:
            y = up(x)
            self.registra(nome, y)
            return y
        q, s = x
        y = F.interpolate(torch.from_numpy(q).double(), scale_factor=up.scale_factor, mode="nearest")
        out = y.numpy().astype(np.int64)
        if self.programa is not None:
            assert float(up.scale_factor) == 2.0
            self.programa.append({"op": "upsample", "in": self.nome_in(q), "out": nome,
                                  "c": q.shape[1], "h": q.shape[2], "w": q.shape[3]})
        return self.reg(nome, out), s

    # -- blocos da YOLOv5 ----------------------------------------------------
    def bloco_conv(self, m, x, nome):
        return self.conv(m.conv, x, nome, ativa=not isinstance(m.act, nn.Identity))

    def c3(self, m, x, i):
        a = self.bloco_conv(m.cv1, x, f"{i}.cv1")
        nome_a = f"{i}.cv1"
        for j, b in enumerate(m.m):
            h = self.bloco_conv(b.cv1, a, f"{i}.m{j}.cv1")
            y = self.bloco_conv(b.cv2, h, f"{i}.m{j}.cv2")
            if b.add:
                a = self.soma(a, y, nome_a, f"{i}.m{j}.cv2", f"{i}.m{j}")
                nome_a = f"{i}.m{j}"
            else:
                a, nome_a = y, f"{i}.m{j}.cv2"
        c = self.bloco_conv(m.cv2, x, f"{i}.cv2")
        cat = self.concat([a, c], [nome_a, f"{i}.cv2"], f"{i}.cat")
        return self.bloco_conv(m.cv3, cat, str(i)), str(i)

    def sppf(self, m, x, i):
        x1 = self.bloco_conv(m.cv1, x, f"{i}.cv1")
        y1 = self.maxpool(x1, m.m, f"{i}.cv1", f"{i}.mp1")
        y2 = self.maxpool(y1, m.m, f"{i}.mp1", f"{i}.mp2")
        y3 = self.maxpool(y2, m.m, f"{i}.mp2", f"{i}.mp3")
        cat = self.concat([x1, y1, y2, y3], [f"{i}.cv1", f"{i}.mp1", f"{i}.mp2", f"{i}.mp3"], f"{i}.cat")
        return self.bloco_conv(m.cv2, cat, str(i)), str(i)

    def cabeca(self, m, xs, i):
        if self.detect is None:
            self.detect = copy.deepcopy(m)
            self.detect.m = nn.ModuleList([nn.Identity() for _ in m.m])
            self.detect.eval()
        saidas = []
        self.saidas_int = []       # as 3 saídas INT8 da cabeça (NCHW), para o lote
        for k, (x, conv) in enumerate(zip(xs, m.m)):
            y = self.conv(conv, x, f"{i}.d{k}", ativa=False)
            if self.inteiro:
                q, s = y
                self.saidas_int.append(q)
                if self.programa is not None:
                    self.programa.append({"op": "saida", "nome": f"{i}.d{k}", "scale": f32(s),
                                          "c": q.shape[1], "h": q.shape[2], "w": q.shape[3],
                                          "stride": float(m.stride[k]),
                                          "anchors": (m.anchors[k] * m.stride[k]).tolist()})
                y = torch.from_numpy(q.astype(np.float32) * np.float32(s))
            saidas.append(y.float())
        return self.detect(saidas)

    # -- rede inteira --------------------------------------------------------
    def __call__(self, im):
        """im: tensor float [B,3,H,W] com valores 0..1 (como no val.py)."""
        if self.inteiro:
            q = np.rint(im.detach().double().numpy() * 127.0).astype(np.int64)
            self.reg("img", q)
            x = (q, S_IMG)
        else:
            x = im.float()
        nome = "img"
        saidas = []    # (valor, nome) de cada camada
        for m in self.dm.model:
            tipo = type(m).__name__
            if m.f != -1:
                if isinstance(m.f, int):
                    x, nome = saidas[m.f]
                else:
                    pares = [(x, nome) if j == -1 else saidas[j] for j in m.f]
                    x, nome = [p[0] for p in pares], [p[1] for p in pares]
            i = m.i
            if tipo == "Conv":
                x = self.bloco_conv(m, x, str(i)); nome = str(i)
            elif tipo == "C3":
                x, nome = self.c3(m, x, i)
            elif tipo == "SPPF":
                x, nome = self.sppf(m, x, i)
            elif tipo == "Upsample":
                x = self.upsample(x, m, nome, str(i)); nome = str(i)
            elif tipo == "Concat":
                x = self.concat(x, nome, str(i)); nome = str(i)
            elif tipo == "Detect":
                return self.cabeca(m, x, i)
            else:
                raise NotImplementedError(f"camada {i} do tipo {tipo} não suportada")
            saidas.append((x, nome))
        raise RuntimeError("a rede não terminou num Detect")


# ---------------------------------------------------------------------------
# Calibração
# ---------------------------------------------------------------------------

def carrega_modelo(weights):
    from models.common import DetectMultiBackend
    from utils.torch_utils import select_device
    model = DetectMultiBackend(str(weights), device=select_device("cpu"), fuse=True)
    model.eval()
    return model


def calibra(args):
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset, check_img_size, check_yaml

    model = carrega_modelo(args.weights)
    dm = model.model
    imgsz = check_img_size(args.imgsz, s=int(model.stride))
    data = check_dataset(check_yaml(args.data))
    loader = create_dataloader(data["train"], imgsz, 1, int(model.stride), pad=0.5, rect=True, workers=0)[0]

    p = Percurso(dm, "float")
    p.calibrando = True
    print(f"calibrando com {args.n} imagens ({imgsz}x{imgsz} no lado maior)...")
    with torch.no_grad():
        for k, (im, _, _, _) in enumerate(loader):
            if k >= args.n:
                break
            p(im.float() / 255.0)
            if (k + 1) % 16 == 0:
                print(f"  {k + 1}/{args.n}")

    # Garante que todo tensor registrado esteja na união (mesmo sozinho)
    for nome in p.amostras:
        p.uniao.acha(nome)
    grupos = p.uniao.grupos()

    escalas, grupo_de = {}, {}
    for raiz, nomes in grupos.items():
        vals = np.concatenate([np.concatenate(p.amostras[n]) for n in nomes if n in p.amostras]
                              + [np.array([max(p.maximos.get(n, 0.0) for n in nomes)], dtype=np.float32)])
        escalas[raiz] = find_mse_scale(vals.astype(np.float64))
        for n in nomes:
            grupo_de[n] = raiz

    pesos = {}
    for nome_mod, mod in dm.named_modules():
        if isinstance(mod, nn.Conv2d):
            _, w_sc, _ = pesos_int(mod)
            pesos[nome_mod] = w_sc

    plano = {"escalas": escalas, "grupo": grupo_de, "s_img": S_IMG, "w_sc": pesos,
             "isilu_c": isilu.SILU_C, "isilu_alpha": ALPHA, "imgsz": imgsz,
             "n_calib": args.n, "weights": str(args.weights)}
    torch.save(plano, args.plano)
    multi = {r: n for r, n in grupos.items() if len(n) > 1}
    print(f"\n{len(grupo_de)} tensores, {len(escalas)} escalas ({len(multi)} grupos com escala compartilhada)")
    for r, nomes in multi.items():
        print(f"  escala {escalas[r]:.5g}: {', '.join(sorted(nomes))}")
    print(f"\nplano salvo em {args.plano}")


# ---------------------------------------------------------------------------
# Teste numa imagem
# ---------------------------------------------------------------------------

def testa(args):
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression
    import cv2

    model = carrega_modelo(args.weights)
    dm = model.model
    plano = torch.load(args.plano, map_location="cpu", weights_only=False)
    img0 = cv2.imread(args.img)
    assert img0 is not None, f"não abri {args.img}"
    img = letterbox(img0, plano["imgsz"], stride=int(model.stride), auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1].copy()
    im = torch.from_numpy(img).float()[None] / 255.0
    nomes = model.names

    with torch.no_grad():
        ref = dm(im)[0]
        for modo in ("float", "float_isilu", "duas", "uma"):
            p = Percurso(dm, modo, plano)
            out = p(im)[0]
            dif = (out - ref).abs().max().item()
            det = non_max_suppression(out, 0.25, 0.45)[0]
            classes = [nomes[int(c)] for c in det[:, 5]] if len(det) else []
            print(f"\n[{modo}] diferença máxima da saída bruta para o PyTorch: {dif:.4g}")
            print(f"  {len(det)} detecções: {', '.join(classes)}")
            if p.inteiro:
                tot_el = sum(d.get("elementos", 0) for d in p.estat.values())
                tot_est = sum(d.get("estouros_isilu", 0) for d in p.estat.values())
                tot_acc = sum(d.get("acc_fora_int32", 0) for d in p.estat.values())
                print(f"  estouros de INT32 na i-SiLU: {tot_est} de {tot_el} ({100 * tot_est / max(tot_el, 1):.2f}%);"
                      f" acumulador fora de INT32: {tot_acc}")
                if args.camadas:
                    print("  por conv (nome, elementos, estouros i-SiLU):")
                    for n, d in p.estat.items():
                        if d.get("estouros_isilu"):
                            print(f"    {n:12s} {d['elementos']:9d} {d['estouros_isilu']:9d}")


# ---------------------------------------------------------------------------
# Gerador: yolov5n_params.h + yolov5n.c + yolov5n_esperado.txt
# ---------------------------------------------------------------------------

def cid(nome):
    return "t_" + nome.replace(".", "_")


def fl(v):
    """Literal C exato para um float32."""
    return repr(float(np.float32(v)))


def nhwc(q):
    return np.ascontiguousarray(q[0].transpose(1, 2, 0)).reshape(-1)


def soma_hash(v):
    v = v.astype(np.int64)
    idx = (np.arange(v.size, dtype=np.int64) % 251) + 1
    return int(v.sum()), int((idx * v).sum())


def vetor_c(tipo, nome, a, const=True, alinhar="row_align(1)"):
    a = np.asarray(a).reshape(-1)
    linhas = []
    for i in range(0, a.size, 32):
        linhas.append("  " + ",".join(str(int(x)) for x in a[i:i + 32]))
    c = "static const " if const else "static "
    return f"{c}{tipo} {nome}[{a.size}] {alinhar} = {{\n" + ",\n".join(linhas) + "\n};\n"


def gera(args):
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression
    import cv2

    model = carrega_modelo(args.weights)
    dm = model.model
    plano = torch.load(args.plano, map_location="cpu", weights_only=False)
    img0 = cv2.imread(args.img)
    assert img0 is not None, f"não abri {args.img}"
    img = letterbox(img0, args.imgsz, stride=int(model.stride), auto=False)[0]
    img = img.transpose((2, 0, 1))[::-1].copy()
    im = torch.from_numpy(img).float()[None] / 255.0

    p = Percurso(dm, "duas", plano)
    p.programa = []
    with torch.no_grad():
        z = p(im)[0]
    det = non_max_suppression(z, 0.25, 0.45)[0]

    saida = Path(os.path.expanduser(args.saida))
    saida.mkdir(parents=True, exist_ok=True)
    ops = p.programa

    # --- yolov5n_params.h ----------------------------------------------------
    h = ["// Gerado por yolo_int.py gera. Nao edite.", "#ifndef YOLOV5N_PARAMS_H", "#define YOLOV5N_PARAMS_H", "",
         '#include "include/gemmini_params.h"', ""]
    h.append(f"// imagem {args.img}, {args.imgsz}x{args.imgsz}, q = round(pixel/255*127)")
    h.append(vetor_c("elem_t", cid("img"), nhwc(p.tensores["img"]), const=False))  # lote: sobrescrita
    for nome, (wc, bc) in p.pesos_c.items():
        h.append(vetor_c("elem_t", "w_" + cid(nome)[2:], wc))
        h.append(vetor_c("acc_t", "b_" + cid(nome)[2:], bc, alinhar="row_align_acc(1)"))
    produzidos = []
    for op in ops:
        if op["op"] == "saida":
            continue
        nome = op["out"]
        n = p.tensores[nome].size
        h.append(f"static elem_t {cid(nome)}[{n}] row_align(1);")
        produzidos.append(nome)
    n_mid = max(op["oc"] * op["oh"] * op["ow"] for op in ops if op["op"] == "conv" and op["ativa"])
    h.append(f"static elem_t t_mid[{n_mid}] row_align(1);")
    h += ["", "#endif", ""]
    (saida / "yolov5n_params.h").write_text("\n".join(h))

    # --- yolov5n.c -----------------------------------------------------------
    silu_cpu = args.silu == "cpu"
    nome_c = "yolov5n_silucpu.c" if silu_cpu else "yolov5n.c"
    onde = "SiLU na CPU por tabela" if silu_cpu else "i-SiLU no Gemmini"
    c = [f"// {nome_c} — YOLOv5n inteira, convs no Gemmini, {onde} (gerado por yolo_int.py gera; nao edite).",
         f"// Imagem {args.img}, {args.imgsz}x{args.imgsz}. Compare a saida com yolov5n_esperado.txt (compara_yolo.py).",
         "#include <stdint.h>", "#include <stddef.h>", "#include <stdio.h>", "#include <stdlib.h>",
         '#include "include/gemmini_testutils.h"', '#include "yolov5n_params.h"', '#include "yolo_cpu.h"', "",
         "#ifndef CHECKSUMS", "#define CHECKSUMS 1", "#endif",
         "static int ck_ligado = CHECKSUMS;",
         "#define CK(nome, x, n) do { if (ck_ligado) checksum(nome, x, n); } while (0)", "",
         "static uint64_t c_conv = 0, c_isilu = 0, c_soma = 0, c_cpu = 0, c_cabeca = 0;", "",
         "@LUTS@",
         "// A rede inteira, da imagem (t_img) ate as 3 saidas da cabeca",
         "static void rede(void) {",
         "  uint64_t t0, t1;",
         f'  CK("img", {cid("img")}, {p.tensores["img"].size});']
    niveis = []
    luts = []
    for op in ops:
        t = op["op"]
        if t == "conv":
            entrada, out = cid(op["in"]), cid(op["out"])
            w, b = "w_" + out[2:], "b_" + out[2:]
            dims = f'1, {op["ih"]}, {op["iw"]}, {op["ic"]}, {op["oc"]}, {op["oh"]}, {op["ow"]}, {op["s"]}, 1, 1, {op["p"]}, {op["k"]}'
            c.append(f'  // conv {op["out"]}: {op["k"]}x{op["k"]} s{op["s"]}, {op["ic"]}->{op["oc"]} canais, {op["oh"]}x{op["ow"]}')
            if op["ativa"]:
                c.append(f"  t0 = read_cycles();")
                c.append(f"  tiled_conv_auto({dims}, false, false, false, false, false,")
                c.append(f"      {entrada}, {w}, {b}, t_mid, NO_ACTIVATION, {fl(op['conv_scale'])}, 1, 0, 0, WS);")
                c.append(f"  gemmini_fence();")
                c.append(f"  t1 = read_cycles(); c_conv += t1 - t0;")
                if silu_cpu:
                    tab, _ = isilu_mvout(np.arange(-128, 128, dtype=np.int64), op["s_mid"], op["s_out"])
                    luts.append(("lut_" + out[2:], tab))
                    c.append(f"  silu_tabela(t_mid, {out}, {op['oh'] * op['ow'] * op['oc']}, lut_{out[2:]});")
                else:
                    c.append(f"  tiled_isilu_auto({op['oh'] * op['ow']}, {op['oc']}, t_mid, {out}, {fl(op['s_mid'])}, {fl(op['isilu_scale'])}, WS);")
                c.append(f"  c_isilu += read_cycles() - t1;")
            else:
                c.append(f"  t0 = read_cycles();")
                c.append(f"  tiled_conv_auto({dims}, false, false, false, false, false,")
                c.append(f"      {entrada}, {w}, {b}, {out}, NO_ACTIVATION, {fl(op['scale'])}, 1, 0, 0, WS);")
                c.append(f"  gemmini_fence();")
                c.append(f"  c_conv += read_cycles() - t0;")
        elif t == "soma":
            out = cid(op["out"])
            c.append(f'  // soma residual {op["out"]} = {op["a"]} + {op["b"]}')
            c.append(f"  t0 = read_cycles();")
            c.append(f"  tiled_resadd_auto({op['h'] * op['w']}, {op['c']}, {fl(op['A_scale'])}, {fl(op['B_scale'])}, 1.0,")
            c.append(f"      {cid(op['a'])}, {cid(op['b'])}, {out}, false, WS);")
            c.append(f"  c_soma += read_cycles() - t0;")
        elif t == "concat":
            out = cid(op["out"])
            ctot = sum(op["cs"])
            c.append(f'  // concat {op["out"]} = {" + ".join(op["ins"])}')
            c.append(f"  t0 = read_cycles();")
            off = 0
            for nome_in, ci in zip(op["ins"], op["cs"]):
                c.append(f"  concat_nhwc({out}, {op['h']}, {op['w']}, {ctot}, {off}, {cid(nome_in)}, {ci});")
                off += ci
            c.append(f"  c_cpu += read_cycles() - t0;")
        elif t == "maxpool":
            c.append(f"  t0 = read_cycles();")
            c.append(f"  maxpool5_nhwc({cid(op['in'])}, {cid(op['out'])}, {op['h']}, {op['w']}, {op['c']});")
            c.append(f"  c_cpu += read_cycles() - t0;")
        elif t == "upsample":
            c.append(f"  t0 = read_cycles();")
            c.append(f"  upsample2_nhwc({cid(op['in'])}, {cid(op['out'])}, {op['h']}, {op['w']}, {op['c']});")
            c.append(f"  c_cpu += read_cycles() - t0;")
        elif t == "saida":
            niveis.append(op)
            continue
        if t != "saida":
            nome = op["out"]
            c.append(f'  CK("{nome}", {cid(nome)}, {p.tensores[nome].size});')

    c.append("}")
    c.append("")
    i_luts = c.index("@LUTS@")
    if silu_cpu:
        bloco = ["// SiLU na CPU: uma tabela de 256 entradas por conv, indexada pela pre-ativacao INT8 + 128.",
                 "// As tabelas sao montadas pelo gerador com o mesmo modelo bit a bit da i-SiLU (isilu.py).",
                 "static void silu_tabela(const elem_t * in, elem_t * out, size_t n, const elem_t * lut) {",
                 "  for (size_t i = 0; i < n; i++) out[i] = lut[in[i] + 128];",
                 "}"]
        for nome_l, tab in luts:
            bloco.append(vetor_c("elem_t", nome_l, tab, alinhar="").rstrip("\n"))
        bloco.append("")
        c[i_luts:i_luts + 1] = bloco
    else:
        del c[i_luts]
    n_img = p.tensores["img"].size
    c.append("#ifdef __linux__")
    c.append("// Sob o pk, a memoria e virtual e as paginas dos vetores so existem depois do primeiro acesso")
    c.append("// da CPU. Se o primeiro acesso for do Gemmini, a instrucao dele e interrompida e refeita, e")
    c.append("// uma conv pode acumular duas vezes. Por isso, antes do lote, a CPU toca todas as paginas")
    c.append("// (no Linux, os testes do Gemmini fazem o mesmo com mlockall).")
    c.append("static void toca_memoria(void) {")
    c.append("  volatile long long soma = 0;")
    vetores_rw = [(cid(n), p.tensores[n].size) for n in produzidos] + [("t_mid", n_mid), (cid("img"), p.tensores["img"].size)]
    for nome_v, n in vetores_rw:
        c.append(f"  for (size_t i = 0; i < {n}; i += 4096) ((volatile elem_t *){nome_v})[i] = 0;")
        c.append(f"  ((volatile elem_t *){nome_v})[{n - 1}] = 0;")
    for nome_conv, (wc, bc) in p.pesos_c.items():
        base = cid(nome_conv)[2:]
        c.append(f"  for (size_t i = 0; i < {wc.size}; i += 4096) soma += ((volatile const elem_t *)w_{base})[i];")
        c.append(f"  soma += ((volatile const elem_t *)w_{base})[{wc.size - 1}];")
        c.append(f"  for (size_t i = 0; i < {bc.size}; i += 1024) soma += ((volatile const acc_t *)b_{base})[i];")
        c.append(f"  soma += ((volatile const acc_t *)b_{base})[{bc.size - 1}];")
    c.append("  (void)soma;")
    c.append("}")
    c.append("")
    c.append("// Lote (rodando sob o pk): le imagens INT8 seguidas de um arquivo e imprime, para cada")
    c.append("// uma, a soma e o hash das 3 saidas da cabeca: \"I k s0 h0 s1 h1 s2 h2\".")
    c.append("static int lote(const char * arquivo, int max) {")
    c.append('  FILE * f = fopen(arquivo, "rb");')
    c.append('  if (!f) { printf("nao abri %s\\n", arquivo); return 1; }')
    c.append("  ck_ligado = 0;")
    c.append("  toca_memoria();")
    c.append("  int k = 0;")
    c.append(f"  while (k < max && fread({cid('img')}, 1, {n_img}, f) == {n_img}) {{")
    c.append("    rede();")
    c.append('    printf("I %d", k);')
    for nv in niveis:
        nome = cid(nv["nome"])
        c.append(f"    {{ long long s = 0, h = 0; for (size_t i = 0; i < {nv['h'] * nv['w'] * nv['c']}; i++) "
                 f"{{ s += {nome}[i]; h += (long long)((i % 251) + 1) * {nome}[i]; }} printf(\" %lld %lld\", s, h); }}")
    c.append('    printf("\\n");')
    c.append("    k++;")
    c.append("  }")
    c.append("  fclose(f);")
    c.append('  printf("imagens: %d\\n", k);')
    c.append("  return 0;")
    c.append("}")
    c.append("#endif")
    c.append("")
    c.append("int main(int argc, char ** argv) {")
    c.append("  gemmini_flush(0);")
    c.append("#ifdef __linux__")
    c.append("  if (argc > 1) exit(lote(argv[1], argc > 2 ? atoi(argv[2]) : 1000000));")
    c.append("#endif")
    c.append("  uint64_t t0;")
    c.append("  rede();")
    c.append(f"  static const nivel_t niveis[{len(niveis)}] = {{")
    for nv in niveis:
        a = nv["anchors"]
        c.append(f"    {{{cid(nv['nome'])}, {nv['h']}, {nv['w']}, {fl(nv['scale'])}, {fl(nv['stride'])}, "
                 f"{{{{{fl(a[0][0])}, {fl(a[0][1])}}}, {{{fl(a[1][0])}, {fl(a[1][1])}}}, {{{fl(a[2][0])}, {fl(a[2][1])}}}}}}},")
    c.append("  };")
    c.append("  t0 = read_cycles();")
    c.append(f"  int n_det = yolo_decode_nms(niveis, {len(niveis)}, 0.25f, 0.45f);")
    c.append("  c_cabeca += read_cycles() - t0;")
    c.append('  printf("deteccoes: %d\\n", n_det);')
    c.append("  uint64_t total = c_conv + c_isilu + c_soma + c_cpu + c_cabeca;")
    c.append('  printf("ciclos: total %llu\\n", total);')
    c.append('  printf("  conv (Gemmini)          %llu\\n", c_conv);')
    rotulo = "SiLU (CPU, tabela)     " if silu_cpu else "i-SiLU (Gemmini, mvout)"
    c.append(f'  printf("  {rotulo} %llu\\n", c_isilu);')
    c.append('  printf("  somas residuais         %llu\\n", c_soma);')
    c.append('  printf("  concat/maxpool/upsample %llu\\n", c_cpu);')
    c.append('  printf("  cabeca + NMS (CPU)      %llu\\n", c_cabeca);')
    c.append("  exit(0);")
    c.append("}")
    (saida / nome_c).write_text("\n".join(c) + "\n")

    # --- esperado -------------------------------------------------------------
    e = []
    s0, h0 = soma_hash(nhwc(p.tensores["img"]))
    e.append(f"T img {s0} {h0}")
    for nome in produzidos:
        sm, hs = soma_hash(nhwc(p.tensores[nome]))
        e.append(f"T {nome} {sm} {hs}")
    for d in det.tolist():
        x1, y1, x2, y2, conf, cls = d
        e.append(f"D {int(cls)} {int(round(conf * 1000))} {int(round(x1 * 10))} {int(round(y1 * 10))} "
                 f"{int(round(x2 * 10))} {int(round(y2 * 10))}")
    e.append(f"deteccoes: {len(det)}")
    (saida / "yolov5n_esperado.txt").write_text("\n".join(e) + "\n")

    nomes = model.names
    print(f"{len(ops)} operações, {len(p.pesos_c)} convs, {len(produzidos)} tensores")
    print(f"detecções do modelo NumPy ({len(det)}): {', '.join(nomes[int(x)] for x in det[:, 5])}")
    tam = sum(f.stat().st_size for f in saida.glob("yolov5n*"))
    print(f"arquivos em {saida}: yolov5n_params.h, {nome_c}, yolov5n_esperado.txt ({tam / 1e6:.1f} MB)")

# ---------------------------------------------------------------------------
# Lote: várias imagens do coco128 para o Spike (sob o pk) + o que o modelo espera
# ---------------------------------------------------------------------------

def lote(args):
    from utils.augmentations import letterbox
    from utils.general import check_dataset, check_yaml
    import cv2

    model = carrega_modelo(args.weights)
    dm = model.model
    plano = torch.load(args.plano, map_location="cpu", weights_only=False)
    data = check_dataset(check_yaml(args.data))
    pasta = Path(data["train"])
    if pasta.is_file():
        raise SystemExit(f"esperava uma pasta de imagens em data['train'], achei o arquivo {pasta}")
    arquivos = sorted(f for f in pasta.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png"))[: args.n]
    saida = Path(os.path.expanduser(args.saida))
    saida.mkdir(parents=True, exist_ok=True)

    p = Percurso(dm, "duas", plano)
    linhas = []
    with open(saida / "imagens.bin", "wb") as fb, torch.no_grad():
        for k, arq in enumerate(arquivos):
            img0 = cv2.imread(str(arq))
            img = letterbox(img0, args.imgsz, stride=int(model.stride), auto=False)[0]
            img = img.transpose((2, 0, 1))[::-1].copy()
            im = torch.from_numpy(img).float()[None] / 255.0
            p(im)
            q_img = np.rint(im.double().numpy() * 127.0).astype(np.int64)
            fb.write(nhwc(q_img).astype(np.int8).tobytes())
            partes = [f"I {k}"]
            for q in p.saidas_int:
                sm, hs = soma_hash(nhwc(q))
                partes.append(f"{sm} {hs}")
            linhas.append(" ".join(partes) + f"  # {arq.name}")
            if (k + 1) % 16 == 0:
                print(f"  {k + 1}/{len(arquivos)}")
    linhas.append(f"imagens: {len(arquivos)}")
    (saida / "lote_esperado.txt").write_text("\n".join(linhas) + "\n")
    tam = (saida / "imagens.bin").stat().st_size
    print(f"{len(arquivos)} imagens {args.imgsz}x{args.imgsz} em {saida / 'imagens.bin'} ({tam / 1e6:.1f} MB)")
    print(f"saídas esperadas em {saida / 'lote_esperado.txt'}")
    print(f"o yolov5n.c precisa ter sido gerado com --imgsz {args.imgsz}")

# ---------------------------------------------------------------------------
# Para o val.py
# ---------------------------------------------------------------------------

def instala(model, caminho_plano, modo="duas"):
    """Troca o forward do modelo (DetectMultiBackend) pela rede percorrida aqui."""
    plano = torch.load(os.path.expanduser(caminho_plano), map_location="cpu", weights_only=False)
    p = Percurso(model.model, modo, plano)
    model.model.forward = lambda x, *a, **k: p(x)
    print(f"yolo_int: modo '{modo}', plano {caminho_plano}")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibra")
    c.add_argument("--weights", default="yolov5n.pt")
    c.add_argument("--data", default="data/coco128.yaml")
    c.add_argument("--n", type=int, default=64)
    c.add_argument("--imgsz", type=int, default=640)
    c.add_argument("--plano", default=str(PLANO_PADRAO))
    t = sub.add_parser("testa")
    t.add_argument("--weights", default="yolov5n.pt")
    t.add_argument("--img", default="data/images/bus.jpg")
    t.add_argument("--plano", default=str(PLANO_PADRAO))
    t.add_argument("--camadas", action="store_true", help="mostra os estouros por conv")
    g = sub.add_parser("gera")
    g.add_argument("--weights", default="yolov5n.pt")
    g.add_argument("--img", default="data/images/bus.jpg")
    g.add_argument("--imgsz", type=int, default=320)
    g.add_argument("--plano", default=str(PLANO_PADRAO))
    g.add_argument("--saida", default=str(AQUI / "gerado"))
    g.add_argument("--silu", choices=("gemmini", "cpu"), default="gemmini",
                   help="onde fazer a SiLU: gemmini (i-SiLU, yolov5n.c) ou cpu (tabela, yolov5n_silucpu.c)")
    lo = sub.add_parser("lote")
    lo.add_argument("--weights", default="yolov5n.pt")
    lo.add_argument("--data", default="data/coco128.yaml")
    lo.add_argument("--n", type=int, default=128)
    lo.add_argument("--imgsz", type=int, default=640)
    lo.add_argument("--plano", default=str(PLANO_PADRAO))
    lo.add_argument("--saida", default=str(AQUI / "gerado"))
    args = ap.parse_args()
    {"calibra": calibra, "testa": testa, "gera": gera, "lote": lote}[args.cmd](args)


if __name__ == "__main__":
    main()

# Linhas para o val.py (logo depois de "model = DetectMultiBackend(...)", junto do bloco ISILU):
#
#    if os.getenv("QINT"):
#        sys.path.insert(0, str(Path.home() / "isilu"))
#        from yolo_int import instala
#        instala(model, os.getenv("QINT"), os.getenv("QMODO", "duas"))
