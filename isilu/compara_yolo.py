"""compara_yolo.py — compara a saida do yolov5n no Spike com o modelo NumPy (yolov5n_esperado.txt).

Uso:
    python compara_yolo.py yolov5n.log ~/isilu/gerado/yolov5n_esperado.txt

Confere, na ordem em que a rede calcula:
  - cada tensor (linhas "T nome soma hash"): tem de ser igual bit a bit;
  - as deteccoes (linhas "D classe conf x1 y1 x2 y2"): mesma classe e caixas quase
    iguais (a cabeca roda em float, entao pode haver diferencas pequenas de arredondamento).
"""

import sys


def le(caminho):
    tens, dets = {}, []
    ordem = []
    with open(caminho, errors="replace") as f:
        for linha in f:
            p = linha.split()
            if len(p) == 4 and p[0] == "T":
                tens[p[1]] = (int(p[2]), int(p[3]))
                ordem.append(p[1])
            elif len(p) == 7 and p[0] == "D":
                dets.append(tuple(int(x) for x in p[1:]))
    return tens, ordem, dets


def iou(a, b):
    x1, y1 = max(a[2], b[2]), max(a[3], b[3])
    x2, y2 = min(a[4], b[4]), min(a[5], b[5])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[4] - a[2]) * (a[5] - a[3]) + (b[4] - b[2]) * (b[5] - b[3]) - inter
    return inter / ua if ua > 0 else 0


t_spike, _, d_spike = le(sys.argv[1])
t_esp, ordem, d_esp = le(sys.argv[2])

faltando = [n for n in ordem if n not in t_spike]
diferentes = [n for n in ordem if n in t_spike and t_spike[n] != t_esp[n]]
iguais = len(ordem) - len(faltando) - len(diferentes)
print(f"Tensores: {iguais} de {len(ordem)} iguais bit a bit")
if diferentes:
    print(f"  primeiro diferente (na ordem da rede): {diferentes[0]}")
    print(f"    Spike {t_spike[diferentes[0]]}  NumPy {t_esp[diferentes[0]]}")
    print(f"  todos os diferentes: {', '.join(diferentes)}")
if faltando:
    print(f"  sem saida no log do Spike (o programa parou antes?): {faltando[0]} e mais {len(faltando) - 1}")

print(f"\nDeteccoes: Spike {len(d_spike)}, NumPy {len(d_esp)}")
usadas = set()
casadas = 0
for e in d_esp:
    melhor, k_melhor = 0, None
    for k, s in enumerate(d_spike):
        if k in usadas or s[0] != e[0]:
            continue
        v = iou(e, s)
        if v > melhor:
            melhor, k_melhor = v, k
    if k_melhor is not None and melhor > 0.9:
        usadas.add(k_melhor)
        casadas += 1
        s = d_spike[k_melhor]
        print(f"  classe {e[0]:2d}: conf NumPy {e[1] / 1000:.3f} Spike {s[1] / 1000:.3f}, IoU {melhor:.3f}")
    else:
        print(f"  classe {e[0]:2d}: conf {e[1] / 1000:.3f} SEM PAR no Spike")
for k, s in enumerate(d_spike):
    if k not in usadas:
        print(f"  classe {s[0]:2d}: conf {s[1] / 1000:.3f} so no Spike")

ok = not diferentes and not faltando and casadas == len(d_esp) == len(d_spike)
print("\nSpike == modelo NumPy:", "SIM" if ok else "NAO")
