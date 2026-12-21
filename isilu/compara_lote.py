"""compara_lote.py — compara o lote de imagens rodado no Spike com o modelo NumPy.

Uso:
    python compara_lote.py lote.log ~/isilu/gerado/lote_esperado.txt

Cada linha "I k s0 h0 s1 h1 s2 h2" tem a soma e o hash das 3 saídas da cabeça da YOLO
para a imagem k. Se as 3 saídas são iguais, as detecções (e portanto o mAP) também são.
"""

import sys


def le(caminho):
    d, nomes = {}, {}
    with open(caminho, errors="replace") as f:
        for linha in f:
            texto, _, comentario = linha.partition("#")
            p = texto.split()
            if len(p) == 8 and p[0] == "I":
                d[int(p[1])] = tuple(int(x) for x in p[2:])
                nomes[int(p[1])] = comentario.strip()
    return d, nomes


spike, _ = le(sys.argv[1])
esperado, nomes = le(sys.argv[2])

iguais = [k for k in esperado if spike.get(k) == esperado[k]]
diferentes = [k for k in esperado if k in spike and spike[k] != esperado[k]]
faltando = [k for k in esperado if k not in spike]

print(f"Imagens no modelo: {len(esperado)}; no log do Spike: {len(spike)}")
print(f"Iguais bit a bit (as 3 saídas da cabeça): {len(iguais)} de {len(esperado)}")
for k in diferentes[:10]:
    print(f"  DIFERENTE imagem {k} ({nomes.get(k, '')}): Spike {spike[k]} modelo {esperado[k]}")
if faltando:
    print(f"  sem resultado no Spike: {len(faltando)} imagens (a primeira é {faltando[0]}); o Spike parou antes?")

ok = len(iguais) == len(esperado) > 0
print("\nGemmini (Spike) == modelo NumPy em todas as imagens:", "SIM" if ok else "NAO")
