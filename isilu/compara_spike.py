"""compara_spike.py — confere a saída do isilu_acc (Spike) contra o modelo NumPy (isilu.py).

Uso (no ambiente com numpy, na pasta onde está o isilu.py):
    spike --extension=gemmini isilu_acc-baremetal > isilu_acc.log
    python3 compara_spike.py isilu_acc.log

As constantes abaixo têm de ser as mesmas do bareMetalC/isilu_acc.c.
"""

import sys
import numpy as np
import isilu

IN_SCALE = 0.01   # IN_SCALE do isilu_acc.c
OUT_STEP = 0.16   # OUT_STEP do isilu_acc.c
# OUT_SCALE do isilu_acc.c: calculado em double, na mesma ordem, e passado como float
OUT_SCALE = np.float32(isilu.SILU_ALPHA * IN_SCALE * IN_SCALE * IN_SCALE / 2.0 / OUT_STEP)

consts_c, qs, outs = None, [], []
with open(sys.argv[1], errors="replace") as f:
    for linha in f:
        partes = linha.split()
        if partes[:1] == ["CONSTS"]:
            consts_c = (int(partes[1]), int(partes[2]))
        elif partes[:1] == ["Q"] and len(partes) == 3:
            qs.append(int(partes[1]))
            outs.append(int(partes[2]))

if consts_c is None or not qs:
    sys.exit("Não achei as linhas CONSTS / Q no log. O teste rodou até o fim?")

q = np.array(qs)
saida_spike = np.array(outs)
qb, qc, _ = isilu.consts_silu(IN_SCALE)
saida_numpy, estouros = isilu.gemmini_act(q, (qb, qc, qc), OUT_SCALE)

print(f"Constantes: Spike qb={consts_c[0]} qc={consts_c[1]}   NumPy qb={qb} qc={qc}   "
      f"{'iguais' if consts_c == (qb, qc) else 'DIFERENTES'}")
print(f"Valores comparados: {len(q)} (q de {q.min()} a {q.max()}), estouros INT32 no modelo: {estouros}")

dif = np.flatnonzero(saida_numpy != saida_spike)
print(f"Saídas diferentes: {len(dif)}")
for k in dif[:10]:
    print(f"  q={q[k]}  spike={saida_spike[k]}  numpy={saida_numpy[k]}")

ok = consts_c == (qb, qc) and len(dif) == 0
print("\nSpike == modelo NumPy, bit a bit:", "SIM" if ok else "NÃO")
sys.exit(0 if ok else 1)
