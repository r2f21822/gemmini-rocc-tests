"""isilu.py — modelo em NumPy da ativação do Gemmini (i-GELU / i-SiLU).

Reproduz, bit a bit, o que a referência de CPU do gemmini.h (scale_and_sat) e o
Spike (apply_igelu) calculam para cada elemento do acumulador:

    acumulador q (INT32) --> q * (q_erf + q1) (INT32) --> ACC_SCALE (float32,
    arredonda para o par mais próximo) --> satura em INT8

Também traz as versões em ponto flutuante (sem inteiros) para medir o erro da
aproximação contra a SiLU / GELU verdadeiras.
"""

import numpy as np

# Constantes reajustadas para a SiLU (do documento do projeto)
SILU_C, SILU_ALPHA = 4.93, -0.0310


# ---------------------------------------------------------------------------
# Constantes inteiras qb, qc, q1 (imitam os tipos do C: float32, double, corte)
# ---------------------------------------------------------------------------

def _trunc_to_int32(v):
    """Conversão C de double/float para int32: corta a parte fracionária."""
    return int(np.trunc(v))


def consts_gelu(bert_scale):
    """Ramo IGELU de scale_and_sat, com as mesmas operações em float32/double."""
    S = np.float32(bert_scale)
    sqrt_2 = np.float32(1.41421356237)
    t = np.float32(S / sqrt_2)                       # S/sqrt_2 em float
    S_erf = np.float32((-0.2888 * float(t)) * float(t))
    q1 = _trunc_to_int32(np.float32(1) / S_erf)      # 1 / S_erf em float
    qb = _trunc_to_int32(-1.769 / float(t))          # double
    qc = _trunc_to_int32(1.0 / ((-0.2888 * float(t)) * float(t)))
    return qb, qc, q1


def consts_silu(S, c=SILU_C, alpha=SILU_ALPHA):
    """Forma geral qb = -c/S, qc = 1/(alpha*S^2), como em isilu_ref.c."""
    s = float(np.float32(S))
    qb = _trunc_to_int32(-c / s)
    qc = _trunc_to_int32(1.0 / ((alpha * s) * s))
    return qb, qc, qc


# ---------------------------------------------------------------------------
# O circuito: polinômio inteiro + escala + saturação
# ---------------------------------------------------------------------------

def poly_int(q, qb, qc, q1):
    """q * (q_erf + q1) em INT32. Devolve (resultado, quantos estouraram INT32)."""
    q = np.asarray(q, dtype=np.int64)
    q_sign = np.where(q < 0, -1, 1)
    q_clipped = np.minimum(np.abs(q), -qb)
    q_poly = (q_clipped + qb) ** 2 + qc
    q_erf = q_sign * q_poly
    full = q * (q_erf + q1)                          # em int64, sem estouro
    overflow = int(np.count_nonzero((full > 2**31 - 1) | (full < -2**31)))
    return full.astype(np.int32), overflow           # astype faz o "wrap" do C


def acc_scale(x, scale):
    """ACC_SCALE + saturação: float32(x) * float32(scale), par mais próximo, INT8."""
    y = np.float32(np.asarray(x, dtype=np.int32)) * np.float32(scale)
    y = np.rint(y)                                   # arredonda para o par mais próximo
    return np.clip(y, -128, 127).astype(np.int8)


def gemmini_act(q, consts, scale):
    """Saída INT8 do Gemmini para cada q, dadas as constantes (qb, qc, q1)."""
    y, overflow = poly_int(q, *consts)
    return acc_scale(y, scale), overflow


def out_scale(S, alpha, S_out):
    """Escala para que a saída INT8 represente o valor real com passo S_out.

    O polinômio devolve q*(q_erf+q1), e o valor real é esse número vezes
    alpha*S^3/2 (para o i-GELU, alpha = -0.2888/2). Dividindo por S_out, cai em INT8.
    """
    return alpha * S**3 / 2 / S_out


# ---------------------------------------------------------------------------
# Versões em ponto flutuante, para medir o erro da aproximação
# ---------------------------------------------------------------------------

def silu(x):
    return x / (1 + np.exp(-x))


def L(x, c, alpha):
    return np.sign(x) * (alpha * (np.minimum(np.abs(x), c) - c) ** 2 + 1)


def isilu_float(x, c=SILU_C, alpha=SILU_ALPHA):
    """i-SiLU sem inteiros: x * (1 + L(x)) / 2."""
    return x * (1 + L(x, c, alpha)) / 2
