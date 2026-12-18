// isilu_acc.c — i-SiLU direto no acumulador (projeto YOLO no Gemmini, tarefa Y2).
//
// Carrega no acumulador do Gemmini 4096 valores conhecidos de q (de -2048 a 2047),
// tira com mvout no modo IGELU com as constantes da SiLU e compara cada saida com
// a referencia de CPU (scale_and_sat com ISILU).
//
// Tambem imprime uma linha "Q <q> <saida>" por valor, para conferir bit a bit com o
// modelo NumPy (isilu.py) usando o compara_spike.py.

#include <stdint.h>
#include <stddef.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"

#define N 16                 // 16 blocos de DIM x DIM = 4096 valores (com DIM = 16)
#define Q_MIN (-(N*DIM*DIM)/2)

// Escala de entrada: o acumulador q representa x = q * IN_SCALE  (q = +-2048 -> x = +-20,5)
#define IN_SCALE 0.01
// Passo da saida INT8: 127 * 0,16 = 20,3
#define OUT_STEP 0.16
// Escala do mvout: o polinomio vale x*SiLU(x) * 2/(alfa*S^3); isto o leva para passos de OUT_STEP
#define OUT_SCALE (ISILU_ALPHA * IN_SCALE * IN_SCALE * IN_SCALE / 2.0 / OUT_STEP)

#if (N*DIM) > ACC_ROWS
#error not enough accumulator space
#endif

int main() {
#ifndef BAREMETAL
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    perror("mlockall failed");
    exit(1);
  }
#endif

  gemmini_flush(0);

  static acc_t In[N][DIM][DIM] row_align_acc(1);
  static elem_t Out[N][DIM][DIM] row_align(1);
  static elem_t Gold[N][DIM][DIM];

  // q = Q_MIN, Q_MIN+1, ..., em ordem
  for (size_t n = 0; n < N; ++n)
    for (size_t i = 0; i < DIM; ++i)
      for (size_t j = 0; j < DIM; ++j)
        In[n][i][j] = Q_MIN + (acc_t)((n * DIM + i) * DIM + j);

  // Referencia de CPU (a mesma funcao que os testes tiled usam)
  for (size_t n = 0; n < N; ++n)
    for (size_t i = 0; i < DIM; ++i)
      for (size_t j = 0; j < DIM; ++j)
        Gold[n][i][j] = scale_and_sat(In[n][i][j], ISILU, OUT_SCALE, IN_SCALE);

  // Gemmini: modo IGELU (3) com as constantes da SiLU
  acc_t qb, qc;
  isilu_consts(IN_SCALE, &qb, &qc);
  printf("CONSTS %d %d\n", qb, qc);

  const uint32_t acc_addr = 1 << (ADDR_LEN-1);
  gemmini_config_ld(DIM*sizeof(acc_t));
  gemmini_config_ex(0, 0, 0);
  gemmini_extended_config_st(DIM*sizeof(elem_t), IGELU, OUT_SCALE);  // primeiro o config_st...
  gemmini_config_norm(0, 0, 0, 0, 0, qb, qc);                        // ...depois qb e qc

  for (size_t n = 0; n < N; ++n) {
    gemmini_mvin(In[n], acc_addr + n*DIM);
    gemmini_mvout(Out[n], acc_addr + n*DIM);
  }
  gemmini_fence();

  int erros = 0;
  for (size_t n = 0; n < N; ++n)
    for (size_t i = 0; i < DIM; ++i)
      for (size_t j = 0; j < DIM; ++j) {
        printf("Q %d %d\n", In[n][i][j], Out[n][i][j]);
        if (Out[n][i][j] != Gold[n][i][j]) {
          if (erros < 10)
            printf("DIFERENTE q=%d gemmini=%d cpu=%d\n", In[n][i][j], Out[n][i][j], Gold[n][i][j]);
          erros++;
        }
      }

  printf("Diferencas Gemmini x CPU: %d de %d\n", erros, N*DIM*DIM);
  if (erros) exit(1);
  printf("PASS\n");
  exit(0);
}
