// conv_isilu.c — convolucao + i-SiLU no Gemmini (projeto YOLO no Gemmini, tarefa Y3).
//
// Roda tres convolucoes com os formatos que aparecem na YOLOv5n:
//   A: 3x3, stride 1, padding 1   (blocos C3)
//   B: 3x3, stride 2, padding 1   (reducao de resolucao)
//   C: 1x1, stride 1, padding 0   (convs 1x1 dos blocos C3)
// Cada uma com tiled_conv_auto_isilu no Gemmini (WS) e na CPU, e compara elemento
// por elemento. Os numeros de canais nao sao multiplos de DIM, para testar as bordas.

#include <stdint.h>
#include <stddef.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"

#define BATCH 1
#define IN_DIM 17
#define IN_CH 18
#define OUT_CH 19

// Escala do acumulador: x = q * IN_SCALE (q tipico de algumas dezenas)
#define IN_SCALE 0.1
// Passo da saida INT8 (127 * 0,05 = 6,35)
#define OUT_STEP 0.05
#define OUT_SCALE (ISILU_ALPHA * IN_SCALE * IN_SCALE * IN_SCALE / 2.0 / OUT_STEP)

#define MAX_K 3
#define MAX_IN  (BATCH * IN_DIM * IN_DIM * IN_CH)
#define MAX_W   (MAX_K * MAX_K * IN_CH * OUT_CH)
#define MAX_OUT (BATCH * IN_DIM * IN_DIM * OUT_CH)

static elem_t input[MAX_IN] row_align(1);
static elem_t weights[MAX_W] row_align(1);
static acc_t bias[OUT_CH] row_align_acc(1);
static elem_t out_gemmini[MAX_OUT] row_align(1);
static elem_t out_cpu[MAX_OUT] row_align(1);

static int roda(const char * nome, int kernel, int stride, int padding) {
  const int out_dim = (IN_DIM + 2*padding - kernel) / stride + 1;
  const int n_out = BATCH * out_dim * out_dim * OUT_CH;

  // Pesos no formato [krow][kcol][kch][och], o mesmo para Gemmini e CPU
  for (int i = 0; i < kernel*kernel*IN_CH*OUT_CH; i++)
    weights[i] = (rand() % 5) - 2;
  for (int i = 0; i < OUT_CH; i++)
    bias[i] = (rand() % 41) - 20;

  tiled_conv_auto_isilu(BATCH, IN_DIM, IN_DIM, IN_CH,
      OUT_CH, out_dim, out_dim,
      stride, padding, kernel,
      input, weights, bias, out_cpu,
      OUT_SCALE, IN_SCALE, CPU);

  tiled_conv_auto_isilu(BATCH, IN_DIM, IN_DIM, IN_CH,
      OUT_CH, out_dim, out_dim,
      stride, padding, kernel,
      input, weights, bias, out_gemmini,
      OUT_SCALE, IN_SCALE, WS);
  gemmini_fence();

  int erros = 0, mn = 127, mx = -128;
  for (int i = 0; i < n_out; i++) {
    if (out_cpu[i] < mn) mn = out_cpu[i];
    if (out_cpu[i] > mx) mx = out_cpu[i];
    if (out_gemmini[i] != out_cpu[i]) {
      if (erros < 10)
        printf("  DIFERENTE i=%d gemmini=%d cpu=%d\n", i, out_gemmini[i], out_cpu[i]);
      erros++;
    }
  }

  printf("%s: k=%d s=%d p=%d saida %dx%dx%d, faixa da saida [%d, %d], diferencas %d de %d\n",
      nome, kernel, stride, padding, out_dim, out_dim, OUT_CH, mn, mx, erros, n_out);
  printf("  primeiros (Gemmini/CPU):");
  for (int i = 0; i < 8; i++)
    printf(" %d/%d", out_gemmini[i], out_cpu[i]);
  printf("\n");

  return erros;
}

int main() {
#ifndef BAREMETAL
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    perror("mlockall failed");
    exit(1);
  }
#endif

  gemmini_flush(0);

  acc_t qb, qc;
  isilu_consts(IN_SCALE, &qb, &qc);
  printf("CONSTS %d %d\n", qb, qc);

  for (int i = 0; i < MAX_IN; i++)
    input[i] = (rand() % 5) - 2;

  int erros = 0;
  erros += roda("A", 3, 1, 1);
  erros += roda("B", 3, 2, 1);
  erros += roda("C", 1, 1, 0);

  if (erros) {
    printf("FAIL\n");
    exit(1);
  }
  printf("PASS\n");
  exit(0);
}
