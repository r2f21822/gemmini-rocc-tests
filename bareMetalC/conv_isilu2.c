// conv_isilu2.c — convolucao + i-SiLU em dois passos, com escalas realistas (tarefa Y3).
//
// Escalas parecidas com as da YOLOv5n quantizada: o acumulador da conv tem escala
// S = s_in * w_sc ~ 1e-4. Nessa escala, a i-SiLU direto no acumulador (um passo)
// estoura INT32. O teste:
//   1) roda a conv + i-SiLU em dois passos (tiled_conv_auto_isilu2) no Gemmini e na CPU
//      e exige que sejam iguais elemento por elemento;
//   2) roda tambem o jeito de um passo (tiled_conv_auto_isilu) e conta quantas saidas
//      ficam longe das de dois passos, para mostrar o estouro.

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
#define KERNEL 3
#define STRIDE 1
#define PADDING 1
#define OUT_DIM ((IN_DIM + 2*PADDING - KERNEL) / STRIDE + 1)

// Escalas (x real = q * escala)
#define S_IN  0.05            // entrada INT8 em +-40 -> +-2
#define W_SC  0.002           // pesos INT8 em +-127 -> +-0,25
#define S_ACC (S_IN * W_SC)   // 1e-4: escala do acumulador da conv
#define S_MID (8.0 / 127.0)   // pre-ativacao em INT8 (+-8)
#define S_OUT 0.05            // saida da i-SiLU em INT8

#define N_IN  (BATCH * IN_DIM * IN_DIM * IN_CH)
#define N_W   (KERNEL * KERNEL * IN_CH * OUT_CH)
#define N_OUT (BATCH * OUT_DIM * OUT_DIM * OUT_CH)

static elem_t input[N_IN] row_align(1);
static elem_t weights[N_W] row_align(1);
static acc_t bias[OUT_CH] row_align_acc(1);
static elem_t mid[N_OUT] row_align(1);
static elem_t out_gemmini[N_OUT] row_align(1);
static elem_t out_cpu[N_OUT] row_align(1);
static elem_t out_um_passo[N_OUT] row_align(1);

int main() {
#ifndef BAREMETAL
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    perror("mlockall failed");
    exit(1);
  }
#endif

  gemmini_flush(0);

  for (int i = 0; i < N_IN; i++) input[i] = (rand() % 81) - 40;
  for (int i = 0; i < N_W; i++) weights[i] = (rand() % 255) - 127;
  for (int i = 0; i < OUT_CH; i++) bias[i] = (rand() % 4001) - 2000;

  const acc_scale_t conv_scale  = S_ACC / S_MID;
  const acc_scale_t s_mid       = S_MID;
  const acc_scale_t isilu_scale = ISILU_ALPHA * S_MID * S_MID * S_MID / 2.0 / S_OUT;

  acc_t qb, qc;
  isilu_consts(s_mid, &qb, &qc);
  printf("CONSTS %d %d\n", qb, qc);

  // Dois passos: CPU e Gemmini
  tiled_conv_auto_isilu2(BATCH, IN_DIM, IN_DIM, IN_CH, OUT_CH, OUT_DIM, OUT_DIM,
      STRIDE, PADDING, KERNEL, input, weights, bias, mid, out_cpu,
      conv_scale, s_mid, isilu_scale, CPU);
  tiled_conv_auto_isilu2(BATCH, IN_DIM, IN_DIM, IN_CH, OUT_CH, OUT_DIM, OUT_DIM,
      STRIDE, PADDING, KERNEL, input, weights, bias, mid, out_gemmini,
      conv_scale, s_mid, isilu_scale, WS);
  gemmini_fence();

  int erros = 0, mn = 127, mx = -128;
  for (int i = 0; i < N_OUT; i++) {
    if (out_cpu[i] < mn) mn = out_cpu[i];
    if (out_cpu[i] > mx) mx = out_cpu[i];
    if (out_gemmini[i] != out_cpu[i]) {
      if (erros < 10)
        printf("  DIFERENTE i=%d gemmini=%d cpu=%d\n", i, out_gemmini[i], out_cpu[i]);
      erros++;
    }
  }
  printf("dois passos: saida %dx%dx%d, faixa [%d, %d], diferencas Gemmini x CPU %d de %d\n",
      OUT_DIM, OUT_DIM, OUT_CH, mn, mx, erros, N_OUT);
  printf("  primeiros (Gemmini/CPU):");
  for (int i = 0; i < 8; i++) printf(" %d/%d", out_gemmini[i], out_cpu[i]);
  printf("\n");

  // Um passo (so para mostrar o estouro): i-SiLU direto no acumulador, escala S_ACC
  const acc_scale_t um_scale = ISILU_ALPHA * S_ACC * S_ACC * S_ACC / 2.0 / S_OUT;
  tiled_conv_auto_isilu(BATCH, IN_DIM, IN_DIM, IN_CH, OUT_CH, OUT_DIM, OUT_DIM,
      STRIDE, PADDING, KERNEL, input, weights, bias, out_um_passo,
      um_scale, S_ACC, WS);
  gemmini_fence();
  int longe = 0;
  for (int i = 0; i < N_OUT; i++) {
    int d = out_um_passo[i] - out_cpu[i];
    if (d > 2 || d < -2) longe++;
  }
  printf("um passo: %d de %d saidas a mais de 2 passos da resposta certa\n", longe, N_OUT);
  printf("  primeiros (um passo/dois passos):");
  for (int i = 0; i < 8; i++) printf(" %d/%d", out_um_passo[i], out_cpu[i]);
  printf("\n");

  if (erros) {
    printf("FAIL\n");
    exit(1);
  }
  printf("PASS\n");
  exit(0);
}
