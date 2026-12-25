// conv_isilu_ciclos.c — ciclos de uma camada conv + SiLU (tarefa Y3).
//
// A: conv no Gemmini + i-SiLU no Gemmini (dois passos: tiled_conv_auto_isilu2)
// B: conv no Gemmini + SiLU na CPU por tabela de 256 entradas (entrada INT8)
// C: conv no Gemmini + i-SiLU na CPU (mesma formula inteira, scale_and_sat)
// A tabela e montada com scale_and_sat, entao A, B e C tem de ser iguais bit a bit.
// Ciclos da conv sozinha = (conv + i-SiLU Gemmini) - (i-SiLU Gemmini medida sozinha).
// So os ciclos do Verilator valem; no Spike os "ciclos" sao contagem de instrucoes.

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
#define IN_DIM 20
#define IN_CH 32
#define OUT_CH 32
#define KERNEL 3
#define STRIDE 1
#define PADDING 1
#define OUT_DIM ((IN_DIM + 2*PADDING - KERNEL) / STRIDE + 1)

#define S_IN  0.05
#define W_SC  0.002
#define S_ACC (S_IN * W_SC)
#define S_MID (8.0 / 127.0)
#define S_OUT 0.05

#define N_PIX (BATCH * OUT_DIM * OUT_DIM)
#define N_IN  (BATCH * IN_DIM * IN_DIM * IN_CH)
#define N_W   (KERNEL * KERNEL * IN_CH * OUT_CH)
#define N_OUT (N_PIX * OUT_CH)

static elem_t input[N_IN] row_align(1);
static elem_t weights[N_W] row_align(1);
static acc_t bias[OUT_CH] row_align_acc(1);
static elem_t mid[N_OUT] row_align(1);
static elem_t out_a[N_OUT] row_align(1);
static elem_t out_a2[N_OUT] row_align(1);
static elem_t out_b[N_OUT] row_align(1);
static elem_t out_c[N_OUT] row_align(1);
static elem_t lut[256];

static void silu_tabela(const elem_t *in, elem_t *out, int n) {
  for (int i = 0; i < n; i++) out[i] = lut[(uint8_t)in[i]];
}

static int diferencas(const elem_t *x, const elem_t *y, int n) {
  int d = 0;
  for (int i = 0; i < n; i++) if (x[i] != y[i]) d++;
  return d;
}

int main() {
#ifndef BAREMETAL
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) { perror("mlockall failed"); exit(1); }
#endif
  gemmini_flush(0);

  for (int i = 0; i < N_IN; i++) input[i] = (rand() % 81) - 40;
  for (int i = 0; i < N_W; i++) weights[i] = (rand() % 255) - 127;
  for (int i = 0; i < OUT_CH; i++) bias[i] = (rand() % 4001) - 2000;

  const acc_scale_t conv_scale  = S_ACC / S_MID;
  const acc_scale_t s_mid       = S_MID;
  const acc_scale_t isilu_scale = ISILU_ALPHA * S_MID * S_MID * S_MID / 2.0 / S_OUT;
  uint64_t t0, t1;

  // aquecimento (caches e TLB), nao medido
  tiled_conv_auto_isilu2(BATCH, IN_DIM, IN_DIM, IN_CH, OUT_CH, OUT_DIM, OUT_DIM,
      STRIDE, PADDING, KERNEL, input, weights, bias, mid, out_a,
      conv_scale, s_mid, isilu_scale, WS);
  gemmini_fence();

  // A: conv + i-SiLU, tudo no Gemmini
  t0 = read_cycles();
  tiled_conv_auto_isilu2(BATCH, IN_DIM, IN_DIM, IN_CH, OUT_CH, OUT_DIM, OUT_DIM,
      STRIDE, PADDING, KERNEL, input, weights, bias, mid, out_a,
      conv_scale, s_mid, isilu_scale, WS);
  gemmini_fence();
  t1 = read_cycles();
  const uint64_t c_a_total = t1 - t0;

  // i-SiLU no Gemmini sozinha (sobre o mid que a conv deixou)
  t0 = read_cycles();
  tiled_isilu_auto(N_PIX, OUT_CH, mid, out_a2, s_mid, isilu_scale, WS);
  gemmini_fence();
  t1 = read_cycles();
  const uint64_t c_isilu_g = t1 - t0;
  const uint64_t c_conv = c_a_total - c_isilu_g;

  // B: SiLU na CPU por tabela (montagem medida a parte; pode ser feita offline)
  t0 = read_cycles();
  for (int q = -128; q < 128; q++)
    lut[(uint8_t)q] = scale_and_sat((acc_t)q, ISILU, isilu_scale, s_mid);
  t1 = read_cycles();
  const uint64_t c_tab_monta = t1 - t0;
  t0 = read_cycles();
  silu_tabela(mid, out_b, N_OUT);
  t1 = read_cycles();
  const uint64_t c_tab = t1 - t0;

  // C: i-SiLU na CPU (formula inteira)
  t0 = read_cycles();
  tiled_isilu_auto(N_PIX, OUT_CH, mid, out_c, s_mid, isilu_scale, CPU);
  t1 = read_cycles();
  const uint64_t c_isilu_cpu = t1 - t0;

  const int d_a2 = diferencas(out_a, out_a2, N_OUT);
  const int d_b  = diferencas(out_a, out_b, N_OUT);
  const int d_c  = diferencas(out_a, out_c, N_OUT);

  printf("camada: %dx%dx%d -> %dx%dx%d, kernel %d, %d saidas\n",
      IN_DIM, IN_DIM, IN_CH, OUT_DIM, OUT_DIM, OUT_CH, KERNEL, N_OUT);
  printf("CICLOS conv_gemmini %llu\n", (unsigned long long)c_conv);
  printf("CICLOS isilu_gemmini %llu\n", (unsigned long long)c_isilu_g);
  printf("CICLOS silu_cpu_tabela %llu (montar tabela %llu)\n",
      (unsigned long long)c_tab, (unsigned long long)c_tab_monta);
  printf("CICLOS isilu_cpu %llu\n", (unsigned long long)c_isilu_cpu);
  printf("CAMADA A (tudo Gemmini)        %llu\n", (unsigned long long)c_a_total);
  printf("CAMADA B (conv G + tabela CPU) %llu\n", (unsigned long long)(c_conv + c_tab));
  printf("CAMADA C (conv G + i-SiLU CPU) %llu\n", (unsigned long long)(c_conv + c_isilu_cpu));
  printf("diferencas vs A: A-sozinha %d, tabela %d, i-SiLU CPU %d (de %d)\n",
      d_a2, d_b, d_c, N_OUT);

  if (d_a2 || d_b || d_c) { printf("FAIL\n"); exit(1); }
  printf("PASS\n");
  exit(0);
}
