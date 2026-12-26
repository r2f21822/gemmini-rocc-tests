// yolov5n.c — YOLOv5n inteira no Gemmini com i-SiLU (gerado por yolo_int.py gera; nao edite).
// Imagem /home/rafa/yolov5/data/images/bus.jpg, 128x128. Compare a saida com yolov5n_esperado.txt (compara_yolo.py).
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
#include "yolov5n_params.h"
#include "yolo_cpu.h"

#ifndef CHECKSUMS
#define CHECKSUMS 1
#endif
static int ck_ligado = CHECKSUMS;
#define CK(nome, x, n) do { if (ck_ligado) checksum(nome, x, n); } while (0)

static uint64_t c_conv = 0, c_isilu = 0, c_soma = 0, c_cpu = 0, c_cabeca = 0;

// A rede inteira, da imagem (t_img) ate as 3 saidas da cabeca
static void rede(void) {
  uint64_t t0, t1;
  CK("img", t_img, 49152);
  // conv 0: 6x6 s2, 3->16 canais, 64x64
  t0 = read_cycles();
  tiled_conv_auto(1, 128, 128, 3, 16, 64, 64, 2, 1, 1, 2, 6, false, false, false, false, false,
      t_img, w_0, b_0, t_mid, NO_ACTIVATION, 0.0025322220753878355, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(4096, 16, t_mid, t_0, 0.28408339619636536, -0.0012509023072198033, WS);
  c_isilu += read_cycles() - t1;
  CK("0", t_0, 65536);
  // conv 1: 3x3 s2, 16->32 canais, 32x32
  t0 = read_cycles();
  tiled_conv_auto(1, 64, 64, 16, 32, 32, 32, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_0, w_1, b_1, t_mid, NO_ACTIVATION, 0.006448873784393072, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1024, 32, t_mid, t_1, 1.0271992683410645, -0.018513254821300507, WS);
  c_isilu += read_cycles() - t1;
  CK("1", t_1, 32768);
  // conv 2.cv1: 1x1 s1, 32->16 canais, 32x32
  t0 = read_cycles();
  tiled_conv_auto(1, 32, 32, 32, 16, 32, 32, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_1, w_2_cv1, b_2_cv1, t_mid, NO_ACTIVATION, 0.013108246959745884, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1024, 16, t_mid, t_2_cv1, 0.4305737614631653, -0.005888250656425953, WS);
  c_isilu += read_cycles() - t1;
  CK("2.cv1", t_2_cv1, 16384);
  // conv 2.m0.cv1: 1x1 s1, 16->16 canais, 32x32
  t0 = read_cycles();
  tiled_conv_auto(1, 32, 32, 16, 16, 32, 32, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_2_cv1, w_2_m0_cv1, b_2_m0_cv1, t_mid, NO_ACTIVATION, 0.019585995003581047, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1024, 16, t_mid, t_2_m0_cv1, 0.2701822817325592, -0.002215664368122816, WS);
  c_isilu += read_cycles() - t1;
  CK("2.m0.cv1", t_2_m0_cv1, 16384);
  // conv 2.m0.cv2: 3x3 s1, 16->16 canais, 32x32
  t0 = read_cycles();
  tiled_conv_auto(1, 32, 32, 16, 16, 32, 32, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_2_m0_cv1, w_2_m0_cv2, b_2_m0_cv2, t_mid, NO_ACTIVATION, 0.005734607111662626, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1024, 16, t_mid, t_2_m0_cv2, 0.17890800535678864, -0.0005220921011641622, WS);
  c_isilu += read_cycles() - t1;
  CK("2.m0.cv2", t_2_m0_cv2, 16384);
  // soma residual 2.m0 = 2.cv1 + 2.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(1024, 16, 0.6476208567619324, 0.5239702463150024, 1.0,
      t_2_cv1, t_2_m0_cv2, t_2_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("2.m0", t_2_m0, 16384);
  // conv 2.cv2: 1x1 s1, 32->16 canais, 32x32
  t0 = read_cycles();
  tiled_conv_auto(1, 32, 32, 32, 16, 32, 32, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_1, w_2_cv2, b_2_cv2, t_mid, NO_ACTIVATION, 0.009084297344088554, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1024, 16, t_mid, t_2_cv2, 1.0125579833984375, -0.049593426287174225, WS);
  c_isilu += read_cycles() - t1;
  CK("2.cv2", t_2_cv2, 16384);
  // concat 2.cat = 2.m0 + 2.cv2
  t0 = read_cycles();
  concat_nhwc(t_2_cat, 32, 32, 32, 0, t_2_m0, 16);
  concat_nhwc(t_2_cat, 32, 32, 32, 16, t_2_cv2, 16);
  c_cpu += read_cycles() - t0;
  CK("2.cat", t_2_cat, 32768);
  // conv 2: 1x1 s1, 32->32 canais, 32x32
  t0 = read_cycles();
  tiled_conv_auto(1, 32, 32, 32, 32, 32, 32, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_2_cat, w_2, b_2, t_mid, NO_ACTIVATION, 0.01598941907286644, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1024, 32, t_mid, t_2, 0.14160361886024475, -0.000330603972543031, WS);
  c_isilu += read_cycles() - t1;
  CK("2", t_2, 32768);
  // conv 3: 3x3 s2, 32->64 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 32, 32, 32, 64, 16, 16, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_2, w_3, b_3, t_mid, NO_ACTIVATION, 0.004645673092454672, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 64, t_mid, t_3, 0.11929306387901306, -0.0003574906149879098, WS);
  c_isilu += read_cycles() - t1;
  CK("3", t_3, 16384);
  // conv 4.cv1: 1x1 s1, 64->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 64, 32, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_3, w_4_cv1, b_4_cv1, t_mid, NO_ACTIVATION, 0.00741666741669178, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_4_cv1, 0.043183695524930954, -4.490682840696536e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.cv1", t_4_cv1, 8192);
  // conv 4.m0.cv1: 1x1 s1, 32->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 32, 32, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_4_cv1, w_4_m0_cv1, b_4_m0_cv1, t_mid, NO_ACTIVATION, 0.00936868041753769, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_4_m0_cv1, 0.052540287375450134, -4.982341852155514e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m0.cv1", t_4_m0_cv1, 8192);
  // conv 4.m0.cv2: 3x3 s1, 32->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 32, 32, 16, 16, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_4_m0_cv1, w_4_m0_cv2, b_4_m0_cv2, t_mid, NO_ACTIVATION, 0.004517036024481058, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_4_m0_cv2, 0.06018606200814247, -7.742977322777733e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m0.cv2", t_4_m0_cv2, 8192);
  // soma residual 4.m0 = 4.cv1 + 4.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(256, 32, 0.5827785134315491, 0.9150320887565613, 1.0,
      t_4_cv1, t_4_m0_cv2, t_4_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("4.m0", t_4_m0, 8192);
  // conv 4.m1.cv1: 1x1 s1, 32->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 32, 32, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_4_m0, w_4_m1_cv1, b_4_m1_cv1, t_mid, NO_ACTIVATION, 0.00936994981020689, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_4_m1_cv1, 0.05900951847434044, -7.723813905613497e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m1.cv1", t_4_m1_cv1, 8192);
  // conv 4.m1.cv2: 3x3 s1, 32->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 32, 32, 16, 16, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_4_m1_cv1, w_4_m1_cv2, b_4_m1_cv2, t_mid, NO_ACTIVATION, 0.003627108410000801, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_4_m1_cv2, 0.09692098945379257, -0.00018389348406344652, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m1.cv2", t_4_m1_cv2, 8192);
  // soma residual 4.m1 = 4.m0 + 4.m1.cv2
  t0 = read_cycles();
  tiled_resadd_auto(256, 32, 0.5295627117156982, 0.8520421385765076, 1.0,
      t_4_m0, t_4_m1_cv2, t_4_m1, false, WS);
  c_soma += read_cycles() - t0;
  CK("4.m1", t_4_m1, 8192);
  // conv 4.cv2: 1x1 s1, 64->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 64, 32, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_3, w_4_cv2, b_4_cv2, t_mid, NO_ACTIVATION, 0.011557469144463539, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_4_cv2, 0.09700320661067963, -0.00015708408318459988, WS);
  c_isilu += read_cycles() - t1;
  CK("4.cv2", t_4_cv2, 8192);
  // concat 4.cat = 4.m1 + 4.cv2
  t0 = read_cycles();
  concat_nhwc(t_4_cat, 16, 16, 64, 0, t_4_m1, 32);
  concat_nhwc(t_4_cat, 16, 16, 64, 32, t_4_cv2, 32);
  c_cpu += read_cycles() - t0;
  CK("4.cat", t_4_cat, 16384);
  // conv 4: 1x1 s1, 64->64 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 64, 64, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_4_cat, w_4, b_4, t_mid, NO_ACTIVATION, 0.0071321153081953526, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 64, t_mid, t_4, 0.06835290044546127, -7.187954179244116e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4", t_4, 16384);
  // conv 5: 3x3 s2, 64->128 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 64, 128, 8, 8, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_4, w_5, b_5, t_mid, NO_ACTIVATION, 0.01113955769687891, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 128, t_mid, t_5, 0.08091727644205093, -0.00015802372945472598, WS);
  c_isilu += read_cycles() - t1;
  CK("5", t_5, 8192);
  // conv 6.cv1: 1x1 s1, 128->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_5, w_6_cv1, b_6_cv1, t_mid, NO_ACTIVATION, 0.004851508419960737, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_6_cv1, 0.054769884794950485, -0.00015234504826366901, WS);
  c_isilu += read_cycles() - t1;
  CK("6.cv1", t_6_cv1, 4096);
  // conv 6.m0.cv1: 1x1 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_cv1, w_6_m0_cv1, b_6_m0_cv1, t_mid, NO_ACTIVATION, 0.004984510131180286, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_6_m0_cv1, 0.09505061060190201, -0.0001400373876094818, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m0.cv1", t_6_m0_cv1, 4096);
  // conv 6.m0.cv2: 3x3 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_6_m0_cv1, w_6_m0_cv2, b_6_m0_cv2, t_mid, NO_ACTIVATION, 0.0084026288241148, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_6_m0_cv2, 0.037848100066185, -2.7354935809853487e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m0.cv2", t_6_m0_cv2, 4096);
  // soma residual 6.m0 = 6.cv1 + 6.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(64, 64, 0.39743778109550476, 0.7304131388664246, 1.0,
      t_6_cv1, t_6_m0_cv2, t_6_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("6.m0", t_6_m0, 4096);
  // conv 6.m1.cv1: 1x1 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_m0, w_6_m1_cv1, b_6_m1_cv1, t_mid, NO_ACTIVATION, 0.014486422762274742, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_6_m1_cv1, 0.06490286439657211, -6.781951378798112e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m1.cv1", t_6_m1_cv1, 4096);
  // conv 6.m1.cv2: 3x3 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_6_m1_cv1, w_6_m1_cv2, b_6_m1_cv2, t_mid, NO_ACTIVATION, 0.0061346301808953285, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_6_m1_cv2, 0.056222621351480484, -4.9034068069886416e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m1.cv2", t_6_m1_cv2, 4096);
  // soma residual 6.m1 = 6.m0 + 6.m1.cv2
  t0 = read_cycles();
  tiled_resadd_auto(64, 64, 0.5516629815101624, 0.7368535995483398, 1.0,
      t_6_m0, t_6_m1_cv2, t_6_m1, false, WS);
  c_soma += read_cycles() - t0;
  CK("6.m1", t_6_m1, 4096);
  // conv 6.m2.cv1: 1x1 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_m1, w_6_m2_cv1, b_6_m2_cv1, t_mid, NO_ACTIVATION, 0.010868214070796967, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_6_m2_cv1, 0.06989237666130066, -7.739030115772039e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m2.cv1", t_6_m2_cv1, 4096);
  // conv 6.m2.cv2: 3x3 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_6_m2_cv1, w_6_m2_cv2, b_6_m2_cv2, t_mid, NO_ACTIVATION, 0.0058656372129917145, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_6_m2_cv2, 0.08798986673355103, -0.00012000605056528002, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m2.cv2", t_6_m2_cv2, 4096);
  // soma residual 6.m2 = 6.m1 + 6.m2.cv2
  t0 = read_cycles();
  tiled_resadd_auto(64, 64, 0.78447425365448, 0.9053561091423035, 1.0,
      t_6_m1, t_6_m2_cv2, t_6_m2, false, WS);
  c_soma += read_cycles() - t0;
  CK("6.m2", t_6_m2, 4096);
  // conv 6.cv2: 1x1 s1, 128->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_5, w_6_cv2, b_6_cv2, t_mid, NO_ACTIVATION, 0.007858945988118649, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_6_cv2, 0.09277395904064178, -0.00012735114432871342, WS);
  c_isilu += read_cycles() - t1;
  CK("6.cv2", t_6_cv2, 4096);
  // concat 6.cat = 6.m2 + 6.cv2
  t0 = read_cycles();
  concat_nhwc(t_6_cat, 8, 8, 128, 0, t_6_m2, 64);
  concat_nhwc(t_6_cat, 8, 8, 128, 64, t_6_cv2, 64);
  c_cpu += read_cycles() - t0;
  CK("6.cat", t_6_cat, 8192);
  // conv 6: 1x1 s1, 128->128 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 128, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_cat, w_6, b_6, t_mid, NO_ACTIVATION, 0.0067683020606637, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 128, t_mid, t_6, 0.07534334063529968, -7.385174103546888e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6", t_6, 8192);
  // conv 7: 3x3 s2, 128->256 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 256, 4, 4, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_6, w_7, b_7, t_mid, NO_ACTIVATION, 0.004622418899089098, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 256, t_mid, t_7, 0.07440685480833054, -8.924173744162545e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("7", t_7, 4096);
  // conv 8.cv1: 1x1 s1, 256->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 256, 128, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_7, w_8_cv1, b_8_cv1, t_mid, NO_ACTIVATION, 0.006038030609488487, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_8_cv1, 0.05124058946967125, -4.8905301810009405e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("8.cv1", t_8_cv1, 2048);
  // conv 8.m0.cv1: 1x1 s1, 128->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 128, 128, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_8_cv1, w_8_m0_cv1, b_8_m0_cv1, t_mid, NO_ACTIVATION, 0.012527255341410637, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_8_m0_cv1, 0.13334470987319946, -0.00027560259331949055, WS);
  c_isilu += read_cycles() - t1;
  CK("8.m0.cv1", t_8_m0_cv1, 2048);
  // conv 8.m0.cv2: 3x3 s1, 128->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 128, 128, 4, 4, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_8_m0_cv1, w_8_m0_cv2, b_8_m0_cv2, t_mid, NO_ACTIVATION, 0.006210080813616514, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_8_m0_cv2, 0.1002776250243187, -0.00015713069296907634, WS);
  c_isilu += read_cycles() - t1;
  CK("8.m0.cv2", t_8_m0_cv2, 2048);
  // soma residual 8.m0 = 8.cv1 + 8.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(16, 128, 0.421599417924881, 0.9834780693054199, 1.0,
      t_8_cv1, t_8_m0_cv2, t_8_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("8.m0", t_8_m0, 2048);
  // conv 8.cv2: 1x1 s1, 256->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 256, 128, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_7, w_8_cv2, b_8_cv2, t_mid, NO_ACTIVATION, 0.007362072821706533, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_8_cv2, 0.07956665009260178, -7.719813584117219e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("8.cv2", t_8_cv2, 2048);
  // concat 8.cat = 8.m0 + 8.cv2
  t0 = read_cycles();
  concat_nhwc(t_8_cat, 4, 4, 256, 0, t_8_m0, 128);
  concat_nhwc(t_8_cat, 4, 4, 256, 128, t_8_cv2, 128);
  c_cpu += read_cycles() - t0;
  CK("8.cat", t_8_cat, 4096);
  // conv 8: 1x1 s1, 256->256 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 256, 256, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_8_cat, w_8, b_8, t_mid, NO_ACTIVATION, 0.00759303430095315, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 256, t_mid, t_8, 0.10506954789161682, -0.000276252074399963, WS);
  c_isilu += read_cycles() - t1;
  CK("8", t_8, 4096);
  // conv 9.cv1: 1x1 s1, 256->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 256, 128, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_8, w_9_cv1, b_9_cv1, t_mid, NO_ACTIVATION, 0.0076803890988230705, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_9_cv1, 0.04921361058950424, -3.7613142922054976e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("9.cv1", t_9_cv1, 2048);
  t0 = read_cycles();
  maxpool5_nhwc(t_9_cv1, t_9_mp1, 4, 4, 128);
  c_cpu += read_cycles() - t0;
  CK("9.mp1", t_9_mp1, 2048);
  t0 = read_cycles();
  maxpool5_nhwc(t_9_mp1, t_9_mp2, 4, 4, 128);
  c_cpu += read_cycles() - t0;
  CK("9.mp2", t_9_mp2, 2048);
  t0 = read_cycles();
  maxpool5_nhwc(t_9_mp2, t_9_mp3, 4, 4, 128);
  c_cpu += read_cycles() - t0;
  CK("9.mp3", t_9_mp3, 2048);
  // concat 9.cat = 9.cv1 + 9.mp1 + 9.mp2 + 9.mp3
  t0 = read_cycles();
  concat_nhwc(t_9_cat, 4, 4, 512, 0, t_9_cv1, 128);
  concat_nhwc(t_9_cat, 4, 4, 512, 128, t_9_mp1, 128);
  concat_nhwc(t_9_cat, 4, 4, 512, 256, t_9_mp2, 128);
  concat_nhwc(t_9_cat, 4, 4, 512, 384, t_9_mp3, 128);
  c_cpu += read_cycles() - t0;
  CK("9.cat", t_9_cat, 8192);
  // conv 9: 1x1 s1, 512->256 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 512, 256, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_9_cat, w_9, b_9, t_mid, NO_ACTIVATION, 0.005712657701224089, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 256, t_mid, t_9, 0.056804150342941284, -5.041736221755855e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("9", t_9, 4096);
  // conv 10: 1x1 s1, 256->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 256, 128, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_9, w_10, b_10, t_mid, NO_ACTIVATION, 0.014358630403876305, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_10, 0.07360575348138809, -6.885910988785326e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("10", t_10, 2048);
  t0 = read_cycles();
  upsample2_nhwc(t_10, t_11, 4, 4, 128);
  c_cpu += read_cycles() - t0;
  CK("11", t_11, 8192);
  // concat 12 = 11 + 6
  t0 = read_cycles();
  concat_nhwc(t_12, 8, 8, 256, 0, t_11, 128);
  concat_nhwc(t_12, 8, 8, 256, 128, t_6, 128);
  c_cpu += read_cycles() - t0;
  CK("12", t_12, 16384);
  // conv 13.cv1: 1x1 s1, 256->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 256, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_12, w_13_cv1, b_13_cv1, t_mid, NO_ACTIVATION, 0.00830900389701128, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_13_cv1, 0.06126679480075836, -0.00010498057235963643, WS);
  c_isilu += read_cycles() - t1;
  CK("13.cv1", t_13_cv1, 4096);
  // conv 13.m0.cv1: 1x1 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_13_cv1, w_13_m0_cv1, b_13_m0_cv1, t_mid, NO_ACTIVATION, 0.006358086597174406, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_13_m0_cv1, 0.07149271667003632, -0.00010089050920214504, WS);
  c_isilu += read_cycles() - t1;
  CK("13.m0.cv1", t_13_m0_cv1, 4096);
  // conv 13.m0.cv2: 3x3 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_13_m0_cv1, w_13_m0_cv2, b_13_m0_cv2, t_mid, NO_ACTIVATION, 0.004905856214463711, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_13_m0_cv2, 0.08362647145986557, -0.00010840014147106558, WS);
  c_isilu += read_cycles() - t1;
  CK("13.m0.cv2", t_13_m0_cv2, 4096);
  // conv 13.cv2: 1x1 s1, 256->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 256, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_12, w_13_cv2, b_13_cv2, t_mid, NO_ACTIVATION, 0.00964939035475254, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_13_cv2, 0.055405087769031525, -3.1524446967523545e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("13.cv2", t_13_cv2, 4096);
  // concat 13.cat = 13.m0.cv2 + 13.cv2
  t0 = read_cycles();
  concat_nhwc(t_13_cat, 8, 8, 128, 0, t_13_m0_cv2, 64);
  concat_nhwc(t_13_cat, 8, 8, 128, 64, t_13_cv2, 64);
  c_cpu += read_cycles() - t0;
  CK("13.cat", t_13_cat, 8192);
  // conv 13: 1x1 s1, 128->128 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 128, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_13_cat, w_13, b_13, t_mid, NO_ACTIVATION, 0.008026975207030773, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 128, t_mid, t_13, 0.10223828256130219, -0.000273041456239298, WS);
  c_isilu += read_cycles() - t1;
  CK("13", t_13, 8192);
  // conv 14: 1x1 s1, 128->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_13, w_14, b_14, t_mid, NO_ACTIVATION, 0.005678372923284769, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_14, 0.09368840605020523, -0.00018509385699871927, WS);
  c_isilu += read_cycles() - t1;
  CK("14", t_14, 4096);
  t0 = read_cycles();
  upsample2_nhwc(t_14, t_15, 8, 8, 64);
  c_cpu += read_cycles() - t0;
  CK("15", t_15, 16384);
  // concat 16 = 15 + 4
  t0 = read_cycles();
  concat_nhwc(t_16, 16, 16, 128, 0, t_15, 64);
  concat_nhwc(t_16, 16, 16, 128, 64, t_4, 64);
  c_cpu += read_cycles() - t0;
  CK("16", t_16, 32768);
  // conv 17.cv1: 1x1 s1, 128->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 128, 32, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_16, w_17_cv1, b_17_cv1, t_mid, NO_ACTIVATION, 0.007266433443874121, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_17_cv1, 0.0580742284655571, -0.0001412162382621318, WS);
  c_isilu += read_cycles() - t1;
  CK("17.cv1", t_17_cv1, 8192);
  // conv 17.m0.cv1: 1x1 s1, 32->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 32, 32, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_17_cv1, w_17_m0_cv1, b_17_m0_cv1, t_mid, NO_ACTIVATION, 0.007151263765990734, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_17_m0_cv1, 0.049294013530015945, -4.66526071249973e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("17.m0.cv1", t_17_m0_cv1, 8192);
  // conv 17.m0.cv2: 3x3 s1, 32->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 32, 32, 16, 16, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_17_m0_cv1, w_17_m0_cv2, b_17_m0_cv2, t_mid, NO_ACTIVATION, 0.0037896428257226944, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_17_m0_cv2, 0.1331476867198944, -0.0005891210748814046, WS);
  c_isilu += read_cycles() - t1;
  CK("17.m0.cv2", t_17_m0_cv2, 8192);
  // conv 17.cv2: 1x1 s1, 128->32 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 128, 32, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_16, w_17_cv2, b_17_cv2, t_mid, NO_ACTIVATION, 0.005829607602208853, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 32, t_mid, t_17_cv2, 0.12292426824569702, -0.0004635713412426412, WS);
  c_isilu += read_cycles() - t1;
  CK("17.cv2", t_17_cv2, 8192);
  // concat 17.cat = 17.m0.cv2 + 17.cv2
  t0 = read_cycles();
  concat_nhwc(t_17_cat, 16, 16, 64, 0, t_17_m0_cv2, 32);
  concat_nhwc(t_17_cat, 16, 16, 64, 32, t_17_cv2, 32);
  c_cpu += read_cycles() - t0;
  CK("17.cat", t_17_cat, 16384);
  // conv 17: 1x1 s1, 64->64 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 64, 64, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_17_cat, w_17, b_17, t_mid, NO_ACTIVATION, 0.005831830203533173, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(256, 64, t_mid, t_17, 0.3161185085773468, -0.001877328846603632, WS);
  c_isilu += read_cycles() - t1;
  CK("17", t_17, 16384);
  // conv 18: 3x3 s2, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 64, 64, 8, 8, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_17, w_18, b_18, t_mid, NO_ACTIVATION, 0.008292821235954762, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_18, 0.07168778777122498, -8.292204438475892e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("18", t_18, 4096);
  // concat 19 = 18 + 14
  t0 = read_cycles();
  concat_nhwc(t_19, 8, 8, 128, 0, t_18, 64);
  concat_nhwc(t_19, 8, 8, 128, 64, t_14, 64);
  c_cpu += read_cycles() - t0;
  CK("19", t_19, 8192);
  // conv 20.cv1: 1x1 s1, 128->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_19, w_20_cv1, b_20_cv1, t_mid, NO_ACTIVATION, 0.009151204489171505, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_20_cv1, 0.06310779601335526, -7.956015906529501e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("20.cv1", t_20_cv1, 4096);
  // conv 20.m0.cv1: 1x1 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_20_cv1, w_20_m0_cv1, b_20_m0_cv1, t_mid, NO_ACTIVATION, 0.0075828139670193195, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_20_m0_cv1, 0.061240315437316895, -7.688315963605419e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("20.m0.cv1", t_20_m0_cv1, 4096);
  // conv 20.m0.cv2: 3x3 s1, 64->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 64, 64, 8, 8, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_20_m0_cv1, w_20_m0_cv2, b_20_m0_cv2, t_mid, NO_ACTIVATION, 0.00479411194100976, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_20_m0_cv2, 0.11428698897361755, -0.0003419725690037012, WS);
  c_isilu += read_cycles() - t1;
  CK("20.m0.cv2", t_20_m0_cv2, 4096);
  // conv 20.cv2: 1x1 s1, 128->64 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 64, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_19, w_20_cv2, b_20_cv2, t_mid, NO_ACTIVATION, 0.012709100730717182, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 64, t_mid, t_20_cv2, 0.08890125155448914, -0.00016096243052743375, WS);
  c_isilu += read_cycles() - t1;
  CK("20.cv2", t_20_cv2, 4096);
  // concat 20.cat = 20.m0.cv2 + 20.cv2
  t0 = read_cycles();
  concat_nhwc(t_20_cat, 8, 8, 128, 0, t_20_m0_cv2, 64);
  concat_nhwc(t_20_cat, 8, 8, 128, 64, t_20_cv2, 64);
  c_cpu += read_cycles() - t0;
  CK("20.cat", t_20_cat, 8192);
  // conv 20: 1x1 s1, 128->128 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 128, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_20_cat, w_20, b_20, t_mid, NO_ACTIVATION, 0.006370218470692635, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(64, 128, t_mid, t_20, 0.2633858621120453, -0.0010752677917480469, WS);
  c_isilu += read_cycles() - t1;
  CK("20", t_20, 8192);
  // conv 21: 3x3 s2, 128->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 128, 4, 4, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_20, w_21, b_21, t_mid, NO_ACTIVATION, 0.006906149908900261, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_21, 0.08976570516824722, -0.00012489856453612447, WS);
  c_isilu += read_cycles() - t1;
  CK("21", t_21, 2048);
  // concat 22 = 21 + 10
  t0 = read_cycles();
  concat_nhwc(t_22, 4, 4, 256, 0, t_21, 128);
  concat_nhwc(t_22, 4, 4, 256, 128, t_10, 128);
  c_cpu += read_cycles() - t0;
  CK("22", t_22, 4096);
  // conv 23.cv1: 1x1 s1, 256->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 256, 128, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_22, w_23_cv1, b_23_cv1, t_mid, NO_ACTIVATION, 0.007726156618446112, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_23_cv1, 0.11996079981327057, -0.0002937507815659046, WS);
  c_isilu += read_cycles() - t1;
  CK("23.cv1", t_23_cv1, 2048);
  // conv 23.m0.cv1: 1x1 s1, 128->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 128, 128, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_23_cv1, w_23_m0_cv1, b_23_m0_cv1, t_mid, NO_ACTIVATION, 0.01030615996569395, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_23_m0_cv1, 0.08642017841339111, -0.00016670483455527574, WS);
  c_isilu += read_cycles() - t1;
  CK("23.m0.cv1", t_23_m0_cv1, 2048);
  // conv 23.m0.cv2: 3x3 s1, 128->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 128, 128, 4, 4, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_23_m0_cv1, w_23_m0_cv2, b_23_m0_cv2, t_mid, NO_ACTIVATION, 0.004353266209363937, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_23_m0_cv2, 0.13032177090644836, -0.00041655381210148335, WS);
  c_isilu += read_cycles() - t1;
  CK("23.m0.cv2", t_23_m0_cv2, 2048);
  // conv 23.cv2: 1x1 s1, 256->128 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 256, 128, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_22, w_23_cv2, b_23_cv2, t_mid, NO_ACTIVATION, 0.005888258572667837, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 128, t_mid, t_23_cv2, 0.12749086320400238, -0.0003899935109075159, WS);
  c_isilu += read_cycles() - t1;
  CK("23.cv2", t_23_cv2, 2048);
  // concat 23.cat = 23.m0.cv2 + 23.cv2
  t0 = read_cycles();
  concat_nhwc(t_23_cat, 4, 4, 256, 0, t_23_m0_cv2, 128);
  concat_nhwc(t_23_cat, 4, 4, 256, 128, t_23_cv2, 128);
  c_cpu += read_cycles() - t0;
  CK("23.cat", t_23_cat, 4096);
  // conv 23: 1x1 s1, 256->256 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 256, 256, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_23_cat, w_23, b_23, t_mid, NO_ACTIVATION, 0.006066130008548498, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(16, 256, t_mid, t_23, 0.2329866737127304, -0.000841383240185678, WS);
  c_isilu += read_cycles() - t1;
  CK("23", t_23, 4096);
  // conv 24.d0: 1x1 s1, 64->255 canais, 16x16
  t0 = read_cycles();
  tiled_conv_auto(1, 16, 16, 64, 255, 16, 16, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_17, w_24_d0, b_24_d0, t_24_d0, NO_ACTIVATION, 0.006153865251690149, 1, 0, 0, WS);
  gemmini_fence();
  c_conv += read_cycles() - t0;
  CK("24.d0", t_24_d0, 65280);
  // conv 24.d1: 1x1 s1, 128->255 canais, 8x8
  t0 = read_cycles();
  tiled_conv_auto(1, 8, 8, 128, 255, 8, 8, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_20, w_24_d1, b_24_d1, t_24_d1, NO_ACTIVATION, 0.006480300799012184, 1, 0, 0, WS);
  gemmini_fence();
  c_conv += read_cycles() - t0;
  CK("24.d1", t_24_d1, 16320);
  // conv 24.d2: 1x1 s1, 256->255 canais, 4x4
  t0 = read_cycles();
  tiled_conv_auto(1, 4, 4, 256, 255, 4, 4, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_23, w_24_d2, b_24_d2, t_24_d2, NO_ACTIVATION, 0.008665299974381924, 1, 0, 0, WS);
  gemmini_fence();
  c_conv += read_cycles() - t0;
  CK("24.d2", t_24_d2, 4080);
}

#ifdef __linux__
// Sob o pk, a memoria e virtual e as paginas dos vetores so existem depois do primeiro acesso
// da CPU. Se o primeiro acesso for do Gemmini, a instrucao dele e interrompida e refeita, e
// uma conv pode acumular duas vezes. Por isso, antes do lote, a CPU toca todas as paginas
// (no Linux, os testes do Gemmini fazem o mesmo com mlockall).
static void toca_memoria(void) {
  volatile long long soma = 0;
  for (size_t i = 0; i < 65536; i += 4096) ((volatile elem_t *)t_0)[i] = 0;
  ((volatile elem_t *)t_0)[65535] = 0;
  for (size_t i = 0; i < 32768; i += 4096) ((volatile elem_t *)t_1)[i] = 0;
  ((volatile elem_t *)t_1)[32767] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_2_cv1)[i] = 0;
  ((volatile elem_t *)t_2_cv1)[16383] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_2_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_2_m0_cv1)[16383] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_2_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_2_m0_cv2)[16383] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_2_m0)[i] = 0;
  ((volatile elem_t *)t_2_m0)[16383] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_2_cv2)[i] = 0;
  ((volatile elem_t *)t_2_cv2)[16383] = 0;
  for (size_t i = 0; i < 32768; i += 4096) ((volatile elem_t *)t_2_cat)[i] = 0;
  ((volatile elem_t *)t_2_cat)[32767] = 0;
  for (size_t i = 0; i < 32768; i += 4096) ((volatile elem_t *)t_2)[i] = 0;
  ((volatile elem_t *)t_2)[32767] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_3)[i] = 0;
  ((volatile elem_t *)t_3)[16383] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_4_cv1)[i] = 0;
  ((volatile elem_t *)t_4_cv1)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_4_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_4_m0_cv1)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_4_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_4_m0_cv2)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_4_m0)[i] = 0;
  ((volatile elem_t *)t_4_m0)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_4_m1_cv1)[i] = 0;
  ((volatile elem_t *)t_4_m1_cv1)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_4_m1_cv2)[i] = 0;
  ((volatile elem_t *)t_4_m1_cv2)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_4_m1)[i] = 0;
  ((volatile elem_t *)t_4_m1)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_4_cv2)[i] = 0;
  ((volatile elem_t *)t_4_cv2)[8191] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_4_cat)[i] = 0;
  ((volatile elem_t *)t_4_cat)[16383] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_4)[i] = 0;
  ((volatile elem_t *)t_4)[16383] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_5)[i] = 0;
  ((volatile elem_t *)t_5)[8191] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_cv1)[i] = 0;
  ((volatile elem_t *)t_6_cv1)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_6_m0_cv1)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_6_m0_cv2)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_m0)[i] = 0;
  ((volatile elem_t *)t_6_m0)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_m1_cv1)[i] = 0;
  ((volatile elem_t *)t_6_m1_cv1)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_m1_cv2)[i] = 0;
  ((volatile elem_t *)t_6_m1_cv2)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_m1)[i] = 0;
  ((volatile elem_t *)t_6_m1)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_m2_cv1)[i] = 0;
  ((volatile elem_t *)t_6_m2_cv1)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_m2_cv2)[i] = 0;
  ((volatile elem_t *)t_6_m2_cv2)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_m2)[i] = 0;
  ((volatile elem_t *)t_6_m2)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_6_cv2)[i] = 0;
  ((volatile elem_t *)t_6_cv2)[4095] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_6_cat)[i] = 0;
  ((volatile elem_t *)t_6_cat)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_6)[i] = 0;
  ((volatile elem_t *)t_6)[8191] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_7)[i] = 0;
  ((volatile elem_t *)t_7)[4095] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_8_cv1)[i] = 0;
  ((volatile elem_t *)t_8_cv1)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_8_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_8_m0_cv1)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_8_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_8_m0_cv2)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_8_m0)[i] = 0;
  ((volatile elem_t *)t_8_m0)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_8_cv2)[i] = 0;
  ((volatile elem_t *)t_8_cv2)[2047] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_8_cat)[i] = 0;
  ((volatile elem_t *)t_8_cat)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_8)[i] = 0;
  ((volatile elem_t *)t_8)[4095] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_9_cv1)[i] = 0;
  ((volatile elem_t *)t_9_cv1)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_9_mp1)[i] = 0;
  ((volatile elem_t *)t_9_mp1)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_9_mp2)[i] = 0;
  ((volatile elem_t *)t_9_mp2)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_9_mp3)[i] = 0;
  ((volatile elem_t *)t_9_mp3)[2047] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_9_cat)[i] = 0;
  ((volatile elem_t *)t_9_cat)[8191] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_9)[i] = 0;
  ((volatile elem_t *)t_9)[4095] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_10)[i] = 0;
  ((volatile elem_t *)t_10)[2047] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_11)[i] = 0;
  ((volatile elem_t *)t_11)[8191] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_12)[i] = 0;
  ((volatile elem_t *)t_12)[16383] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_13_cv1)[i] = 0;
  ((volatile elem_t *)t_13_cv1)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_13_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_13_m0_cv1)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_13_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_13_m0_cv2)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_13_cv2)[i] = 0;
  ((volatile elem_t *)t_13_cv2)[4095] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_13_cat)[i] = 0;
  ((volatile elem_t *)t_13_cat)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_13)[i] = 0;
  ((volatile elem_t *)t_13)[8191] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_14)[i] = 0;
  ((volatile elem_t *)t_14)[4095] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_15)[i] = 0;
  ((volatile elem_t *)t_15)[16383] = 0;
  for (size_t i = 0; i < 32768; i += 4096) ((volatile elem_t *)t_16)[i] = 0;
  ((volatile elem_t *)t_16)[32767] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_17_cv1)[i] = 0;
  ((volatile elem_t *)t_17_cv1)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_17_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_17_m0_cv1)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_17_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_17_m0_cv2)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_17_cv2)[i] = 0;
  ((volatile elem_t *)t_17_cv2)[8191] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_17_cat)[i] = 0;
  ((volatile elem_t *)t_17_cat)[16383] = 0;
  for (size_t i = 0; i < 16384; i += 4096) ((volatile elem_t *)t_17)[i] = 0;
  ((volatile elem_t *)t_17)[16383] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_18)[i] = 0;
  ((volatile elem_t *)t_18)[4095] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_19)[i] = 0;
  ((volatile elem_t *)t_19)[8191] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_20_cv1)[i] = 0;
  ((volatile elem_t *)t_20_cv1)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_20_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_20_m0_cv1)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_20_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_20_m0_cv2)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_20_cv2)[i] = 0;
  ((volatile elem_t *)t_20_cv2)[4095] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_20_cat)[i] = 0;
  ((volatile elem_t *)t_20_cat)[8191] = 0;
  for (size_t i = 0; i < 8192; i += 4096) ((volatile elem_t *)t_20)[i] = 0;
  ((volatile elem_t *)t_20)[8191] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_21)[i] = 0;
  ((volatile elem_t *)t_21)[2047] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_22)[i] = 0;
  ((volatile elem_t *)t_22)[4095] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_23_cv1)[i] = 0;
  ((volatile elem_t *)t_23_cv1)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_23_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_23_m0_cv1)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_23_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_23_m0_cv2)[2047] = 0;
  for (size_t i = 0; i < 2048; i += 4096) ((volatile elem_t *)t_23_cv2)[i] = 0;
  ((volatile elem_t *)t_23_cv2)[2047] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_23_cat)[i] = 0;
  ((volatile elem_t *)t_23_cat)[4095] = 0;
  for (size_t i = 0; i < 4096; i += 4096) ((volatile elem_t *)t_23)[i] = 0;
  ((volatile elem_t *)t_23)[4095] = 0;
  for (size_t i = 0; i < 65280; i += 4096) ((volatile elem_t *)t_24_d0)[i] = 0;
  ((volatile elem_t *)t_24_d0)[65279] = 0;
  for (size_t i = 0; i < 16320; i += 4096) ((volatile elem_t *)t_24_d1)[i] = 0;
  ((volatile elem_t *)t_24_d1)[16319] = 0;
  for (size_t i = 0; i < 4080; i += 4096) ((volatile elem_t *)t_24_d2)[i] = 0;
  ((volatile elem_t *)t_24_d2)[4079] = 0;
  for (size_t i = 0; i < 65536; i += 4096) ((volatile elem_t *)t_mid)[i] = 0;
  ((volatile elem_t *)t_mid)[65535] = 0;
  for (size_t i = 0; i < 49152; i += 4096) ((volatile elem_t *)t_img)[i] = 0;
  ((volatile elem_t *)t_img)[49151] = 0;
  for (size_t i = 0; i < 1728; i += 4096) soma += ((volatile const elem_t *)w_0)[i];
  soma += ((volatile const elem_t *)w_0)[1727];
  for (size_t i = 0; i < 16; i += 1024) soma += ((volatile const acc_t *)b_0)[i];
  soma += ((volatile const acc_t *)b_0)[15];
  for (size_t i = 0; i < 4608; i += 4096) soma += ((volatile const elem_t *)w_1)[i];
  soma += ((volatile const elem_t *)w_1)[4607];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_1)[i];
  soma += ((volatile const acc_t *)b_1)[31];
  for (size_t i = 0; i < 512; i += 4096) soma += ((volatile const elem_t *)w_2_cv1)[i];
  soma += ((volatile const elem_t *)w_2_cv1)[511];
  for (size_t i = 0; i < 16; i += 1024) soma += ((volatile const acc_t *)b_2_cv1)[i];
  soma += ((volatile const acc_t *)b_2_cv1)[15];
  for (size_t i = 0; i < 256; i += 4096) soma += ((volatile const elem_t *)w_2_m0_cv1)[i];
  soma += ((volatile const elem_t *)w_2_m0_cv1)[255];
  for (size_t i = 0; i < 16; i += 1024) soma += ((volatile const acc_t *)b_2_m0_cv1)[i];
  soma += ((volatile const acc_t *)b_2_m0_cv1)[15];
  for (size_t i = 0; i < 2304; i += 4096) soma += ((volatile const elem_t *)w_2_m0_cv2)[i];
  soma += ((volatile const elem_t *)w_2_m0_cv2)[2303];
  for (size_t i = 0; i < 16; i += 1024) soma += ((volatile const acc_t *)b_2_m0_cv2)[i];
  soma += ((volatile const acc_t *)b_2_m0_cv2)[15];
  for (size_t i = 0; i < 512; i += 4096) soma += ((volatile const elem_t *)w_2_cv2)[i];
  soma += ((volatile const elem_t *)w_2_cv2)[511];
  for (size_t i = 0; i < 16; i += 1024) soma += ((volatile const acc_t *)b_2_cv2)[i];
  soma += ((volatile const acc_t *)b_2_cv2)[15];
  for (size_t i = 0; i < 1024; i += 4096) soma += ((volatile const elem_t *)w_2)[i];
  soma += ((volatile const elem_t *)w_2)[1023];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_2)[i];
  soma += ((volatile const acc_t *)b_2)[31];
  for (size_t i = 0; i < 18432; i += 4096) soma += ((volatile const elem_t *)w_3)[i];
  soma += ((volatile const elem_t *)w_3)[18431];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_3)[i];
  soma += ((volatile const acc_t *)b_3)[63];
  for (size_t i = 0; i < 2048; i += 4096) soma += ((volatile const elem_t *)w_4_cv1)[i];
  soma += ((volatile const elem_t *)w_4_cv1)[2047];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_4_cv1)[i];
  soma += ((volatile const acc_t *)b_4_cv1)[31];
  for (size_t i = 0; i < 1024; i += 4096) soma += ((volatile const elem_t *)w_4_m0_cv1)[i];
  soma += ((volatile const elem_t *)w_4_m0_cv1)[1023];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_4_m0_cv1)[i];
  soma += ((volatile const acc_t *)b_4_m0_cv1)[31];
  for (size_t i = 0; i < 9216; i += 4096) soma += ((volatile const elem_t *)w_4_m0_cv2)[i];
  soma += ((volatile const elem_t *)w_4_m0_cv2)[9215];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_4_m0_cv2)[i];
  soma += ((volatile const acc_t *)b_4_m0_cv2)[31];
  for (size_t i = 0; i < 1024; i += 4096) soma += ((volatile const elem_t *)w_4_m1_cv1)[i];
  soma += ((volatile const elem_t *)w_4_m1_cv1)[1023];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_4_m1_cv1)[i];
  soma += ((volatile const acc_t *)b_4_m1_cv1)[31];
  for (size_t i = 0; i < 9216; i += 4096) soma += ((volatile const elem_t *)w_4_m1_cv2)[i];
  soma += ((volatile const elem_t *)w_4_m1_cv2)[9215];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_4_m1_cv2)[i];
  soma += ((volatile const acc_t *)b_4_m1_cv2)[31];
  for (size_t i = 0; i < 2048; i += 4096) soma += ((volatile const elem_t *)w_4_cv2)[i];
  soma += ((volatile const elem_t *)w_4_cv2)[2047];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_4_cv2)[i];
  soma += ((volatile const acc_t *)b_4_cv2)[31];
  for (size_t i = 0; i < 4096; i += 4096) soma += ((volatile const elem_t *)w_4)[i];
  soma += ((volatile const elem_t *)w_4)[4095];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_4)[i];
  soma += ((volatile const acc_t *)b_4)[63];
  for (size_t i = 0; i < 73728; i += 4096) soma += ((volatile const elem_t *)w_5)[i];
  soma += ((volatile const elem_t *)w_5)[73727];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_5)[i];
  soma += ((volatile const acc_t *)b_5)[127];
  for (size_t i = 0; i < 8192; i += 4096) soma += ((volatile const elem_t *)w_6_cv1)[i];
  soma += ((volatile const elem_t *)w_6_cv1)[8191];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_6_cv1)[i];
  soma += ((volatile const acc_t *)b_6_cv1)[63];
  for (size_t i = 0; i < 4096; i += 4096) soma += ((volatile const elem_t *)w_6_m0_cv1)[i];
  soma += ((volatile const elem_t *)w_6_m0_cv1)[4095];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_6_m0_cv1)[i];
  soma += ((volatile const acc_t *)b_6_m0_cv1)[63];
  for (size_t i = 0; i < 36864; i += 4096) soma += ((volatile const elem_t *)w_6_m0_cv2)[i];
  soma += ((volatile const elem_t *)w_6_m0_cv2)[36863];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_6_m0_cv2)[i];
  soma += ((volatile const acc_t *)b_6_m0_cv2)[63];
  for (size_t i = 0; i < 4096; i += 4096) soma += ((volatile const elem_t *)w_6_m1_cv1)[i];
  soma += ((volatile const elem_t *)w_6_m1_cv1)[4095];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_6_m1_cv1)[i];
  soma += ((volatile const acc_t *)b_6_m1_cv1)[63];
  for (size_t i = 0; i < 36864; i += 4096) soma += ((volatile const elem_t *)w_6_m1_cv2)[i];
  soma += ((volatile const elem_t *)w_6_m1_cv2)[36863];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_6_m1_cv2)[i];
  soma += ((volatile const acc_t *)b_6_m1_cv2)[63];
  for (size_t i = 0; i < 4096; i += 4096) soma += ((volatile const elem_t *)w_6_m2_cv1)[i];
  soma += ((volatile const elem_t *)w_6_m2_cv1)[4095];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_6_m2_cv1)[i];
  soma += ((volatile const acc_t *)b_6_m2_cv1)[63];
  for (size_t i = 0; i < 36864; i += 4096) soma += ((volatile const elem_t *)w_6_m2_cv2)[i];
  soma += ((volatile const elem_t *)w_6_m2_cv2)[36863];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_6_m2_cv2)[i];
  soma += ((volatile const acc_t *)b_6_m2_cv2)[63];
  for (size_t i = 0; i < 8192; i += 4096) soma += ((volatile const elem_t *)w_6_cv2)[i];
  soma += ((volatile const elem_t *)w_6_cv2)[8191];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_6_cv2)[i];
  soma += ((volatile const acc_t *)b_6_cv2)[63];
  for (size_t i = 0; i < 16384; i += 4096) soma += ((volatile const elem_t *)w_6)[i];
  soma += ((volatile const elem_t *)w_6)[16383];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_6)[i];
  soma += ((volatile const acc_t *)b_6)[127];
  for (size_t i = 0; i < 294912; i += 4096) soma += ((volatile const elem_t *)w_7)[i];
  soma += ((volatile const elem_t *)w_7)[294911];
  for (size_t i = 0; i < 256; i += 1024) soma += ((volatile const acc_t *)b_7)[i];
  soma += ((volatile const acc_t *)b_7)[255];
  for (size_t i = 0; i < 32768; i += 4096) soma += ((volatile const elem_t *)w_8_cv1)[i];
  soma += ((volatile const elem_t *)w_8_cv1)[32767];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_8_cv1)[i];
  soma += ((volatile const acc_t *)b_8_cv1)[127];
  for (size_t i = 0; i < 16384; i += 4096) soma += ((volatile const elem_t *)w_8_m0_cv1)[i];
  soma += ((volatile const elem_t *)w_8_m0_cv1)[16383];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_8_m0_cv1)[i];
  soma += ((volatile const acc_t *)b_8_m0_cv1)[127];
  for (size_t i = 0; i < 147456; i += 4096) soma += ((volatile const elem_t *)w_8_m0_cv2)[i];
  soma += ((volatile const elem_t *)w_8_m0_cv2)[147455];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_8_m0_cv2)[i];
  soma += ((volatile const acc_t *)b_8_m0_cv2)[127];
  for (size_t i = 0; i < 32768; i += 4096) soma += ((volatile const elem_t *)w_8_cv2)[i];
  soma += ((volatile const elem_t *)w_8_cv2)[32767];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_8_cv2)[i];
  soma += ((volatile const acc_t *)b_8_cv2)[127];
  for (size_t i = 0; i < 65536; i += 4096) soma += ((volatile const elem_t *)w_8)[i];
  soma += ((volatile const elem_t *)w_8)[65535];
  for (size_t i = 0; i < 256; i += 1024) soma += ((volatile const acc_t *)b_8)[i];
  soma += ((volatile const acc_t *)b_8)[255];
  for (size_t i = 0; i < 32768; i += 4096) soma += ((volatile const elem_t *)w_9_cv1)[i];
  soma += ((volatile const elem_t *)w_9_cv1)[32767];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_9_cv1)[i];
  soma += ((volatile const acc_t *)b_9_cv1)[127];
  for (size_t i = 0; i < 131072; i += 4096) soma += ((volatile const elem_t *)w_9)[i];
  soma += ((volatile const elem_t *)w_9)[131071];
  for (size_t i = 0; i < 256; i += 1024) soma += ((volatile const acc_t *)b_9)[i];
  soma += ((volatile const acc_t *)b_9)[255];
  for (size_t i = 0; i < 32768; i += 4096) soma += ((volatile const elem_t *)w_10)[i];
  soma += ((volatile const elem_t *)w_10)[32767];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_10)[i];
  soma += ((volatile const acc_t *)b_10)[127];
  for (size_t i = 0; i < 16384; i += 4096) soma += ((volatile const elem_t *)w_13_cv1)[i];
  soma += ((volatile const elem_t *)w_13_cv1)[16383];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_13_cv1)[i];
  soma += ((volatile const acc_t *)b_13_cv1)[63];
  for (size_t i = 0; i < 4096; i += 4096) soma += ((volatile const elem_t *)w_13_m0_cv1)[i];
  soma += ((volatile const elem_t *)w_13_m0_cv1)[4095];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_13_m0_cv1)[i];
  soma += ((volatile const acc_t *)b_13_m0_cv1)[63];
  for (size_t i = 0; i < 36864; i += 4096) soma += ((volatile const elem_t *)w_13_m0_cv2)[i];
  soma += ((volatile const elem_t *)w_13_m0_cv2)[36863];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_13_m0_cv2)[i];
  soma += ((volatile const acc_t *)b_13_m0_cv2)[63];
  for (size_t i = 0; i < 16384; i += 4096) soma += ((volatile const elem_t *)w_13_cv2)[i];
  soma += ((volatile const elem_t *)w_13_cv2)[16383];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_13_cv2)[i];
  soma += ((volatile const acc_t *)b_13_cv2)[63];
  for (size_t i = 0; i < 16384; i += 4096) soma += ((volatile const elem_t *)w_13)[i];
  soma += ((volatile const elem_t *)w_13)[16383];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_13)[i];
  soma += ((volatile const acc_t *)b_13)[127];
  for (size_t i = 0; i < 8192; i += 4096) soma += ((volatile const elem_t *)w_14)[i];
  soma += ((volatile const elem_t *)w_14)[8191];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_14)[i];
  soma += ((volatile const acc_t *)b_14)[63];
  for (size_t i = 0; i < 4096; i += 4096) soma += ((volatile const elem_t *)w_17_cv1)[i];
  soma += ((volatile const elem_t *)w_17_cv1)[4095];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_17_cv1)[i];
  soma += ((volatile const acc_t *)b_17_cv1)[31];
  for (size_t i = 0; i < 1024; i += 4096) soma += ((volatile const elem_t *)w_17_m0_cv1)[i];
  soma += ((volatile const elem_t *)w_17_m0_cv1)[1023];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_17_m0_cv1)[i];
  soma += ((volatile const acc_t *)b_17_m0_cv1)[31];
  for (size_t i = 0; i < 9216; i += 4096) soma += ((volatile const elem_t *)w_17_m0_cv2)[i];
  soma += ((volatile const elem_t *)w_17_m0_cv2)[9215];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_17_m0_cv2)[i];
  soma += ((volatile const acc_t *)b_17_m0_cv2)[31];
  for (size_t i = 0; i < 4096; i += 4096) soma += ((volatile const elem_t *)w_17_cv2)[i];
  soma += ((volatile const elem_t *)w_17_cv2)[4095];
  for (size_t i = 0; i < 32; i += 1024) soma += ((volatile const acc_t *)b_17_cv2)[i];
  soma += ((volatile const acc_t *)b_17_cv2)[31];
  for (size_t i = 0; i < 4096; i += 4096) soma += ((volatile const elem_t *)w_17)[i];
  soma += ((volatile const elem_t *)w_17)[4095];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_17)[i];
  soma += ((volatile const acc_t *)b_17)[63];
  for (size_t i = 0; i < 36864; i += 4096) soma += ((volatile const elem_t *)w_18)[i];
  soma += ((volatile const elem_t *)w_18)[36863];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_18)[i];
  soma += ((volatile const acc_t *)b_18)[63];
  for (size_t i = 0; i < 8192; i += 4096) soma += ((volatile const elem_t *)w_20_cv1)[i];
  soma += ((volatile const elem_t *)w_20_cv1)[8191];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_20_cv1)[i];
  soma += ((volatile const acc_t *)b_20_cv1)[63];
  for (size_t i = 0; i < 4096; i += 4096) soma += ((volatile const elem_t *)w_20_m0_cv1)[i];
  soma += ((volatile const elem_t *)w_20_m0_cv1)[4095];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_20_m0_cv1)[i];
  soma += ((volatile const acc_t *)b_20_m0_cv1)[63];
  for (size_t i = 0; i < 36864; i += 4096) soma += ((volatile const elem_t *)w_20_m0_cv2)[i];
  soma += ((volatile const elem_t *)w_20_m0_cv2)[36863];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_20_m0_cv2)[i];
  soma += ((volatile const acc_t *)b_20_m0_cv2)[63];
  for (size_t i = 0; i < 8192; i += 4096) soma += ((volatile const elem_t *)w_20_cv2)[i];
  soma += ((volatile const elem_t *)w_20_cv2)[8191];
  for (size_t i = 0; i < 64; i += 1024) soma += ((volatile const acc_t *)b_20_cv2)[i];
  soma += ((volatile const acc_t *)b_20_cv2)[63];
  for (size_t i = 0; i < 16384; i += 4096) soma += ((volatile const elem_t *)w_20)[i];
  soma += ((volatile const elem_t *)w_20)[16383];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_20)[i];
  soma += ((volatile const acc_t *)b_20)[127];
  for (size_t i = 0; i < 147456; i += 4096) soma += ((volatile const elem_t *)w_21)[i];
  soma += ((volatile const elem_t *)w_21)[147455];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_21)[i];
  soma += ((volatile const acc_t *)b_21)[127];
  for (size_t i = 0; i < 32768; i += 4096) soma += ((volatile const elem_t *)w_23_cv1)[i];
  soma += ((volatile const elem_t *)w_23_cv1)[32767];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_23_cv1)[i];
  soma += ((volatile const acc_t *)b_23_cv1)[127];
  for (size_t i = 0; i < 16384; i += 4096) soma += ((volatile const elem_t *)w_23_m0_cv1)[i];
  soma += ((volatile const elem_t *)w_23_m0_cv1)[16383];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_23_m0_cv1)[i];
  soma += ((volatile const acc_t *)b_23_m0_cv1)[127];
  for (size_t i = 0; i < 147456; i += 4096) soma += ((volatile const elem_t *)w_23_m0_cv2)[i];
  soma += ((volatile const elem_t *)w_23_m0_cv2)[147455];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_23_m0_cv2)[i];
  soma += ((volatile const acc_t *)b_23_m0_cv2)[127];
  for (size_t i = 0; i < 32768; i += 4096) soma += ((volatile const elem_t *)w_23_cv2)[i];
  soma += ((volatile const elem_t *)w_23_cv2)[32767];
  for (size_t i = 0; i < 128; i += 1024) soma += ((volatile const acc_t *)b_23_cv2)[i];
  soma += ((volatile const acc_t *)b_23_cv2)[127];
  for (size_t i = 0; i < 65536; i += 4096) soma += ((volatile const elem_t *)w_23)[i];
  soma += ((volatile const elem_t *)w_23)[65535];
  for (size_t i = 0; i < 256; i += 1024) soma += ((volatile const acc_t *)b_23)[i];
  soma += ((volatile const acc_t *)b_23)[255];
  for (size_t i = 0; i < 16320; i += 4096) soma += ((volatile const elem_t *)w_24_d0)[i];
  soma += ((volatile const elem_t *)w_24_d0)[16319];
  for (size_t i = 0; i < 255; i += 1024) soma += ((volatile const acc_t *)b_24_d0)[i];
  soma += ((volatile const acc_t *)b_24_d0)[254];
  for (size_t i = 0; i < 32640; i += 4096) soma += ((volatile const elem_t *)w_24_d1)[i];
  soma += ((volatile const elem_t *)w_24_d1)[32639];
  for (size_t i = 0; i < 255; i += 1024) soma += ((volatile const acc_t *)b_24_d1)[i];
  soma += ((volatile const acc_t *)b_24_d1)[254];
  for (size_t i = 0; i < 65280; i += 4096) soma += ((volatile const elem_t *)w_24_d2)[i];
  soma += ((volatile const elem_t *)w_24_d2)[65279];
  for (size_t i = 0; i < 255; i += 1024) soma += ((volatile const acc_t *)b_24_d2)[i];
  soma += ((volatile const acc_t *)b_24_d2)[254];
  (void)soma;
}

// Lote (rodando sob o pk): le imagens INT8 seguidas de um arquivo e imprime, para cada
// uma, a soma e o hash das 3 saidas da cabeca: "I k s0 h0 s1 h1 s2 h2".
static int lote(const char * arquivo, int max) {
  FILE * f = fopen(arquivo, "rb");
  if (!f) { printf("nao abri %s\n", arquivo); return 1; }
  ck_ligado = 0;
  toca_memoria();
  int k = 0;
  while (k < max && fread(t_img, 1, 49152, f) == 49152) {
    rede();
    printf("I %d", k);
    { long long s = 0, h = 0; for (size_t i = 0; i < 65280; i++) { s += t_24_d0[i]; h += (long long)((i % 251) + 1) * t_24_d0[i]; } printf(" %lld %lld", s, h); }
    { long long s = 0, h = 0; for (size_t i = 0; i < 16320; i++) { s += t_24_d1[i]; h += (long long)((i % 251) + 1) * t_24_d1[i]; } printf(" %lld %lld", s, h); }
    { long long s = 0, h = 0; for (size_t i = 0; i < 4080; i++) { s += t_24_d2[i]; h += (long long)((i % 251) + 1) * t_24_d2[i]; } printf(" %lld %lld", s, h); }
    printf("\n");
    k++;
  }
  fclose(f);
  printf("imagens: %d\n", k);
  return 0;
}
#endif

int main(int argc, char ** argv) {
  gemmini_flush(0);
#ifdef __linux__
  if (argc > 1) exit(lote(argv[1], argc > 2 ? atoi(argv[2]) : 1000000));
#endif
  uint64_t t0;
  rede();
  static const nivel_t niveis[3] = {
    {t_24_d0, 16, 16, 0.20580826699733734, 8.0, {{10.0, 13.0}, {16.0, 30.0}, {33.0, 23.0}}},
    {t_24_d1, 8, 8, 0.1878313571214676, 16.0, {{30.0, 61.0}, {62.0, 45.0}, {59.0, 119.0}}},
    {t_24_d2, 4, 4, 0.11712341755628586, 32.0, {{116.0, 90.0}, {156.0, 198.0}, {373.0, 326.0}}},
  };
  t0 = read_cycles();
  int n_det = yolo_decode_nms(niveis, 3, 0.25f, 0.45f);
  c_cabeca += read_cycles() - t0;
  printf("deteccoes: %d\n", n_det);
  uint64_t total = c_conv + c_isilu + c_soma + c_cpu + c_cabeca;
  printf("ciclos: total %llu\n", total);
  printf("  conv (Gemmini)          %llu\n", c_conv);
  printf("  i-SiLU (Gemmini, mvout) %llu\n", c_isilu);
  printf("  somas residuais         %llu\n", c_soma);
  printf("  concat/maxpool/upsample %llu\n", c_cpu);
  printf("  cabeca + NMS (CPU)      %llu\n", c_cabeca);
  exit(0);
}
