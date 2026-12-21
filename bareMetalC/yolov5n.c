// yolov5n.c — YOLOv5n inteira no Gemmini com i-SiLU (gerado por yolo_int.py gera; nao edite).
// Imagem data/images/bus.jpg, 640x640. Compare a saida com yolov5n_esperado.txt (compara_yolo.py).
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
  CK("img", t_img, 1228800);
  // conv 0: 6x6 s2, 3->16 canais, 320x320
  t0 = read_cycles();
  tiled_conv_auto(1, 640, 640, 3, 16, 320, 320, 2, 1, 1, 2, 6, false, false, false, false, false,
      t_img, w_0, b_0, t_mid, NO_ACTIVATION, 0.002532222308218479, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(102400, 16, t_mid, t_0, 0.2840833365917206, -0.001250901841558516, WS);
  c_isilu += read_cycles() - t1;
  CK("0", t_0, 1638400);
  // conv 1: 3x3 s2, 16->32 canais, 160x160
  t0 = read_cycles();
  tiled_conv_auto(1, 320, 320, 16, 32, 160, 160, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_0, w_1, b_1, t_mid, NO_ACTIVATION, 0.006448871921747923, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(25600, 32, t_mid, t_1, 1.027199387550354, -0.018513265997171402, WS);
  c_isilu += read_cycles() - t1;
  CK("1", t_1, 819200);
  // conv 2.cv1: 1x1 s1, 32->16 canais, 160x160
  t0 = read_cycles();
  tiled_conv_auto(1, 160, 160, 32, 16, 160, 160, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_1, w_2_cv1, b_2_cv1, t_mid, NO_ACTIVATION, 0.01310824416577816, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(25600, 16, t_mid, t_2_cv1, 0.4305737614631653, -0.005888249259442091, WS);
  c_isilu += read_cycles() - t1;
  CK("2.cv1", t_2_cv1, 409600);
  // conv 2.m0.cv1: 1x1 s1, 16->16 canais, 160x160
  t0 = read_cycles();
  tiled_conv_auto(1, 160, 160, 16, 16, 160, 160, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_2_cv1, w_2_m0_cv1, b_2_m0_cv1, t_mid, NO_ACTIVATION, 0.019585996866226196, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(25600, 16, t_mid, t_2_m0_cv1, 0.2701823115348816, -0.002215665066614747, WS);
  c_isilu += read_cycles() - t1;
  CK("2.m0.cv1", t_2_m0_cv1, 409600);
  // conv 2.m0.cv2: 3x3 s1, 16->16 canais, 160x160
  t0 = read_cycles();
  tiled_conv_auto(1, 160, 160, 16, 16, 160, 160, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_2_m0_cv1, w_2_m0_cv2, b_2_m0_cv2, t_mid, NO_ACTIVATION, 0.005734604317694902, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(25600, 16, t_mid, t_2_m0_cv2, 0.1789080947637558, -0.000522092857863754, WS);
  c_isilu += read_cycles() - t1;
  CK("2.m0.cv2", t_2_m0_cv2, 409600);
  // soma residual 2.m0 = 2.cv1 + 2.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(25600, 16, 0.6476207375526428, 0.5239700675010681, 1.0,
      t_2_cv1, t_2_m0_cv2, t_2_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("2.m0", t_2_m0, 409600);
  // conv 2.cv2: 1x1 s1, 32->16 canais, 160x160
  t0 = read_cycles();
  tiled_conv_auto(1, 160, 160, 32, 16, 160, 160, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_1, w_2_cv2, b_2_cv2, t_mid, NO_ACTIVATION, 0.009084295481443405, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(25600, 16, t_mid, t_2_cv2, 1.0125579833984375, -0.04959340766072273, WS);
  c_isilu += read_cycles() - t1;
  CK("2.cv2", t_2_cv2, 409600);
  // concat 2.cat = 2.m0 + 2.cv2
  t0 = read_cycles();
  concat_nhwc(t_2_cat, 160, 160, 32, 0, t_2_m0, 16);
  concat_nhwc(t_2_cat, 160, 160, 32, 16, t_2_cv2, 16);
  c_cpu += read_cycles() - t0;
  CK("2.cat", t_2_cat, 819200);
  // conv 2: 1x1 s1, 32->32 canais, 160x160
  t0 = read_cycles();
  tiled_conv_auto(1, 160, 160, 32, 32, 160, 160, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_2_cat, w_2, b_2, t_mid, NO_ACTIVATION, 0.01598941907286644, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(25600, 32, t_mid, t_2, 0.14160366356372833, -0.0003306043508928269, WS);
  c_isilu += read_cycles() - t1;
  CK("2", t_2, 819200);
  // conv 3: 3x3 s2, 32->64 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 160, 160, 32, 64, 80, 80, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_2, w_3, b_3, t_mid, NO_ACTIVATION, 0.004645675886422396, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 64, t_mid, t_3, 0.1192929670214653, -0.00035748971276916564, WS);
  c_isilu += read_cycles() - t1;
  CK("3", t_3, 409600);
  // conv 4.cv1: 1x1 s1, 64->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 64, 32, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_3, w_4_cv1, b_4_cv1, t_mid, NO_ACTIVATION, 0.007416668348014355, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_4_cv1, 0.04318369925022125, -4.4906846596859396e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.cv1", t_4_cv1, 204800);
  // conv 4.m0.cv1: 1x1 s1, 32->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 32, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_4_cv1, w_4_m0_cv1, b_4_m0_cv1, t_mid, NO_ACTIVATION, 0.00936867855489254, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_4_m0_cv1, 0.052540287375450134, -4.982340396963991e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m0.cv1", t_4_m0_cv1, 204800);
  // conv 4.m0.cv2: 3x3 s1, 32->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 32, 80, 80, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_4_m0_cv1, w_4_m0_cv2, b_4_m0_cv2, t_mid, NO_ACTIVATION, 0.004517038818448782, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_4_m0_cv2, 0.06018603965640068, -7.742970046820119e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m0.cv2", t_4_m0_cv2, 204800);
  // soma residual 4.m0 = 4.cv1 + 4.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(6400, 32, 0.5827785134315491, 0.9150320291519165, 1.0,
      t_4_cv1, t_4_m0_cv2, t_4_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("4.m0", t_4_m0, 204800);
  // conv 4.m1.cv1: 1x1 s1, 32->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 32, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_4_m0, w_4_m1_cv1, b_4_m1_cv1, t_mid, NO_ACTIVATION, 0.009369948878884315, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_4_m1_cv1, 0.05900951474905014, -7.723814633209258e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m1.cv1", t_4_m1_cv1, 204800);
  // conv 4.m1.cv2: 3x3 s1, 32->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 32, 80, 80, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_4_m1_cv1, w_4_m1_cv2, b_4_m1_cv2, t_mid, NO_ACTIVATION, 0.003627106314525008, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_4_m1_cv2, 0.09692101925611496, -0.00018389368779025972, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m1.cv2", t_4_m1_cv2, 204800);
  // soma residual 4.m1 = 4.m0 + 4.m1.cv2
  t0 = read_cycles();
  tiled_resadd_auto(6400, 32, 0.5295624732971191, 0.8520416617393494, 1.0,
      t_4_m0, t_4_m1_cv2, t_4_m1, false, WS);
  c_soma += read_cycles() - t0;
  CK("4.m1", t_4_m1, 204800);
  // conv 4.cv2: 1x1 s1, 64->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 64, 32, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_3, w_4_cv2, b_4_cv2, t_mid, NO_ACTIVATION, 0.011557466350495815, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_4_cv2, 0.09700323641300201, -0.00015708417049609125, WS);
  c_isilu += read_cycles() - t1;
  CK("4.cv2", t_4_cv2, 204800);
  // concat 4.cat = 4.m1 + 4.cv2
  t0 = read_cycles();
  concat_nhwc(t_4_cat, 80, 80, 64, 0, t_4_m1, 32);
  concat_nhwc(t_4_cat, 80, 80, 64, 32, t_4_cv2, 32);
  c_cpu += read_cycles() - t0;
  CK("4.cat", t_4_cat, 409600);
  // conv 4: 1x1 s1, 64->64 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 64, 64, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_4_cat, w_4, b_4, t_mid, NO_ACTIVATION, 0.007132117636501789, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 64, t_mid, t_4, 0.06835290044546127, -7.187952724052593e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4", t_4, 409600);
  // conv 5: 3x3 s2, 64->128 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 64, 128, 40, 40, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_4, w_5, b_5, t_mid, NO_ACTIVATION, 0.011139562353491783, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 128, t_mid, t_5, 0.08091725409030914, -0.00015802367124706507, WS);
  c_isilu += read_cycles() - t1;
  CK("5", t_5, 204800);
  // conv 6.cv1: 1x1 s1, 128->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_5, w_6_cv1, b_6_cv1, t_mid, NO_ACTIVATION, 0.0048515088856220245, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_6_cv1, 0.054769858717918396, -0.0001523448299849406, WS);
  c_isilu += read_cycles() - t1;
  CK("6.cv1", t_6_cv1, 102400);
  // conv 6.m0.cv1: 1x1 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_cv1, w_6_m0_cv1, b_6_m0_cv1, t_mid, NO_ACTIVATION, 0.004984506871551275, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_6_m0_cv1, 0.09505067020654678, -0.00014003756223246455, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m0.cv1", t_6_m0_cv1, 102400);
  // conv 6.m0.cv2: 3x3 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_6_m0_cv1, w_6_m0_cv2, b_6_m0_cv2, t_mid, NO_ACTIVATION, 0.00840262696146965, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_6_m0_cv2, 0.037848129868507385, -2.73549940175144e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m0.cv2", t_6_m0_cv2, 102400);
  // soma residual 6.m0 = 6.cv1 + 6.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(1600, 64, 0.39743807911872864, 0.7304137945175171, 1.0,
      t_6_cv1, t_6_m0_cv2, t_6_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("6.m0", t_6_m0, 102400);
  // conv 6.m1.cv1: 1x1 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_m0, w_6_m1_cv1, b_6_m1_cv1, t_mid, NO_ACTIVATION, 0.014486407861113548, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_6_m1_cv1, 0.0649028867483139, -6.781964475521818e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m1.cv1", t_6_m1_cv1, 102400);
  // conv 6.m1.cv2: 3x3 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_6_m1_cv1, w_6_m1_cv2, b_6_m1_cv2, t_mid, NO_ACTIVATION, 0.006134626921266317, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_6_m1_cv2, 0.05622260272502899, -4.903403532807715e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m1.cv2", t_6_m1_cv2, 102400);
  // soma residual 6.m1 = 6.m0 + 6.m1.cv2
  t0 = read_cycles();
  tiled_resadd_auto(1600, 64, 0.5516626834869385, 0.7368534207344055, 1.0,
      t_6_m0, t_6_m1_cv2, t_6_m1, false, WS);
  c_soma += read_cycles() - t0;
  CK("6.m1", t_6_m1, 102400);
  // conv 6.m2.cv1: 1x1 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_m1, w_6_m2_cv1, b_6_m2_cv1, t_mid, NO_ACTIVATION, 0.010868212208151817, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_6_m2_cv1, 0.06989238411188126, -7.739026477793232e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m2.cv1", t_6_m2_cv1, 102400);
  // conv 6.m2.cv2: 3x3 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_6_m2_cv1, w_6_m2_cv2, b_6_m2_cv2, t_mid, NO_ACTIVATION, 0.0058656358160078526, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_6_m2_cv2, 0.08798995614051819, -0.00012000629067188129, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m2.cv2", t_6_m2_cv2, 102400);
  // soma residual 6.m2 = 6.m1 + 6.m2.cv2
  t0 = read_cycles();
  tiled_resadd_auto(1600, 64, 0.7844743728637695, 0.9053572416305542, 1.0,
      t_6_m1, t_6_m2_cv2, t_6_m2, false, WS);
  c_soma += read_cycles() - t0;
  CK("6.m2", t_6_m2, 102400);
  // conv 6.cv2: 1x1 s1, 128->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_5, w_6_cv2, b_6_cv2, t_mid, NO_ACTIVATION, 0.007858945988118649, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_6_cv2, 0.0927739217877388, -0.00012735101336147636, WS);
  c_isilu += read_cycles() - t1;
  CK("6.cv2", t_6_cv2, 102400);
  // concat 6.cat = 6.m2 + 6.cv2
  t0 = read_cycles();
  concat_nhwc(t_6_cat, 40, 40, 128, 0, t_6_m2, 64);
  concat_nhwc(t_6_cat, 40, 40, 128, 64, t_6_cv2, 64);
  c_cpu += read_cycles() - t0;
  CK("6.cat", t_6_cat, 204800);
  // conv 6: 1x1 s1, 128->128 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 128, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_cat, w_6, b_6, t_mid, NO_ACTIVATION, 0.006768305320292711, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 128, t_mid, t_6, 0.0753432884812355, -7.385152275674045e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6", t_6, 204800);
  // conv 7: 3x3 s2, 128->256 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 256, 20, 20, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_6, w_7, b_7, t_mid, NO_ACTIVATION, 0.004622424487024546, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 256, t_mid, t_7, 0.07440683245658875, -8.9241613750346e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("7", t_7, 102400);
  // conv 8.cv1: 1x1 s1, 256->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_7, w_8_cv1, b_8_cv1, t_mid, NO_ACTIVATION, 0.00603803526610136, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_8_cv1, 0.051240574568510056, -3.94786948163528e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("8.cv1", t_8_cv1, 51200);
  // conv 8.m0.cv1: 1x1 s1, 128->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_8_cv1, w_8_m0_cv1, b_8_m0_cv1, t_mid, NO_ACTIVATION, 0.015518448315560818, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_8_m0_cv1, 0.133344829082489, -0.00027560305898077786, WS);
  c_isilu += read_cycles() - t1;
  CK("8.m0.cv1", t_8_m0_cv1, 51200);
  // conv 8.m0.cv2: 3x3 s1, 128->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 128, 20, 20, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_8_m0_cv1, w_8_m0_cv2, b_8_m0_cv2, t_mid, NO_ACTIVATION, 0.0062100873328745365, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_8_m0_cv2, 0.1002776101231575, -0.0001571307220729068, WS);
  c_isilu += read_cycles() - t1;
  CK("8.m0.cv2", t_8_m0_cv2, 51200);
  // soma residual 8.m0 = 8.cv1 + 8.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(400, 128, 0.5222675204277039, 0.9834780693054199, 1.0,
      t_8_cv1, t_8_m0_cv2, t_8_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("8.m0", t_8_m0, 51200);
  // conv 8.cv2: 1x1 s1, 256->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_7, w_8_cv2, b_8_cv2, t_mid, NO_ACTIVATION, 0.007362077943980694, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_8_cv2, 0.07956662774085999, -7.719811401329935e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("8.cv2", t_8_cv2, 51200);
  // concat 8.cat = 8.m0 + 8.cv2
  t0 = read_cycles();
  concat_nhwc(t_8_cat, 20, 20, 256, 0, t_8_m0, 128);
  concat_nhwc(t_8_cat, 20, 20, 256, 128, t_8_cv2, 128);
  c_cpu += read_cycles() - t0;
  CK("8.cat", t_8_cat, 102400);
  // conv 8: 1x1 s1, 256->256 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 256, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_8_cat, w_8, b_8, t_mid, NO_ACTIVATION, 0.007593028713017702, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 256, t_mid, t_8, 0.10506956279277802, -0.0002762520161923021, WS);
  c_isilu += read_cycles() - t1;
  CK("8", t_8, 102400);
  // conv 9.cv1: 1x1 s1, 256->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_8, w_9_cv1, b_9_cv1, t_mid, NO_ACTIVATION, 0.007680394221097231, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_9_cv1, 0.049213606864213943, -3.761313928407617e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("9.cv1", t_9_cv1, 51200);
  t0 = read_cycles();
  maxpool5_nhwc(t_9_cv1, t_9_mp1, 20, 20, 128);
  c_cpu += read_cycles() - t0;
  CK("9.mp1", t_9_mp1, 51200);
  t0 = read_cycles();
  maxpool5_nhwc(t_9_mp1, t_9_mp2, 20, 20, 128);
  c_cpu += read_cycles() - t0;
  CK("9.mp2", t_9_mp2, 51200);
  t0 = read_cycles();
  maxpool5_nhwc(t_9_mp2, t_9_mp3, 20, 20, 128);
  c_cpu += read_cycles() - t0;
  CK("9.mp3", t_9_mp3, 51200);
  // concat 9.cat = 9.cv1 + 9.mp1 + 9.mp2 + 9.mp3
  t0 = read_cycles();
  concat_nhwc(t_9_cat, 20, 20, 512, 0, t_9_cv1, 128);
  concat_nhwc(t_9_cat, 20, 20, 512, 128, t_9_mp1, 128);
  concat_nhwc(t_9_cat, 20, 20, 512, 256, t_9_mp2, 128);
  concat_nhwc(t_9_cat, 20, 20, 512, 384, t_9_mp3, 128);
  c_cpu += read_cycles() - t0;
  CK("9.cat", t_9_cat, 204800);
  // conv 9: 1x1 s1, 512->256 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 512, 256, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_9_cat, w_9, b_9, t_mid, NO_ACTIVATION, 0.005712659563869238, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 256, t_mid, t_9, 0.05680412799119949, -5.041728218202479e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("9", t_9, 102400);
  // conv 10: 1x1 s1, 256->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_9, w_10, b_10, t_mid, NO_ACTIVATION, 0.014358625747263432, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_10, 0.07360580563545227, -6.885919719934464e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("10", t_10, 51200);
  t0 = read_cycles();
  upsample2_nhwc(t_10, t_11, 20, 20, 128);
  c_cpu += read_cycles() - t0;
  CK("11", t_11, 204800);
  // concat 12 = 11 + 6
  t0 = read_cycles();
  concat_nhwc(t_12, 40, 40, 256, 0, t_11, 128);
  concat_nhwc(t_12, 40, 40, 256, 128, t_6, 128);
  c_cpu += read_cycles() - t0;
  CK("12", t_12, 409600);
  // conv 13.cv1: 1x1 s1, 256->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 256, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_12, w_13_cv1, b_13_cv1, t_mid, NO_ACTIVATION, 0.008309004828333855, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_13_cv1, 0.061266835778951645, -0.0001049808124662377, WS);
  c_isilu += read_cycles() - t1;
  CK("13.cv1", t_13_cv1, 102400);
  // conv 13.m0.cv1: 1x1 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_13_cv1, w_13_m0_cv1, b_13_m0_cv1, t_mid, NO_ACTIVATION, 0.006358082871884108, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_13_m0_cv1, 0.0714927390217781, -0.0001008905892376788, WS);
  c_isilu += read_cycles() - t1;
  CK("13.m0.cv1", t_13_m0_cv1, 102400);
  // conv 13.m0.cv2: 3x3 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_13_m0_cv1, w_13_m0_cv2, b_13_m0_cv2, t_mid, NO_ACTIVATION, 0.0049058543518185616, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_13_m0_cv2, 0.08362651616334915, -0.00010840025788638741, WS);
  c_isilu += read_cycles() - t1;
  CK("13.m0.cv2", t_13_m0_cv2, 102400);
  // conv 13.cv2: 1x1 s1, 256->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 256, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_12, w_13_cv2, b_13_cv2, t_mid, NO_ACTIVATION, 0.009649395011365414, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_13_cv2, 0.05540510639548302, -3.1524461519438773e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("13.cv2", t_13_cv2, 102400);
  // concat 13.cat = 13.m0.cv2 + 13.cv2
  t0 = read_cycles();
  concat_nhwc(t_13_cat, 40, 40, 128, 0, t_13_m0_cv2, 64);
  concat_nhwc(t_13_cat, 40, 40, 128, 64, t_13_cv2, 64);
  c_cpu += read_cycles() - t0;
  CK("13.cat", t_13_cat, 204800);
  // conv 13: 1x1 s1, 128->128 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 128, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_13_cat, w_13, b_13, t_mid, NO_ACTIVATION, 0.008026976138353348, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 128, t_mid, t_13, 0.10223831981420517, -0.00027304142713546753, WS);
  c_isilu += read_cycles() - t1;
  CK("13", t_13, 204800);
  // conv 14: 1x1 s1, 128->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_13, w_14, b_14, t_mid, NO_ACTIVATION, 0.0056783766485750675, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_14, 0.09368845075368881, -0.0001850940752774477, WS);
  c_isilu += read_cycles() - t1;
  CK("14", t_14, 102400);
  t0 = read_cycles();
  upsample2_nhwc(t_14, t_15, 40, 40, 64);
  c_cpu += read_cycles() - t0;
  CK("15", t_15, 409600);
  // concat 16 = 15 + 4
  t0 = read_cycles();
  concat_nhwc(t_16, 80, 80, 128, 0, t_15, 64);
  concat_nhwc(t_16, 80, 80, 128, 64, t_4, 64);
  c_cpu += read_cycles() - t0;
  CK("16", t_16, 819200);
  // conv 17.cv1: 1x1 s1, 128->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 128, 32, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_16, w_17_cv1, b_17_cv1, t_mid, NO_ACTIVATION, 0.007266433909535408, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_17_cv1, 0.05807424336671829, -0.00014121636922936887, WS);
  c_isilu += read_cycles() - t1;
  CK("17.cv1", t_17_cv1, 204800);
  // conv 17.m0.cv1: 1x1 s1, 32->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 32, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_17_cv1, w_17_m0_cv1, b_17_m0_cv1, t_mid, NO_ACTIVATION, 0.007151263300329447, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_17_m0_cv1, 0.049294013530015945, -4.665258165914565e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("17.m0.cv1", t_17_m0_cv1, 204800);
  // conv 17.m0.cv2: 3x3 s1, 32->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 32, 80, 80, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_17_m0_cv1, w_17_m0_cv2, b_17_m0_cv2, t_mid, NO_ACTIVATION, 0.003789648413658142, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_17_m0_cv2, 0.13314756751060486, -0.00058912014355883, WS);
  c_isilu += read_cycles() - t1;
  CK("17.m0.cv2", t_17_m0_cv2, 204800);
  // conv 17.cv2: 1x1 s1, 128->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 128, 32, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_16, w_17_cv2, b_17_cv2, t_mid, NO_ACTIVATION, 0.005829609464854002, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_17_cv2, 0.12292426824569702, -0.000463571836007759, WS);
  c_isilu += read_cycles() - t1;
  CK("17.cv2", t_17_cv2, 204800);
  // concat 17.cat = 17.m0.cv2 + 17.cv2
  t0 = read_cycles();
  concat_nhwc(t_17_cat, 80, 80, 64, 0, t_17_m0_cv2, 32);
  concat_nhwc(t_17_cat, 80, 80, 64, 32, t_17_cv2, 32);
  c_cpu += read_cycles() - t0;
  CK("17.cat", t_17_cat, 409600);
  // conv 17: 1x1 s1, 64->64 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 64, 64, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_17_cat, w_17, b_17, t_mid, NO_ACTIVATION, 0.005831824615597725, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 64, t_mid, t_17, 0.3161184787750244, -0.0018773298943415284, WS);
  c_isilu += read_cycles() - t1;
  CK("17", t_17, 409600);
  // conv 18: 3x3 s2, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 64, 64, 40, 40, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_17, w_18, b_18, t_mid, NO_ACTIVATION, 0.008292822167277336, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_18, 0.0716877430677414, -8.292186976177618e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("18", t_18, 102400);
  // concat 19 = 18 + 14
  t0 = read_cycles();
  concat_nhwc(t_19, 40, 40, 128, 0, t_18, 64);
  concat_nhwc(t_19, 40, 40, 128, 64, t_14, 64);
  c_cpu += read_cycles() - t0;
  CK("19", t_19, 204800);
  // conv 20.cv1: 1x1 s1, 128->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_19, w_20_cv1, b_20_cv1, t_mid, NO_ACTIVATION, 0.009151200763881207, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_20_cv1, 0.06310783326625824, -7.956031186040491e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("20.cv1", t_20_cv1, 102400);
  // conv 20.m0.cv1: 1x1 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_20_cv1, w_20_m0_cv1, b_20_m0_cv1, t_mid, NO_ACTIVATION, 0.007582813501358032, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_20_m0_cv1, 0.061240311712026596, -7.688315963605419e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("20.m0.cv1", t_20_m0_cv1, 102400);
  // conv 20.m0.cv2: 3x3 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_20_m0_cv1, w_20_m0_cv2, b_20_m0_cv2, t_mid, NO_ACTIVATION, 0.004794110544025898, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_20_m0_cv2, 0.11428698897361755, -0.00034197259810753167, WS);
  c_isilu += read_cycles() - t1;
  CK("20.m0.cv2", t_20_m0_cv2, 102400);
  // conv 20.cv2: 1x1 s1, 128->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_19, w_20_cv2, b_20_cv2, t_mid, NO_ACTIVATION, 0.012709109112620354, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_20_cv2, 0.08890121430158615, -0.00016096224135253578, WS);
  c_isilu += read_cycles() - t1;
  CK("20.cv2", t_20_cv2, 102400);
  // concat 20.cat = 20.m0.cv2 + 20.cv2
  t0 = read_cycles();
  concat_nhwc(t_20_cat, 40, 40, 128, 0, t_20_m0_cv2, 64);
  concat_nhwc(t_20_cat, 40, 40, 128, 64, t_20_cv2, 64);
  c_cpu += read_cycles() - t0;
  CK("20.cat", t_20_cat, 204800);
  // conv 20: 1x1 s1, 128->128 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 128, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_20_cat, w_20, b_20, t_mid, NO_ACTIVATION, 0.00637021753937006, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 128, t_mid, t_20, 0.2633858919143677, -0.0010752680245786905, WS);
  c_isilu += read_cycles() - t1;
  CK("20", t_20, 204800);
  // conv 21: 3x3 s2, 128->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 128, 20, 20, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_20, w_21, b_21, t_mid, NO_ACTIVATION, 0.0069061447866261005, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_21, 0.08976577967405319, -0.00012489876826293766, WS);
  c_isilu += read_cycles() - t1;
  CK("21", t_21, 51200);
  // concat 22 = 21 + 10
  t0 = read_cycles();
  concat_nhwc(t_22, 20, 20, 256, 0, t_21, 128);
  concat_nhwc(t_22, 20, 20, 256, 128, t_10, 128);
  c_cpu += read_cycles() - t0;
  CK("22", t_22, 102400);
  // conv 23.cv1: 1x1 s1, 256->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_22, w_23_cv1, b_23_cv1, t_mid, NO_ACTIVATION, 0.0077261547558009624, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_23_cv1, 0.11996093392372131, -0.0002937516546808183, WS);
  c_isilu += read_cycles() - t1;
  CK("23.cv1", t_23_cv1, 51200);
  // conv 23.m0.cv1: 1x1 s1, 128->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_23_cv1, w_23_m0_cv1, b_23_m0_cv1, t_mid, NO_ACTIVATION, 0.010306162759661674, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_23_m0_cv1, 0.08642017841339111, -0.00016670483455527574, WS);
  c_isilu += read_cycles() - t1;
  CK("23.m0.cv1", t_23_m0_cv1, 51200);
  // conv 23.m0.cv2: 3x3 s1, 128->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 128, 20, 20, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_23_m0_cv1, w_23_m0_cv2, b_23_m0_cv2, t_mid, NO_ACTIVATION, 0.004353267606347799, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_23_m0_cv2, 0.13032172620296478, -0.000416553724789992, WS);
  c_isilu += read_cycles() - t1;
  CK("23.m0.cv2", t_23_m0_cv2, 51200);
  // conv 23.cv2: 1x1 s1, 256->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_22, w_23_cv2, b_23_cv2, t_mid, NO_ACTIVATION, 0.0058882650919258595, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_23_cv2, 0.12749083340168, -0.0003899935691151768, WS);
  c_isilu += read_cycles() - t1;
  CK("23.cv2", t_23_cv2, 51200);
  // concat 23.cat = 23.m0.cv2 + 23.cv2
  t0 = read_cycles();
  concat_nhwc(t_23_cat, 20, 20, 256, 0, t_23_m0_cv2, 128);
  concat_nhwc(t_23_cat, 20, 20, 256, 128, t_23_cv2, 128);
  c_cpu += read_cycles() - t0;
  CK("23.cat", t_23_cat, 102400);
  // conv 23: 1x1 s1, 256->256 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 256, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_23_cat, w_23, b_23, t_mid, NO_ACTIVATION, 0.006066125817596912, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 256, t_mid, t_23, 0.23298664391040802, -0.0008413830073550344, WS);
  c_isilu += read_cycles() - t1;
  CK("23", t_23, 102400);
  // conv 24.d0: 1x1 s1, 64->255 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 64, 255, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_17, w_24_d0, b_24_d0, t_24_d0, NO_ACTIVATION, 0.0061538610607385635, 1, 0, 0, WS);
  gemmini_fence();
  c_conv += read_cycles() - t0;
  CK("24.d0", t_24_d0, 1632000);
  // conv 24.d1: 1x1 s1, 128->255 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 255, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_20, w_24_d1, b_24_d1, t_24_d1, NO_ACTIVATION, 0.006480304524302483, 1, 0, 0, WS);
  gemmini_fence();
  c_conv += read_cycles() - t0;
  CK("24.d1", t_24_d1, 408000);
  // conv 24.d2: 1x1 s1, 256->255 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 255, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_23, w_24_d2, b_24_d2, t_24_d2, NO_ACTIVATION, 0.008665303699672222, 1, 0, 0, WS);
  gemmini_fence();
  c_conv += read_cycles() - t0;
  CK("24.d2", t_24_d2, 102000);
}

#ifdef __linux__
// Sob o pk, a memoria e virtual e as paginas dos vetores so existem depois do primeiro acesso
// da CPU. Se o primeiro acesso for do Gemmini, a instrucao dele e interrompida e refeita, e
// uma conv pode acumular duas vezes. Por isso, antes do lote, a CPU toca todas as paginas
// (no Linux, os testes do Gemmini fazem o mesmo com mlockall).
static void toca_memoria(void) {
  volatile long long soma = 0;
  for (size_t i = 0; i < 1638400; i += 4096) ((volatile elem_t *)t_0)[i] = 0;
  ((volatile elem_t *)t_0)[1638399] = 0;
  for (size_t i = 0; i < 819200; i += 4096) ((volatile elem_t *)t_1)[i] = 0;
  ((volatile elem_t *)t_1)[819199] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_2_cv1)[i] = 0;
  ((volatile elem_t *)t_2_cv1)[409599] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_2_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_2_m0_cv1)[409599] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_2_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_2_m0_cv2)[409599] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_2_m0)[i] = 0;
  ((volatile elem_t *)t_2_m0)[409599] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_2_cv2)[i] = 0;
  ((volatile elem_t *)t_2_cv2)[409599] = 0;
  for (size_t i = 0; i < 819200; i += 4096) ((volatile elem_t *)t_2_cat)[i] = 0;
  ((volatile elem_t *)t_2_cat)[819199] = 0;
  for (size_t i = 0; i < 819200; i += 4096) ((volatile elem_t *)t_2)[i] = 0;
  ((volatile elem_t *)t_2)[819199] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_3)[i] = 0;
  ((volatile elem_t *)t_3)[409599] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_4_cv1)[i] = 0;
  ((volatile elem_t *)t_4_cv1)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_4_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_4_m0_cv1)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_4_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_4_m0_cv2)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_4_m0)[i] = 0;
  ((volatile elem_t *)t_4_m0)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_4_m1_cv1)[i] = 0;
  ((volatile elem_t *)t_4_m1_cv1)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_4_m1_cv2)[i] = 0;
  ((volatile elem_t *)t_4_m1_cv2)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_4_m1)[i] = 0;
  ((volatile elem_t *)t_4_m1)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_4_cv2)[i] = 0;
  ((volatile elem_t *)t_4_cv2)[204799] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_4_cat)[i] = 0;
  ((volatile elem_t *)t_4_cat)[409599] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_4)[i] = 0;
  ((volatile elem_t *)t_4)[409599] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_5)[i] = 0;
  ((volatile elem_t *)t_5)[204799] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_cv1)[i] = 0;
  ((volatile elem_t *)t_6_cv1)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_6_m0_cv1)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_6_m0_cv2)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_m0)[i] = 0;
  ((volatile elem_t *)t_6_m0)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_m1_cv1)[i] = 0;
  ((volatile elem_t *)t_6_m1_cv1)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_m1_cv2)[i] = 0;
  ((volatile elem_t *)t_6_m1_cv2)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_m1)[i] = 0;
  ((volatile elem_t *)t_6_m1)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_m2_cv1)[i] = 0;
  ((volatile elem_t *)t_6_m2_cv1)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_m2_cv2)[i] = 0;
  ((volatile elem_t *)t_6_m2_cv2)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_m2)[i] = 0;
  ((volatile elem_t *)t_6_m2)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_6_cv2)[i] = 0;
  ((volatile elem_t *)t_6_cv2)[102399] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_6_cat)[i] = 0;
  ((volatile elem_t *)t_6_cat)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_6)[i] = 0;
  ((volatile elem_t *)t_6)[204799] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_7)[i] = 0;
  ((volatile elem_t *)t_7)[102399] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_8_cv1)[i] = 0;
  ((volatile elem_t *)t_8_cv1)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_8_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_8_m0_cv1)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_8_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_8_m0_cv2)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_8_m0)[i] = 0;
  ((volatile elem_t *)t_8_m0)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_8_cv2)[i] = 0;
  ((volatile elem_t *)t_8_cv2)[51199] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_8_cat)[i] = 0;
  ((volatile elem_t *)t_8_cat)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_8)[i] = 0;
  ((volatile elem_t *)t_8)[102399] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_9_cv1)[i] = 0;
  ((volatile elem_t *)t_9_cv1)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_9_mp1)[i] = 0;
  ((volatile elem_t *)t_9_mp1)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_9_mp2)[i] = 0;
  ((volatile elem_t *)t_9_mp2)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_9_mp3)[i] = 0;
  ((volatile elem_t *)t_9_mp3)[51199] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_9_cat)[i] = 0;
  ((volatile elem_t *)t_9_cat)[204799] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_9)[i] = 0;
  ((volatile elem_t *)t_9)[102399] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_10)[i] = 0;
  ((volatile elem_t *)t_10)[51199] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_11)[i] = 0;
  ((volatile elem_t *)t_11)[204799] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_12)[i] = 0;
  ((volatile elem_t *)t_12)[409599] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_13_cv1)[i] = 0;
  ((volatile elem_t *)t_13_cv1)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_13_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_13_m0_cv1)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_13_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_13_m0_cv2)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_13_cv2)[i] = 0;
  ((volatile elem_t *)t_13_cv2)[102399] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_13_cat)[i] = 0;
  ((volatile elem_t *)t_13_cat)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_13)[i] = 0;
  ((volatile elem_t *)t_13)[204799] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_14)[i] = 0;
  ((volatile elem_t *)t_14)[102399] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_15)[i] = 0;
  ((volatile elem_t *)t_15)[409599] = 0;
  for (size_t i = 0; i < 819200; i += 4096) ((volatile elem_t *)t_16)[i] = 0;
  ((volatile elem_t *)t_16)[819199] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_17_cv1)[i] = 0;
  ((volatile elem_t *)t_17_cv1)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_17_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_17_m0_cv1)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_17_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_17_m0_cv2)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_17_cv2)[i] = 0;
  ((volatile elem_t *)t_17_cv2)[204799] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_17_cat)[i] = 0;
  ((volatile elem_t *)t_17_cat)[409599] = 0;
  for (size_t i = 0; i < 409600; i += 4096) ((volatile elem_t *)t_17)[i] = 0;
  ((volatile elem_t *)t_17)[409599] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_18)[i] = 0;
  ((volatile elem_t *)t_18)[102399] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_19)[i] = 0;
  ((volatile elem_t *)t_19)[204799] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_20_cv1)[i] = 0;
  ((volatile elem_t *)t_20_cv1)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_20_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_20_m0_cv1)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_20_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_20_m0_cv2)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_20_cv2)[i] = 0;
  ((volatile elem_t *)t_20_cv2)[102399] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_20_cat)[i] = 0;
  ((volatile elem_t *)t_20_cat)[204799] = 0;
  for (size_t i = 0; i < 204800; i += 4096) ((volatile elem_t *)t_20)[i] = 0;
  ((volatile elem_t *)t_20)[204799] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_21)[i] = 0;
  ((volatile elem_t *)t_21)[51199] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_22)[i] = 0;
  ((volatile elem_t *)t_22)[102399] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_23_cv1)[i] = 0;
  ((volatile elem_t *)t_23_cv1)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_23_m0_cv1)[i] = 0;
  ((volatile elem_t *)t_23_m0_cv1)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_23_m0_cv2)[i] = 0;
  ((volatile elem_t *)t_23_m0_cv2)[51199] = 0;
  for (size_t i = 0; i < 51200; i += 4096) ((volatile elem_t *)t_23_cv2)[i] = 0;
  ((volatile elem_t *)t_23_cv2)[51199] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_23_cat)[i] = 0;
  ((volatile elem_t *)t_23_cat)[102399] = 0;
  for (size_t i = 0; i < 102400; i += 4096) ((volatile elem_t *)t_23)[i] = 0;
  ((volatile elem_t *)t_23)[102399] = 0;
  for (size_t i = 0; i < 1632000; i += 4096) ((volatile elem_t *)t_24_d0)[i] = 0;
  ((volatile elem_t *)t_24_d0)[1631999] = 0;
  for (size_t i = 0; i < 408000; i += 4096) ((volatile elem_t *)t_24_d1)[i] = 0;
  ((volatile elem_t *)t_24_d1)[407999] = 0;
  for (size_t i = 0; i < 102000; i += 4096) ((volatile elem_t *)t_24_d2)[i] = 0;
  ((volatile elem_t *)t_24_d2)[101999] = 0;
  for (size_t i = 0; i < 1638400; i += 4096) ((volatile elem_t *)t_mid)[i] = 0;
  ((volatile elem_t *)t_mid)[1638399] = 0;
  for (size_t i = 0; i < 1228800; i += 4096) ((volatile elem_t *)t_img)[i] = 0;
  ((volatile elem_t *)t_img)[1228799] = 0;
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
  while (k < max && fread(t_img, 1, 1228800, f) == 1228800) {
    rede();
    printf("I %d", k);
    { long long s = 0, h = 0; for (size_t i = 0; i < 1632000; i++) { s += t_24_d0[i]; h += (long long)((i % 251) + 1) * t_24_d0[i]; } printf(" %lld %lld", s, h); }
    { long long s = 0, h = 0; for (size_t i = 0; i < 408000; i++) { s += t_24_d1[i]; h += (long long)((i % 251) + 1) * t_24_d1[i]; } printf(" %lld %lld", s, h); }
    { long long s = 0, h = 0; for (size_t i = 0; i < 102000; i++) { s += t_24_d2[i]; h += (long long)((i % 251) + 1) * t_24_d2[i]; } printf(" %lld %lld", s, h); }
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
    {t_24_d0, 80, 80, 0.20580823719501495, 8.0, {{10.0, 13.0}, {16.0, 30.0}, {33.0, 23.0}}},
    {t_24_d1, 40, 40, 0.18783126771450043, 16.0, {{30.0, 61.0}, {62.0, 45.0}, {59.0, 119.0}}},
    {t_24_d2, 20, 20, 0.11712335050106049, 32.0, {{116.0, 90.0}, {156.0, 198.0}, {373.0, 326.0}}},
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
