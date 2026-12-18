// yolov5n.c — YOLOv5n inteira no Gemmini com i-SiLU (gerado por yolo_int.py gera; nao edite).
// Imagem data/images/bus.jpg, 320x320. Compare a saida com yolov5n_esperado.txt (compara_yolo.py).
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
#if CHECKSUMS
#define CK(nome, x, n) checksum(nome, x, n)
#else
#define CK(nome, x, n)
#endif

int main() {
  gemmini_flush(0);
  uint64_t t0, t1, c_conv = 0, c_isilu = 0, c_soma = 0, c_cpu = 0, c_cabeca = 0;
  CK("img", t_img, 307200);
  // conv 0: 6x6 s2, 3->16 canais, 160x160
  t0 = read_cycles();
  tiled_conv_auto(1, 320, 320, 3, 16, 160, 160, 2, 1, 1, 2, 6, false, false, false, false, false,
      t_img, w_0, b_0, t_mid, NO_ACTIVATION, 0.002532222308218479, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(25600, 16, t_mid, t_0, 0.2840833365917206, -0.001250901841558516, WS);
  c_isilu += read_cycles() - t1;
  CK("0", t_0, 409600);
  // conv 1: 3x3 s2, 16->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 160, 160, 16, 32, 80, 80, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_0, w_1, b_1, t_mid, NO_ACTIVATION, 0.006448871921747923, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_1, 1.027199387550354, -0.018513265997171402, WS);
  c_isilu += read_cycles() - t1;
  CK("1", t_1, 204800);
  // conv 2.cv1: 1x1 s1, 32->16 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 16, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_1, w_2_cv1, b_2_cv1, t_mid, NO_ACTIVATION, 0.01310824416577816, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 16, t_mid, t_2_cv1, 0.4305737614631653, -0.005888249259442091, WS);
  c_isilu += read_cycles() - t1;
  CK("2.cv1", t_2_cv1, 102400);
  // conv 2.m0.cv1: 1x1 s1, 16->16 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 16, 16, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_2_cv1, w_2_m0_cv1, b_2_m0_cv1, t_mid, NO_ACTIVATION, 0.019585996866226196, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 16, t_mid, t_2_m0_cv1, 0.2701823115348816, -0.002215665066614747, WS);
  c_isilu += read_cycles() - t1;
  CK("2.m0.cv1", t_2_m0_cv1, 102400);
  // conv 2.m0.cv2: 3x3 s1, 16->16 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 16, 16, 80, 80, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_2_m0_cv1, w_2_m0_cv2, b_2_m0_cv2, t_mid, NO_ACTIVATION, 0.005734604317694902, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 16, t_mid, t_2_m0_cv2, 0.1789080947637558, -0.000522092857863754, WS);
  c_isilu += read_cycles() - t1;
  CK("2.m0.cv2", t_2_m0_cv2, 102400);
  // soma residual 2.m0 = 2.cv1 + 2.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(6400, 16, 0.6476207375526428, 0.5239700675010681, 1.0,
      t_2_cv1, t_2_m0_cv2, t_2_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("2.m0", t_2_m0, 102400);
  // conv 2.cv2: 1x1 s1, 32->16 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 16, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_1, w_2_cv2, b_2_cv2, t_mid, NO_ACTIVATION, 0.009084295481443405, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 16, t_mid, t_2_cv2, 1.0125579833984375, -0.04959340766072273, WS);
  c_isilu += read_cycles() - t1;
  CK("2.cv2", t_2_cv2, 102400);
  // concat 2.cat = 2.m0 + 2.cv2
  t0 = read_cycles();
  concat_nhwc(t_2_cat, 80, 80, 32, 0, t_2_m0, 16);
  concat_nhwc(t_2_cat, 80, 80, 32, 16, t_2_cv2, 16);
  c_cpu += read_cycles() - t0;
  CK("2.cat", t_2_cat, 204800);
  // conv 2: 1x1 s1, 32->32 canais, 80x80
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 32, 80, 80, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_2_cat, w_2, b_2, t_mid, NO_ACTIVATION, 0.01598941907286644, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(6400, 32, t_mid, t_2, 0.14160366356372833, -0.0003306043508928269, WS);
  c_isilu += read_cycles() - t1;
  CK("2", t_2, 204800);
  // conv 3: 3x3 s2, 32->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 80, 80, 32, 64, 40, 40, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_2, w_3, b_3, t_mid, NO_ACTIVATION, 0.004645675886422396, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_3, 0.1192929670214653, -0.00035748971276916564, WS);
  c_isilu += read_cycles() - t1;
  CK("3", t_3, 102400);
  // conv 4.cv1: 1x1 s1, 64->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 32, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_3, w_4_cv1, b_4_cv1, t_mid, NO_ACTIVATION, 0.007416668348014355, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_4_cv1, 0.04318369925022125, -4.4906846596859396e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.cv1", t_4_cv1, 51200);
  // conv 4.m0.cv1: 1x1 s1, 32->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 32, 32, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_4_cv1, w_4_m0_cv1, b_4_m0_cv1, t_mid, NO_ACTIVATION, 0.00936867855489254, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_4_m0_cv1, 0.052540287375450134, -4.982340396963991e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m0.cv1", t_4_m0_cv1, 51200);
  // conv 4.m0.cv2: 3x3 s1, 32->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 32, 32, 40, 40, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_4_m0_cv1, w_4_m0_cv2, b_4_m0_cv2, t_mid, NO_ACTIVATION, 0.004517038818448782, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_4_m0_cv2, 0.06018603965640068, -7.742970046820119e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m0.cv2", t_4_m0_cv2, 51200);
  // soma residual 4.m0 = 4.cv1 + 4.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(1600, 32, 0.5827785134315491, 0.9150320291519165, 1.0,
      t_4_cv1, t_4_m0_cv2, t_4_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("4.m0", t_4_m0, 51200);
  // conv 4.m1.cv1: 1x1 s1, 32->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 32, 32, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_4_m0, w_4_m1_cv1, b_4_m1_cv1, t_mid, NO_ACTIVATION, 0.009369948878884315, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_4_m1_cv1, 0.05900951474905014, -7.723814633209258e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m1.cv1", t_4_m1_cv1, 51200);
  // conv 4.m1.cv2: 3x3 s1, 32->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 32, 32, 40, 40, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_4_m1_cv1, w_4_m1_cv2, b_4_m1_cv2, t_mid, NO_ACTIVATION, 0.003627106314525008, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_4_m1_cv2, 0.09692101925611496, -0.00018389368779025972, WS);
  c_isilu += read_cycles() - t1;
  CK("4.m1.cv2", t_4_m1_cv2, 51200);
  // soma residual 4.m1 = 4.m0 + 4.m1.cv2
  t0 = read_cycles();
  tiled_resadd_auto(1600, 32, 0.5295624732971191, 0.8520416617393494, 1.0,
      t_4_m0, t_4_m1_cv2, t_4_m1, false, WS);
  c_soma += read_cycles() - t0;
  CK("4.m1", t_4_m1, 51200);
  // conv 4.cv2: 1x1 s1, 64->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 32, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_3, w_4_cv2, b_4_cv2, t_mid, NO_ACTIVATION, 0.011557466350495815, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_4_cv2, 0.09700323641300201, -0.00015708417049609125, WS);
  c_isilu += read_cycles() - t1;
  CK("4.cv2", t_4_cv2, 51200);
  // concat 4.cat = 4.m1 + 4.cv2
  t0 = read_cycles();
  concat_nhwc(t_4_cat, 40, 40, 64, 0, t_4_m1, 32);
  concat_nhwc(t_4_cat, 40, 40, 64, 32, t_4_cv2, 32);
  c_cpu += read_cycles() - t0;
  CK("4.cat", t_4_cat, 102400);
  // conv 4: 1x1 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_4_cat, w_4, b_4, t_mid, NO_ACTIVATION, 0.007132117636501789, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_4, 0.06835290044546127, -7.187952724052593e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("4", t_4, 102400);
  // conv 5: 3x3 s2, 64->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 128, 20, 20, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_4, w_5, b_5, t_mid, NO_ACTIVATION, 0.011139562353491783, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_5, 0.08091725409030914, -0.00015802367124706507, WS);
  c_isilu += read_cycles() - t1;
  CK("5", t_5, 51200);
  // conv 6.cv1: 1x1 s1, 128->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_5, w_6_cv1, b_6_cv1, t_mid, NO_ACTIVATION, 0.0048515088856220245, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_6_cv1, 0.054769858717918396, -0.0001523448299849406, WS);
  c_isilu += read_cycles() - t1;
  CK("6.cv1", t_6_cv1, 25600);
  // conv 6.m0.cv1: 1x1 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_cv1, w_6_m0_cv1, b_6_m0_cv1, t_mid, NO_ACTIVATION, 0.004984506871551275, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_6_m0_cv1, 0.09505067020654678, -0.00014003756223246455, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m0.cv1", t_6_m0_cv1, 25600);
  // conv 6.m0.cv2: 3x3 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_6_m0_cv1, w_6_m0_cv2, b_6_m0_cv2, t_mid, NO_ACTIVATION, 0.00840262696146965, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_6_m0_cv2, 0.037848129868507385, -2.73549940175144e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m0.cv2", t_6_m0_cv2, 25600);
  // soma residual 6.m0 = 6.cv1 + 6.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(400, 64, 0.39743807911872864, 0.7304137945175171, 1.0,
      t_6_cv1, t_6_m0_cv2, t_6_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("6.m0", t_6_m0, 25600);
  // conv 6.m1.cv1: 1x1 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_m0, w_6_m1_cv1, b_6_m1_cv1, t_mid, NO_ACTIVATION, 0.014486407861113548, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_6_m1_cv1, 0.0649028867483139, -6.781964475521818e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m1.cv1", t_6_m1_cv1, 25600);
  // conv 6.m1.cv2: 3x3 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_6_m1_cv1, w_6_m1_cv2, b_6_m1_cv2, t_mid, NO_ACTIVATION, 0.006134626921266317, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_6_m1_cv2, 0.05622260272502899, -4.903403532807715e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m1.cv2", t_6_m1_cv2, 25600);
  // soma residual 6.m1 = 6.m0 + 6.m1.cv2
  t0 = read_cycles();
  tiled_resadd_auto(400, 64, 0.5516626834869385, 0.7368534207344055, 1.0,
      t_6_m0, t_6_m1_cv2, t_6_m1, false, WS);
  c_soma += read_cycles() - t0;
  CK("6.m1", t_6_m1, 25600);
  // conv 6.m2.cv1: 1x1 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_m1, w_6_m2_cv1, b_6_m2_cv1, t_mid, NO_ACTIVATION, 0.010868212208151817, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_6_m2_cv1, 0.06989238411188126, -7.739026477793232e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m2.cv1", t_6_m2_cv1, 25600);
  // conv 6.m2.cv2: 3x3 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_6_m2_cv1, w_6_m2_cv2, b_6_m2_cv2, t_mid, NO_ACTIVATION, 0.0058656358160078526, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_6_m2_cv2, 0.08798995614051819, -0.00012000629067188129, WS);
  c_isilu += read_cycles() - t1;
  CK("6.m2.cv2", t_6_m2_cv2, 25600);
  // soma residual 6.m2 = 6.m1 + 6.m2.cv2
  t0 = read_cycles();
  tiled_resadd_auto(400, 64, 0.7844743728637695, 0.9053572416305542, 1.0,
      t_6_m1, t_6_m2_cv2, t_6_m2, false, WS);
  c_soma += read_cycles() - t0;
  CK("6.m2", t_6_m2, 25600);
  // conv 6.cv2: 1x1 s1, 128->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_5, w_6_cv2, b_6_cv2, t_mid, NO_ACTIVATION, 0.007858945988118649, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_6_cv2, 0.0927739217877388, -0.00012735101336147636, WS);
  c_isilu += read_cycles() - t1;
  CK("6.cv2", t_6_cv2, 25600);
  // concat 6.cat = 6.m2 + 6.cv2
  t0 = read_cycles();
  concat_nhwc(t_6_cat, 20, 20, 128, 0, t_6_m2, 64);
  concat_nhwc(t_6_cat, 20, 20, 128, 64, t_6_cv2, 64);
  c_cpu += read_cycles() - t0;
  CK("6.cat", t_6_cat, 51200);
  // conv 6: 1x1 s1, 128->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_6_cat, w_6, b_6, t_mid, NO_ACTIVATION, 0.006768305320292711, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_6, 0.0753432884812355, -7.385152275674045e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("6", t_6, 51200);
  // conv 7: 3x3 s2, 128->256 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 256, 10, 10, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_6, w_7, b_7, t_mid, NO_ACTIVATION, 0.004622424487024546, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 256, t_mid, t_7, 0.07440683245658875, -8.9241613750346e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("7", t_7, 25600);
  // conv 8.cv1: 1x1 s1, 256->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 256, 128, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_7, w_8_cv1, b_8_cv1, t_mid, NO_ACTIVATION, 0.00603803526610136, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_8_cv1, 0.051240574568510056, -3.94786948163528e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("8.cv1", t_8_cv1, 12800);
  // conv 8.m0.cv1: 1x1 s1, 128->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 128, 128, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_8_cv1, w_8_m0_cv1, b_8_m0_cv1, t_mid, NO_ACTIVATION, 0.015518448315560818, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_8_m0_cv1, 0.133344829082489, -0.00027560305898077786, WS);
  c_isilu += read_cycles() - t1;
  CK("8.m0.cv1", t_8_m0_cv1, 12800);
  // conv 8.m0.cv2: 3x3 s1, 128->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 128, 128, 10, 10, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_8_m0_cv1, w_8_m0_cv2, b_8_m0_cv2, t_mid, NO_ACTIVATION, 0.0062100873328745365, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_8_m0_cv2, 0.1002776101231575, -0.0001571307220729068, WS);
  c_isilu += read_cycles() - t1;
  CK("8.m0.cv2", t_8_m0_cv2, 12800);
  // soma residual 8.m0 = 8.cv1 + 8.m0.cv2
  t0 = read_cycles();
  tiled_resadd_auto(100, 128, 0.5222675204277039, 0.9834780693054199, 1.0,
      t_8_cv1, t_8_m0_cv2, t_8_m0, false, WS);
  c_soma += read_cycles() - t0;
  CK("8.m0", t_8_m0, 12800);
  // conv 8.cv2: 1x1 s1, 256->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 256, 128, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_7, w_8_cv2, b_8_cv2, t_mid, NO_ACTIVATION, 0.007362077943980694, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_8_cv2, 0.07956662774085999, -7.719811401329935e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("8.cv2", t_8_cv2, 12800);
  // concat 8.cat = 8.m0 + 8.cv2
  t0 = read_cycles();
  concat_nhwc(t_8_cat, 10, 10, 256, 0, t_8_m0, 128);
  concat_nhwc(t_8_cat, 10, 10, 256, 128, t_8_cv2, 128);
  c_cpu += read_cycles() - t0;
  CK("8.cat", t_8_cat, 25600);
  // conv 8: 1x1 s1, 256->256 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 256, 256, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_8_cat, w_8, b_8, t_mid, NO_ACTIVATION, 0.007593028713017702, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 256, t_mid, t_8, 0.10506956279277802, -0.0002762520161923021, WS);
  c_isilu += read_cycles() - t1;
  CK("8", t_8, 25600);
  // conv 9.cv1: 1x1 s1, 256->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 256, 128, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_8, w_9_cv1, b_9_cv1, t_mid, NO_ACTIVATION, 0.007680394221097231, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_9_cv1, 0.049213606864213943, -3.761313928407617e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("9.cv1", t_9_cv1, 12800);
  t0 = read_cycles();
  maxpool5_nhwc(t_9_cv1, t_9_mp1, 10, 10, 128);
  c_cpu += read_cycles() - t0;
  CK("9.mp1", t_9_mp1, 12800);
  t0 = read_cycles();
  maxpool5_nhwc(t_9_mp1, t_9_mp2, 10, 10, 128);
  c_cpu += read_cycles() - t0;
  CK("9.mp2", t_9_mp2, 12800);
  t0 = read_cycles();
  maxpool5_nhwc(t_9_mp2, t_9_mp3, 10, 10, 128);
  c_cpu += read_cycles() - t0;
  CK("9.mp3", t_9_mp3, 12800);
  // concat 9.cat = 9.cv1 + 9.mp1 + 9.mp2 + 9.mp3
  t0 = read_cycles();
  concat_nhwc(t_9_cat, 10, 10, 512, 0, t_9_cv1, 128);
  concat_nhwc(t_9_cat, 10, 10, 512, 128, t_9_mp1, 128);
  concat_nhwc(t_9_cat, 10, 10, 512, 256, t_9_mp2, 128);
  concat_nhwc(t_9_cat, 10, 10, 512, 384, t_9_mp3, 128);
  c_cpu += read_cycles() - t0;
  CK("9.cat", t_9_cat, 51200);
  // conv 9: 1x1 s1, 512->256 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 512, 256, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_9_cat, w_9, b_9, t_mid, NO_ACTIVATION, 0.005712659563869238, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 256, t_mid, t_9, 0.05680412799119949, -5.041728218202479e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("9", t_9, 25600);
  // conv 10: 1x1 s1, 256->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 256, 128, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_9, w_10, b_10, t_mid, NO_ACTIVATION, 0.014358625747263432, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_10, 0.07360580563545227, -6.885919719934464e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("10", t_10, 12800);
  t0 = read_cycles();
  upsample2_nhwc(t_10, t_11, 10, 10, 128);
  c_cpu += read_cycles() - t0;
  CK("11", t_11, 51200);
  // concat 12 = 11 + 6
  t0 = read_cycles();
  concat_nhwc(t_12, 20, 20, 256, 0, t_11, 128);
  concat_nhwc(t_12, 20, 20, 256, 128, t_6, 128);
  c_cpu += read_cycles() - t0;
  CK("12", t_12, 102400);
  // conv 13.cv1: 1x1 s1, 256->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_12, w_13_cv1, b_13_cv1, t_mid, NO_ACTIVATION, 0.008309004828333855, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_13_cv1, 0.061266835778951645, -0.0001049808124662377, WS);
  c_isilu += read_cycles() - t1;
  CK("13.cv1", t_13_cv1, 25600);
  // conv 13.m0.cv1: 1x1 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_13_cv1, w_13_m0_cv1, b_13_m0_cv1, t_mid, NO_ACTIVATION, 0.006358082871884108, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_13_m0_cv1, 0.0714927390217781, -0.0001008905892376788, WS);
  c_isilu += read_cycles() - t1;
  CK("13.m0.cv1", t_13_m0_cv1, 25600);
  // conv 13.m0.cv2: 3x3 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_13_m0_cv1, w_13_m0_cv2, b_13_m0_cv2, t_mid, NO_ACTIVATION, 0.0049058543518185616, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_13_m0_cv2, 0.08362651616334915, -0.00010840025788638741, WS);
  c_isilu += read_cycles() - t1;
  CK("13.m0.cv2", t_13_m0_cv2, 25600);
  // conv 13.cv2: 1x1 s1, 256->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 256, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_12, w_13_cv2, b_13_cv2, t_mid, NO_ACTIVATION, 0.009649395011365414, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_13_cv2, 0.05540510639548302, -3.1524461519438773e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("13.cv2", t_13_cv2, 25600);
  // concat 13.cat = 13.m0.cv2 + 13.cv2
  t0 = read_cycles();
  concat_nhwc(t_13_cat, 20, 20, 128, 0, t_13_m0_cv2, 64);
  concat_nhwc(t_13_cat, 20, 20, 128, 64, t_13_cv2, 64);
  c_cpu += read_cycles() - t0;
  CK("13.cat", t_13_cat, 51200);
  // conv 13: 1x1 s1, 128->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_13_cat, w_13, b_13, t_mid, NO_ACTIVATION, 0.008026976138353348, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_13, 0.10223831981420517, -0.00027304142713546753, WS);
  c_isilu += read_cycles() - t1;
  CK("13", t_13, 51200);
  // conv 14: 1x1 s1, 128->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_13, w_14, b_14, t_mid, NO_ACTIVATION, 0.0056783766485750675, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_14, 0.09368845075368881, -0.0001850940752774477, WS);
  c_isilu += read_cycles() - t1;
  CK("14", t_14, 25600);
  t0 = read_cycles();
  upsample2_nhwc(t_14, t_15, 20, 20, 64);
  c_cpu += read_cycles() - t0;
  CK("15", t_15, 102400);
  // concat 16 = 15 + 4
  t0 = read_cycles();
  concat_nhwc(t_16, 40, 40, 128, 0, t_15, 64);
  concat_nhwc(t_16, 40, 40, 128, 64, t_4, 64);
  c_cpu += read_cycles() - t0;
  CK("16", t_16, 204800);
  // conv 17.cv1: 1x1 s1, 128->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 32, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_16, w_17_cv1, b_17_cv1, t_mid, NO_ACTIVATION, 0.007266433909535408, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_17_cv1, 0.05807424336671829, -0.00014121636922936887, WS);
  c_isilu += read_cycles() - t1;
  CK("17.cv1", t_17_cv1, 51200);
  // conv 17.m0.cv1: 1x1 s1, 32->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 32, 32, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_17_cv1, w_17_m0_cv1, b_17_m0_cv1, t_mid, NO_ACTIVATION, 0.007151263300329447, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_17_m0_cv1, 0.049294013530015945, -4.665258165914565e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("17.m0.cv1", t_17_m0_cv1, 51200);
  // conv 17.m0.cv2: 3x3 s1, 32->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 32, 32, 40, 40, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_17_m0_cv1, w_17_m0_cv2, b_17_m0_cv2, t_mid, NO_ACTIVATION, 0.003789648413658142, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_17_m0_cv2, 0.13314756751060486, -0.00058912014355883, WS);
  c_isilu += read_cycles() - t1;
  CK("17.m0.cv2", t_17_m0_cv2, 51200);
  // conv 17.cv2: 1x1 s1, 128->32 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 128, 32, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_16, w_17_cv2, b_17_cv2, t_mid, NO_ACTIVATION, 0.005829609464854002, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 32, t_mid, t_17_cv2, 0.12292426824569702, -0.000463571836007759, WS);
  c_isilu += read_cycles() - t1;
  CK("17.cv2", t_17_cv2, 51200);
  // concat 17.cat = 17.m0.cv2 + 17.cv2
  t0 = read_cycles();
  concat_nhwc(t_17_cat, 40, 40, 64, 0, t_17_m0_cv2, 32);
  concat_nhwc(t_17_cat, 40, 40, 64, 32, t_17_cv2, 32);
  c_cpu += read_cycles() - t0;
  CK("17.cat", t_17_cat, 102400);
  // conv 17: 1x1 s1, 64->64 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_17_cat, w_17, b_17, t_mid, NO_ACTIVATION, 0.005831824615597725, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(1600, 64, t_mid, t_17, 0.3161184787750244, -0.0018773298943415284, WS);
  c_isilu += read_cycles() - t1;
  CK("17", t_17, 102400);
  // conv 18: 3x3 s2, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 64, 20, 20, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_17, w_18, b_18, t_mid, NO_ACTIVATION, 0.008292822167277336, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_18, 0.0716877430677414, -8.292186976177618e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("18", t_18, 25600);
  // concat 19 = 18 + 14
  t0 = read_cycles();
  concat_nhwc(t_19, 20, 20, 128, 0, t_18, 64);
  concat_nhwc(t_19, 20, 20, 128, 64, t_14, 64);
  c_cpu += read_cycles() - t0;
  CK("19", t_19, 51200);
  // conv 20.cv1: 1x1 s1, 128->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_19, w_20_cv1, b_20_cv1, t_mid, NO_ACTIVATION, 0.009151200763881207, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_20_cv1, 0.06310783326625824, -7.956031186040491e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("20.cv1", t_20_cv1, 25600);
  // conv 20.m0.cv1: 1x1 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_20_cv1, w_20_m0_cv1, b_20_m0_cv1, t_mid, NO_ACTIVATION, 0.007582813501358032, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_20_m0_cv1, 0.061240311712026596, -7.688315963605419e-05, WS);
  c_isilu += read_cycles() - t1;
  CK("20.m0.cv1", t_20_m0_cv1, 25600);
  // conv 20.m0.cv2: 3x3 s1, 64->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 64, 64, 20, 20, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_20_m0_cv1, w_20_m0_cv2, b_20_m0_cv2, t_mid, NO_ACTIVATION, 0.004794110544025898, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_20_m0_cv2, 0.11428698897361755, -0.00034197259810753167, WS);
  c_isilu += read_cycles() - t1;
  CK("20.m0.cv2", t_20_m0_cv2, 25600);
  // conv 20.cv2: 1x1 s1, 128->64 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 64, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_19, w_20_cv2, b_20_cv2, t_mid, NO_ACTIVATION, 0.012709109112620354, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 64, t_mid, t_20_cv2, 0.08890121430158615, -0.00016096224135253578, WS);
  c_isilu += read_cycles() - t1;
  CK("20.cv2", t_20_cv2, 25600);
  // concat 20.cat = 20.m0.cv2 + 20.cv2
  t0 = read_cycles();
  concat_nhwc(t_20_cat, 20, 20, 128, 0, t_20_m0_cv2, 64);
  concat_nhwc(t_20_cat, 20, 20, 128, 64, t_20_cv2, 64);
  c_cpu += read_cycles() - t0;
  CK("20.cat", t_20_cat, 51200);
  // conv 20: 1x1 s1, 128->128 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 128, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_20_cat, w_20, b_20, t_mid, NO_ACTIVATION, 0.00637021753937006, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(400, 128, t_mid, t_20, 0.2633858919143677, -0.0010752680245786905, WS);
  c_isilu += read_cycles() - t1;
  CK("20", t_20, 51200);
  // conv 21: 3x3 s2, 128->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 128, 10, 10, 2, 1, 1, 1, 3, false, false, false, false, false,
      t_20, w_21, b_21, t_mid, NO_ACTIVATION, 0.0069061447866261005, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_21, 0.08976577967405319, -0.00012489876826293766, WS);
  c_isilu += read_cycles() - t1;
  CK("21", t_21, 12800);
  // concat 22 = 21 + 10
  t0 = read_cycles();
  concat_nhwc(t_22, 10, 10, 256, 0, t_21, 128);
  concat_nhwc(t_22, 10, 10, 256, 128, t_10, 128);
  c_cpu += read_cycles() - t0;
  CK("22", t_22, 25600);
  // conv 23.cv1: 1x1 s1, 256->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 256, 128, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_22, w_23_cv1, b_23_cv1, t_mid, NO_ACTIVATION, 0.0077261547558009624, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_23_cv1, 0.11996093392372131, -0.0002937516546808183, WS);
  c_isilu += read_cycles() - t1;
  CK("23.cv1", t_23_cv1, 12800);
  // conv 23.m0.cv1: 1x1 s1, 128->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 128, 128, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_23_cv1, w_23_m0_cv1, b_23_m0_cv1, t_mid, NO_ACTIVATION, 0.010306162759661674, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_23_m0_cv1, 0.08642017841339111, -0.00016670483455527574, WS);
  c_isilu += read_cycles() - t1;
  CK("23.m0.cv1", t_23_m0_cv1, 12800);
  // conv 23.m0.cv2: 3x3 s1, 128->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 128, 128, 10, 10, 1, 1, 1, 1, 3, false, false, false, false, false,
      t_23_m0_cv1, w_23_m0_cv2, b_23_m0_cv2, t_mid, NO_ACTIVATION, 0.004353267606347799, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_23_m0_cv2, 0.13032172620296478, -0.000416553724789992, WS);
  c_isilu += read_cycles() - t1;
  CK("23.m0.cv2", t_23_m0_cv2, 12800);
  // conv 23.cv2: 1x1 s1, 256->128 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 256, 128, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_22, w_23_cv2, b_23_cv2, t_mid, NO_ACTIVATION, 0.0058882650919258595, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 128, t_mid, t_23_cv2, 0.12749083340168, -0.0003899935691151768, WS);
  c_isilu += read_cycles() - t1;
  CK("23.cv2", t_23_cv2, 12800);
  // concat 23.cat = 23.m0.cv2 + 23.cv2
  t0 = read_cycles();
  concat_nhwc(t_23_cat, 10, 10, 256, 0, t_23_m0_cv2, 128);
  concat_nhwc(t_23_cat, 10, 10, 256, 128, t_23_cv2, 128);
  c_cpu += read_cycles() - t0;
  CK("23.cat", t_23_cat, 25600);
  // conv 23: 1x1 s1, 256->256 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 256, 256, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_23_cat, w_23, b_23, t_mid, NO_ACTIVATION, 0.006066125817596912, 1, 0, 0, WS);
  gemmini_fence();
  t1 = read_cycles(); c_conv += t1 - t0;
  tiled_isilu_auto(100, 256, t_mid, t_23, 0.23298664391040802, -0.0008413830073550344, WS);
  c_isilu += read_cycles() - t1;
  CK("23", t_23, 25600);
  // conv 24.d0: 1x1 s1, 64->255 canais, 40x40
  t0 = read_cycles();
  tiled_conv_auto(1, 40, 40, 64, 255, 40, 40, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_17, w_24_d0, b_24_d0, t_24_d0, NO_ACTIVATION, 0.0061538610607385635, 1, 0, 0, WS);
  gemmini_fence();
  c_conv += read_cycles() - t0;
  CK("24.d0", t_24_d0, 408000);
  // conv 24.d1: 1x1 s1, 128->255 canais, 20x20
  t0 = read_cycles();
  tiled_conv_auto(1, 20, 20, 128, 255, 20, 20, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_20, w_24_d1, b_24_d1, t_24_d1, NO_ACTIVATION, 0.006480304524302483, 1, 0, 0, WS);
  gemmini_fence();
  c_conv += read_cycles() - t0;
  CK("24.d1", t_24_d1, 102000);
  // conv 24.d2: 1x1 s1, 256->255 canais, 10x10
  t0 = read_cycles();
  tiled_conv_auto(1, 10, 10, 256, 255, 10, 10, 1, 1, 1, 0, 1, false, false, false, false, false,
      t_23, w_24_d2, b_24_d2, t_24_d2, NO_ACTIVATION, 0.008665303699672222, 1, 0, 0, WS);
  gemmini_fence();
  c_conv += read_cycles() - t0;
  CK("24.d2", t_24_d2, 25500);

  static const nivel_t niveis[3] = {
    {t_24_d0, 40, 40, 0.20580823719501495, 8.0, {{10.0, 13.0}, {16.0, 30.0}, {33.0, 23.0}}},
    {t_24_d1, 20, 20, 0.18783126771450043, 16.0, {{30.0, 61.0}, {62.0, 45.0}, {59.0, 119.0}}},
    {t_24_d2, 10, 10, 0.11712335050106049, 32.0, {{116.0, 90.0}, {156.0, 198.0}, {373.0, 326.0}}},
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
