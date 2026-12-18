// yolo_cpu.h — partes da YOLOv5n que rodam na CPU (projeto YOLO no Gemmini, tarefa Y3).
// Tensores em NHWC (lote 1): x[(linha * W + coluna) * C + canal], INT8.
// Cada funcao faz a mesma conta do modelo NumPy (yolo_int.py).
#ifndef YOLO_CPU_H
#define YOLO_CPU_H

#include <stdio.h>
#include "include/gemmini.h"

// Soma e "hash" de um tensor, para comparar com yolov5n_esperado.txt
static void checksum(const char * nome, const elem_t * x, size_t n) {
  long long s = 0, h = 0;
  for (size_t i = 0; i < n; i++) {
    s += x[i];
    h += (long long)((i % 251) + 1) * x[i];
  }
  printf("T %s %lld %lld\n", nome, s, h);
}

// Max-pool 5x5, passo 1, borda 2 (o do SPPF); fora da imagem nao conta
static void maxpool5_nhwc(const elem_t * in, elem_t * out, int H, int W, int C) {
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      for (int c = 0; c < C; c++) {
        int m = -128;
        for (int dy = -2; dy <= 2; dy++) {
          const int yy = y + dy;
          if (yy < 0 || yy >= H) continue;
          for (int dx = -2; dx <= 2; dx++) {
            const int xx = x + dx;
            if (xx < 0 || xx >= W) continue;
            const int v = in[(yy * W + xx) * C + c];
            if (v > m) m = v;
          }
        }
        out[(y * W + x) * C + c] = m;
      }
}

// Upsample 2x, vizinho mais proximo: entrada H x W, saida 2H x 2W
static void upsample2_nhwc(const elem_t * in, elem_t * out, int H, int W, int C) {
  for (int y = 0; y < 2 * H; y++)
    for (int x = 0; x < 2 * W; x++) {
      const elem_t * src = in + ((y / 2) * W + (x / 2)) * C;
      elem_t * dst = out + (y * 2 * W + x) * C;
      for (int c = 0; c < C; c++) dst[c] = src[c];
    }
}

// Copia um tensor de C canais para os canais [off, off + C) de um tensor de Ctot canais
static void concat_nhwc(elem_t * out, int H, int W, int Ctot, int off, const elem_t * in, int C) {
  for (int p = 0; p < H * W; p++) {
    elem_t * dst = out + p * Ctot + off;
    const elem_t * src = in + p * C;
    for (int c = 0; c < C; c++) dst[c] = src[c];
  }
}

// ---------------------------------------------------------------------------
// Cabeca (Detect) da YOLOv5: sigmoide, caixas com ancoras e NMS
// ---------------------------------------------------------------------------

#define YOLO_NA 3
#define YOLO_NC 80
#define YOLO_NO (YOLO_NC + 5)
#define YOLO_MAX_CAND 4000

typedef struct {
  const elem_t * q;       // saida INT8 da conv final, NHWC com 3*85 canais
  int h, w;
  float scale;            // valor real = q * scale
  float stride;           // 8, 16 ou 32
  float anchors[YOLO_NA][2];   // em pixels
} nivel_t;

typedef struct {
  float x1, y1, x2, y2, conf;
  int cls;
} caixa_t;

static caixa_t yolo_cand[YOLO_MAX_CAND];
static char yolo_fora[YOLO_MAX_CAND];

// exp(x) sem libm (no bare-metal, o -lm vem antes dos objetos na linha de compilacao e
// o expf nao e encontrado): exp(x) = 2^k * exp(r), |r| <= ln2/2, polinomio de grau 6.
static float yolo_exp(float x) {
  if (x > 88.0f) x = 88.0f;
  if (x < -88.0f) return 0.0f;
  const float ln2 = 0.69314718056f;
  int k = (int)(x / ln2 + (x >= 0 ? 0.5f : -0.5f));
  const float r = x - k * ln2;
  float e = 1.0f + r * (1.0f + r * (0.5f + r * (1.0f / 6 + r * (1.0f / 24 + r * (1.0f / 120 + r * (1.0f / 720))))));
  union { float f; int32_t i; } u;
  u.i = (k + 127) << 23;      // 2^k
  return e * u.f;
}

static float yolo_sigm(float v) { return 1.0f / (1.0f + yolo_exp(-v)); }

static float yolo_iou(const caixa_t * a, const caixa_t * b) {
  const float x1 = a->x1 > b->x1 ? a->x1 : b->x1, y1 = a->y1 > b->y1 ? a->y1 : b->y1;
  const float x2 = a->x2 < b->x2 ? a->x2 : b->x2, y2 = a->y2 < b->y2 ? a->y2 : b->y2;
  const float iw = x2 - x1 > 0 ? x2 - x1 : 0, ih = y2 - y1 > 0 ? y2 - y1 : 0;
  const float inter = iw * ih;
  const float ua = (a->x2 - a->x1) * (a->y2 - a->y1) + (b->x2 - b->x1) * (b->y2 - b->y1) - inter;
  return ua > 0 ? inter / ua : 0;
}

// Imprime as deteccoes como "D classe conf*1000 x1*10 y1*10 x2*10 y2*10" e devolve quantas sao
static int yolo_decode_nms(const nivel_t * nv, int n_niveis, float conf_thres, float iou_thres) {
  int n = 0;
  for (int l = 0; l < n_niveis; l++) {
    const nivel_t * L = &nv[l];
    for (int y = 0; y < L->h; y++)
      for (int x = 0; x < L->w; x++)
        for (int a = 0; a < YOLO_NA; a++) {
          const elem_t * p = L->q + (y * L->w + x) * (YOLO_NA * YOLO_NO) + a * YOLO_NO;
          const float obj = yolo_sigm(p[4] * L->scale);
          if (obj <= conf_thres) continue;
          int best = 0;
          float bconf = 0;
          for (int j = 0; j < YOLO_NC; j++) {
            const float cj = obj * yolo_sigm(p[5 + j] * L->scale);
            if (cj > bconf) { bconf = cj; best = j; }
          }
          if (bconf <= conf_thres || n >= YOLO_MAX_CAND) continue;
          const float bx = (yolo_sigm(p[0] * L->scale) * 2.0f + x - 0.5f) * L->stride;
          const float by = (yolo_sigm(p[1] * L->scale) * 2.0f + y - 0.5f) * L->stride;
          const float sw = yolo_sigm(p[2] * L->scale) * 2.0f, sh = yolo_sigm(p[3] * L->scale) * 2.0f;
          const float bw = sw * sw * L->anchors[a][0], bh = sh * sh * L->anchors[a][1];
          caixa_t * c = &yolo_cand[n++];
          c->x1 = bx - bw / 2; c->y1 = by - bh / 2; c->x2 = bx + bw / 2; c->y2 = by + bh / 2;
          c->conf = bconf; c->cls = best;
        }
  }

  // ordena por confianca (insercao: poucas candidatas)
  for (int i = 1; i < n; i++) {
    caixa_t t = yolo_cand[i];
    int j = i - 1;
    while (j >= 0 && yolo_cand[j].conf < t.conf) { yolo_cand[j + 1] = yolo_cand[j]; j--; }
    yolo_cand[j + 1] = t;
  }

  // NMS por classe
  int k = 0;
  for (int i = 0; i < n; i++) yolo_fora[i] = 0;
  for (int i = 0; i < n; i++) {
    if (yolo_fora[i]) continue;
    const caixa_t * c = &yolo_cand[i];
    printf("D %d %d %d %d %d %d\n", c->cls, (int)(c->conf * 1000 + 0.5f),
        (int)(c->x1 * 10 + (c->x1 >= 0 ? 0.5f : -0.5f)), (int)(c->y1 * 10 + (c->y1 >= 0 ? 0.5f : -0.5f)),
        (int)(c->x2 * 10 + (c->x2 >= 0 ? 0.5f : -0.5f)), (int)(c->y2 * 10 + (c->y2 >= 0 ? 0.5f : -0.5f)));
    k++;
    for (int j = i + 1; j < n; j++)
      if (!yolo_fora[j] && yolo_cand[j].cls == c->cls && yolo_iou(c, &yolo_cand[j]) > iou_thres)
        yolo_fora[j] = 1;
  }
  return k;
}

#endif
