"""inspeciona_pt.py — mostra como um .pt da YOLOv5 foi salvo e quantizado.

Uso (no ambiente yolo, de dentro da pasta ~/yolov5, para o torch achar as classes do yolov5):
    cd ~/yolov5
    python ~/isilu/inspeciona_pt.py caminho/do/modelo.pt
"""

import sys
from collections import Counter

import torch

caminho = sys.argv[1]
obj = torch.load(caminho, map_location="cpu", weights_only=False)

print(f"Arquivo: {caminho}")
print(f"Tipo do objeto salvo: {type(obj).__name__}")

# Checkpoint do yolov5: dicionario com 'model' (e as vezes 'ema')
modelo = obj
if isinstance(obj, dict):
    print(f"Chaves: {list(obj.keys())}")
    for chave in ("model", "ema"):
        if obj.get(chave) is not None:
            modelo = obj[chave]
            print(f"Usando obj['{chave}']")
            break

if isinstance(modelo, dict):
    # So um state_dict (nomes -> tensores)
    tipos = Counter(str(v.dtype) for v in modelo.values() if torch.is_tensor(v))
    print(f"state_dict com {len(modelo)} tensores; dtypes: {dict(tipos)}")
    sys.exit(0)

print(f"Classe do modelo: {type(modelo).__name__}")

# Tipos de camada e de tensor
classes = Counter(type(m).__name__ for m in modelo.modules())
print("\nCamadas (classe: quantidade):")
for nome, n in classes.most_common():
    print(f"  {nome}: {n}")

dtypes = Counter(str(p.dtype) for p in modelo.state_dict().values() if torch.is_tensor(p))
print(f"\ndtypes no state_dict: {dict(dtypes)}")

# Detalhes de quantizacao, se houver
quant = [(n, m) for n, m in modelo.named_modules() if "quantized" in type(m).__module__]
print(f"\nCamadas do torch.ao.quantization: {len(quant)}")
for nome, m in quant[:5]:
    linha = f"  {nome}: {type(m).__name__}"
    if hasattr(m, "weight") and callable(m.weight):
        w = m.weight()
        linha += f", peso {w.dtype}, esquema {w.qscheme()}"
        if w.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
            linha += f", escala {w.q_scale():.6g}, zero {w.q_zero_point()}"
        else:
            linha += f", {w.q_per_channel_scales().numel()} escalas por canal"
    if hasattr(m, "scale"):
        linha += f", saida: escala {float(m.scale):.6g}, zero {int(m.zero_point)}"
    print(linha)

# Ativacoes
silu = sum(1 for m in modelo.modules() if type(m).__name__ in ("SiLU", "ISiLU"))
print(f"\nSiLU/ISiLU encontradas: {silu}")
