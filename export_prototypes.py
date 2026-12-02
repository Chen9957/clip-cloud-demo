"""
在你自己电脑上运行（只需要 numpy）：
  python export_prototypes.py
它读取作业留下的 ViT-B-16 特征缓存，算出 20 个类别原型，存到 model/ 里，
并用和作业相同的验证集划分，报告部署版（原型、文字+原型）的准确率。
"""
import argparse, json, os
from pathlib import Path
import numpy as np
from common import CLASS_NAMES, prototypes_from, row_standardise, blend, VISUAL_FRACTION

HERE = Path(__file__).resolve().parent
KAGGLE = HERE.parent / 'ass1' / 'FIT5215_Kaggle'
p = argparse.ArgumentParser()
p.add_argument('--dataset', default=str(KAGGLE / 'FIT5215_Dataset'))
p.add_argument('--cache', default=str(KAGGLE / 'embed_cache' / 'ViT-B-16_train.npy'),
               help='ViT-B-16_train.npy=原图特征（推荐，服务收的是普通照片）；ViT-B-16_train_deg.npy=缩到64x64后的特征')
p.add_argument('--skip-text', action='store_true', help='不装 open_clip 时跳过"文字+原型"评估')
args = p.parse_args()

# 1) 按作业 notebook 完全相同的顺序重建每张图的类别编号
SEED, VAL_FRAC = 2026, 0.15
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
root = Path(args.dataset)
folders = sorted(d.name for d in root.iterdir() if d.is_dir())
names = [{'butterfiles': 'butterflies'}.get(f, f) for f in folders]
assert names == CLASS_NAMES, f'类别顺序不对: {names}'
targets = []
for i, f in enumerate(folders):
    n = sum(1 for x in (root / f).iterdir() if x.suffix.lower() in EXT)
    targets += [i] * n
targets = np.asarray(targets)

emb = np.load(args.cache).astype(np.float32)
assert len(emb) == len(targets), f'缓存有 {len(emb)} 行，但数据集有 {len(targets)} 张图，对不上'
print(f'图片数 {len(targets)}，特征维度 {emb.shape[1]}，缓存 {Path(args.cache).name}')

# 2) 和作业一样的分层划分：每类随机拿 15% 做验证集
rng = np.random.default_rng(SEED)
tr, va = [], []
for c in range(len(CLASS_NAMES)):
    idx = np.flatnonzero(targets == c); rng.shuffle(idx)
    k = max(1, int(round(len(idx) * VAL_FRAC)))
    va += idx[:k].tolist(); tr += idx[k:].tolist()
tr, va = np.sort(tr), np.sort(va)

# 3) 验证集准确率：只用训练部分算原型，去猜验证部分
proto_tr = prototypes_from(emb[tr], targets[tr])
acc_proto = (row_standardise(emb[va] @ proto_tr.T).argmax(1) == targets[va]).mean()
print(f'[部署版] 只用原型          验证集准确率: {acc_proto:.2%}')

# 4) 先保存（后面的文字评估就算出错，原型也已经存好） 用全部训练图算最终原型，存起来给服务用
out = HERE / 'model'; out.mkdir(exist_ok=True)
np.save(out / 'prototypes.npy', prototypes_from(emb, targets))
json.dump(CLASS_NAMES, open(out / 'classes.json', 'w', encoding='utf-8'), ensure_ascii=False)
print(f'已保存 {out / "prototypes.npy"} 和 {out / "classes.json"}')

if not args.skip_text:
    import torch, open_clip
    from common import MODEL_NAME, PRETRAINED, CLASS_PHRASES, PROMPT_TEMPLATES
    model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    tok = open_clip.get_tokenizer(MODEL_NAME)
    cols = []
    with torch.no_grad():
        for n in CLASS_NAMES:
            prompts = [t.format(ph) for ph in CLASS_PHRASES[n] for t in PROMPT_TEMPLATES]
            f = torch.nn.functional.normalize(model.encode_text(tok(prompts)).float(), dim=-1).mean(0)
            cols.append(torch.nn.functional.normalize(f, dim=0))
    text = torch.stack(cols, 1).numpy()
    acc_text = (row_standardise(emb[va] @ text).argmax(1) == targets[va]).mean()
    acc_blend = (blend(emb[va], text, proto_tr).argmax(1) == targets[va]).mean()
    print(f'[部署版] 只用文字（零样本）验证集准确率: {acc_text:.2%}')
    print(f'[部署版] 文字 + 原型       验证集准确率: {acc_blend:.2%}   （当前权重 {VISUAL_FRACTION}）')
    print('--- 原型权重扫描（0=只用文字，1=只用原型）---')
    for w in [0.0, 0.1, 0.1825, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]:
        acc = (blend(emb[va], text, proto_tr, w).argmax(1) == targets[va]).mean()
        print(f'  原型权重 {w:<6} 验证集准确率: {acc:.2%}')

