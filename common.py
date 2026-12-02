"""作业里的类别名、提示词和打分方法，app.py 和 export_prototypes.py 共用，保证两边完全一致。"""
import os
import numpy as np

CLASS_NAMES = [
    'birds', 'bottles', 'breads', 'butterflies', 'cakes', 'cats',
    'chickens', 'cows', 'dogs', 'ducks', 'elephants', 'fishes',
    'handguns', 'horses', 'lions', 'lipsticks', 'seals', 'snakes',
    'spiders', 'vases',
]
CLASS_PHRASES = {
    'birds': ['bird', 'wild bird', 'small songbird'],
    'bottles': ['bottle', 'glass bottle', 'plastic bottle'],
    'breads': ['bread', 'loaf of bread', 'baked bread food'],
    'butterflies': ['butterfly', 'colorful butterfly insect'],
    'cakes': ['cake', 'decorated cake', 'slice of cake'],
    'cats': ['cat', 'domestic cat'],
    'chickens': ['chicken bird', 'hen', 'rooster'],
    'cows': ['cow', 'cattle'],
    'dogs': ['dog', 'domestic dog'],
    'ducks': ['duck', 'waterfowl duck'],
    'elephants': ['elephant', 'African or Asian elephant'],
    'fishes': ['fish', 'fish swimming underwater'],
    'handguns': ['handgun', 'pistol firearm', 'revolver handgun'],
    'horses': ['horse', 'domestic horse'],
    'lions': ['lion animal', 'African lion'],
    'lipsticks': ['lipstick cosmetic', 'tube of lipstick'],
    'seals': ['seal marine animal', 'pinniped animal', 'seal on a beach'],
    'snakes': ['snake animal', 'serpent'],
    'spiders': ['spider animal', 'eight-legged spider'],
    'vases': ['vase', 'flower vase', 'ceramic vase'],
}
PROMPT_TEMPLATES = [
    'a photo of a {}',
    'a clear photo of a {}',
    'a close-up photo of a {}',
    'an image showing a {}',
]
MODEL_NAME = 'ViT-B-16'
PRETRAINED = 'laion2b_s34b_b88k'
# 图片原型那一路的权重：0=只用文字，1=只用原型。验证集扫描：0.9 与 1.0 并列最高（98.94%），选 0.9 保留一点文字匹配，对没见过的照片更稳。可用环境变量 VISUAL_FRACTION 覆盖
VISUAL_FRACTION = float(os.getenv('VISUAL_FRACTION', '0.9'))


def row_standardise(scores):
    """每一行做 z-score，让文字分数和原型分数能直接相加（和作业一致）。"""
    scores = np.asarray(scores, dtype=np.float32)
    return (scores - scores.mean(axis=1, keepdims=True)) / np.clip(
        scores.std(axis=1, keepdims=True), 1e-6, None)


def prototypes_from(embeddings, labels, n_classes=len(CLASS_NAMES)):
    """每一类图片特征取平均再归一化，得到这一类的"标准样子"。"""
    cols = []
    for c in range(n_classes):
        centre = embeddings[labels == c].mean(axis=0)
        cols.append(centre / (np.linalg.norm(centre) + 1e-8))
    return np.stack(cols, axis=0).astype(np.float32)   # 形状 (20, 512)


def blend(image_emb, text_features, prototypes, w=None):
    """image_emb: (N,512) 已归一化；text_features: (512,20)；prototypes: (20,512)。"""
    text = row_standardise(image_emb @ text_features)
    if prototypes is None:
        return text
    proto = row_standardise(image_emb @ prototypes.T)
    w = VISUAL_FRACTION if w is None else w
    return (1 - w) * text + w * proto
