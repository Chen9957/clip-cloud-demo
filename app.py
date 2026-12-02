import io, json, os, time, logging
import numpy as np
import torch, open_clip
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from PIL import Image, ImageOps
from common import (CLASS_NAMES, CLASS_PHRASES, PROMPT_TEMPLATES, MODEL_NAME, PRETRAINED, blend)

MODEL_DIR = os.getenv("MODEL_DIR", "./model")
API_KEY = os.getenv("API_KEY")          # 没设置时（比如本地测试）不检查口令
torch.set_num_threads(2)                # 服务器只有 2 核

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("clip-api")

# 1) 加载和作业完全相同的 CLIP：ViT-B-16 + laion2b 预训练权重
model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
model.eval()
tokenizer = open_clip.get_tokenizer(MODEL_NAME)
classes = json.load(open(os.path.join(MODEL_DIR, "classes.json"), encoding="utf-8"))
assert classes == CLASS_NAMES, "classes.json 的顺序和训练时不一致"

# 2) 启动时算一次每个类别的文字特征（多种说法 x 多个模板，取平均）
with torch.no_grad():
    cols = []
    for name in CLASS_NAMES:
        prompts = [t.format(p) for p in CLASS_PHRASES[name] for t in PROMPT_TEMPLATES]
        f = torch.nn.functional.normalize(model.encode_text(tokenizer(prompts)).float(), dim=-1).mean(0)
        cols.append(torch.nn.functional.normalize(f, dim=0))
    text_features = torch.stack(cols, dim=1).numpy()        # (512, 20)

# 3) 原型：没有这个文件就只用文字匹配（零样本）
proto_path = os.path.join(MODEL_DIR, "prototypes.npy")
prototypes = np.load(proto_path).astype(np.float32) if os.path.exists(proto_path) else None
MODE = "text+prototype" if prototypes is not None else "zero-shot"
log.info("model ready, mode=%s", MODE)

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "mode": MODE}

@app.post("/predict")
async def predict(file: UploadFile = File(...), x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "invalid api key")
    start = time.time()
    data = await file.read()
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(413, "image larger than 5 MB")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(500, "not a valid image")
    with torch.no_grad():
        # 和作业一样：原图 + 左右翻转各算一次特征，相加后再归一化
        batch = torch.stack([preprocess(img), preprocess(ImageOps.mirror(img))])
        f = torch.nn.functional.normalize(model.encode_image(batch).float(), dim=-1)
        emb = torch.nn.functional.normalize(f[0] + f[1], dim=0).numpy()[None, :]
    scores = blend(emb, text_features, prototypes)[0]
    top = np.argsort(-scores)[:3]
    ms = round((time.time() - start) * 1000)
    log.info("predict label=%s score=%.3f ms=%d", CLASS_NAMES[top[0]], scores[top[0]], ms)
    return {
        "label": CLASS_NAMES[top[0]],
        "top3": [{"label": CLASS_NAMES[i], "score": round(float(scores[i]), 3)} for i in top],
        "ms": ms,
    }
