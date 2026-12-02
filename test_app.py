"""接口行为测试：运行 python -m pytest -q"""
import io, os
os.environ["API_KEY"] = "test-key"   # 必须在导入 app 之前设置
from fastapi.testclient import TestClient
from PIL import Image
from app import app

client = TestClient(app)
H = {"X-API-Key": "test-key"}


def jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="JPEG")
    return buf.getvalue()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_reject_without_key():
    r = client.post("/predict", files={"file": ("x.jpg", jpeg_bytes())})
    assert r.status_code == 401


def test_reject_non_image():
    r = client.post("/predict", files={"file": ("a.txt", b"hello")}, headers=H)
    assert r.status_code == 400


def test_predict_image():
    r = client.post("/predict", files={"file": ("x.jpg", jpeg_bytes())}, headers=H)
    body = r.json()
    assert r.status_code == 200
    assert "label" in body and len(body["top3"]) == 3
