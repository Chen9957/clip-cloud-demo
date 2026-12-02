# clip-cloud-demo

A CLIP image-classification API (20 classes of animals and objects) built from my FIT5215 Deep Learning coursework, packaged as a FastAPI service and being deployed on Tencent Cloud (CVM, COS, security groups, Cloud Monitor), with tests running on GitHub Actions.

> Status: the local service, tests and CI are done. The cloud deployment is in progress — sections marked *(in progress)* will be filled in with real results as each step is finished.

## What it does

`POST /predict` takes an image and returns the predicted class, the top 3 classes and the latency.

```json
{
  "label": "cats",
  "top3": [
    {"label": "cats", "score": 2.952},
    {"label": "dogs", "score": 1.493},
    {"label": "lions", "score": 0.884}
  ],
  "ms": 615
}
```

`GET /health` returns `{"status": "ok", "mode": "text+prototype"}` for health checks.

| Input | Response |
| --- | --- |
| Valid image | `200` with label and top 3 |
| Not an image (e.g. a PDF) | `400 not a valid image` — the service does not crash |
| Larger than 5 MB | `413 image larger than 5 MB` |
| Missing / wrong `X-API-Key` (when `API_KEY` is set) | `401 invalid api key` |

## Model: from coursework ensemble to a deployable model

The coursework solution was an ensemble of three CLIP models (ViT-B-16, ConvNeXt-Base-W, ViT-L-14), each combining zero-shot text matching, class prototypes and kNN. That is too heavy for a 2-vCPU / 4 GB server, so the deployed version keeps:

- **One model**: open_clip `ViT-B-16` (`laion2b_s34b_b88k`), the same weights as in the coursework.
- **Text matching + class prototypes**: prompts per class are averaged into text features; prototypes are the mean image embedding of each class. kNN is dropped (it needs the whole training set on the server for little gain).
- **No re-run of CLIP to build prototypes**: `export_prototypes.py` reads the cached coursework embeddings, rebuilds the labels in the same order, and saves a 20 × 512 `prototypes.npy`.

The blend weight from the coursework (0.1825) was tuned for the 3-model ensemble on 64×64 test images, so I re-swept it on the same validation split:

| Prototype weight | 0 (text only) | 0.1825 (coursework) | 0.3 | 0.5 | 0.7 | 0.8 | **0.9 (used)** | 1.0 (prototype only) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation accuracy | 92.11% | 95.77% | 97.18% | 98.52% | 98.80% | 98.80% | **98.94%** | 98.94% |

0.9 ties the best score and keeps some text matching as a fallback for photos that look different from the training data. The weight can be overridden with the `VISUAL_FRACTION` environment variable.

## Architecture *(in progress)*

```text
client ──► security group (port 8000 open; SSH only from my IP)
              │
              ▼
        CVM (Ubuntu 22.04, 2 vCPU / 4 GB)
        systemd ─► uvicorn ─► FastAPI app (CLIP ViT-B-16)
              │                  ▲
              │                  └── prototypes.npy pulled from COS at start-up
              ▼
        Cloud Monitor (CPU / memory alarms)   GitHub Actions (external /health check)
```

| Component | Why |
| --- | --- |
| CVM + systemd | Restarts the service automatically if it crashes or the server reboots |
| Security group | Only port 8000 is public; SSH is limited to my own IP |
| COS (private bucket) | Model files live outside the server, so a new server can pull them; read-only sub-account key |
| API key on `/predict` | Stops anyone with the IP from using up the CPU |
| Cloud Monitor + external health check | Catches both "server overloaded" and "service down but server idle" |

## Verified so far

| Check | Result |
| --- | --- |
| Cat image → `cats` | ✅ |
| PDF upload → `400`, service keeps running | ✅ |
| Latency on my laptop CPU | ~400 ms per image (~600 ms on the first request after restart) |
| Unit tests (`pytest`) | 4 passed |
| CI blocks a broken change | ✅ see below |
| Security group blocks SSH from other IPs | *(in progress)* |
| Service recovers after being killed / server reboot | *(in progress)* |
| Model pulled from COS at start-up | *(in progress)* |
| Load test triggers a CPU alarm | *(in progress)* |

### CI catches a broken change

Every push runs the tests on GitHub Actions. To check that it really protects the code, I pushed a change that returns `500` instead of `400` for invalid images. CI failed with `assert 500 == 400`, and reverting the change turned it green again.

![CI blocked the broken change](docs/screenshots/ci-red-blocked.png)

![green → red → green](docs/screenshots/ci-green-red-green.png)

## Load test *(in progress)*

8 concurrent clients for 8 minutes against the 2-vCPU server: total requests, failures, P50, P99 and peak CPU will be recorded here from the real run.

## Problems I ran into

- **`conda activate` did nothing (prompt stayed `(base)`)** → there were two conda installations on the machine, so packages went into `base`, where an old torch failed with `WinError 1114` (`c10.dll`). Fixed by calling the environment's `python.exe` by full path instead of activating it.
- **Accuracy dropped when copying the coursework settings** → the blend weight was tuned for a different setup; re-sweeping it on the validation set raised accuracy from 95.77% to 98.94%.
- **Model download would never run on the server** → the download script skipped if `classes.json` existed, but that file is committed to Git. Changed the check to `prototypes.npy`.
- **Tencent Cloud identity verification rejected my passport** → an account registered in Malaysia needs a document issued by the Malaysian government.

## Run locally

```bash
# Windows, Anaconda Prompt
conda create -n clipapi python=3.10 -y
set PY=<path to the clipapi env>\python.exe
%PY% -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
%PY% -m pip install -r requirements.txt pytest httpx

%PY% export_prototypes.py              # build model/prototypes.npy from the cached embeddings
%PY% -m pytest -q                      # 4 tests
%PY% -m uvicorn app:app --host 0.0.0.0 --port 8000
# then open http://127.0.0.1:8000/docs
```

Without `prototypes.npy` the service still runs in zero-shot (text-only) mode.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI service |
| `common.py` | Class names, prompts and scoring shared by the app and the export script |
| `export_prototypes.py` | Builds class prototypes from cached embeddings and sweeps the blend weight |
| `download_model.py` | Pulls model files from COS at start-up (skips if already present) |
| `test_app.py` | API tests run locally and on GitHub Actions |
| `.github/workflows/ci.yml` | CI workflow |

## Next steps

- Replace the fixed COS key with a CAM role on the CVM (temporary credentials, no key on disk)
- Send logs to Tencent Cloud Log Service
- Put a load balancer in front and run two instances
