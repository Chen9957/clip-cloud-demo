# clip-cloud-demo

A CLIP image-classification API (20 classes of animals and objects) built from my FIT5215 Deep Learning coursework, packaged as a FastAPI service, deployed on an **Azure** Linux VM behind a network security group and run by systemd, with tests on GitHub Actions.

> Status: local service, tests, CI, the cloud deployment, model storage in Azure Blob, a CPU alert and a load test are done and verified on the real server.

## What it does

`POST /predict` takes an image and returns the predicted class, the top 3 classes and the latency.

Real response from the deployed server (public IP, cat photo from the dataset):

```json
{
  "label": "cats",
  "top3": [
    {"label": "cats", "score": 3.091},
    {"label": "dogs", "score": 1.386},
    {"label": "fishes", "score": 1.243}
  ],
  "ms": 509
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

## Deployment

```text
client ──► Azure NSG (inbound: 22 SSH, 8000 API; everything else denied)
              │
              ▼
        Azure VM  clip-vm  (East Asia, Standard B2ls v2: 2 vCPU / 4 GB, Ubuntu 24.04)
        systemd (clip-api.service)
          ├─ ExecStartPre: download_model.py ──► Azure Blob  clipmodel9957/models/prototypes.npy
          │                 (managed identity, read-only role, no key on disk)
          └─ ExecStart:    uvicorn ─► FastAPI app (CLIP ViT-B-16, CPU)
              │
              ├── API key in /etc/clip-api.env (root-only, not in Git)
              └── auto-shutdown 23:00 (UTC+8) to save credit

Azure Monitor: alert clip-vm-cpu-high (avg CPU > 80% over 5 min) ──► email
GitHub Actions: ci.yml (tests on every push), health-check.yml (GET /health from outside Azure)
```

| Component | Why |
| --- | --- |
| Azure VM (Azure for Students credit) | A real Linux server reachable from the internet; B2ls v2 has enough memory for CLIP on CPU |
| Network security group | Only ports 22 and 8000 are open; the default `DenyAllInBound` rule drops everything else |
| systemd (`deploy/clip-api.service`) | Starts the API on boot and restarts it 5 s after a crash, so it no longer depends on an open SSH window |
| API key on `/predict` | Stops anyone who finds the IP from using up the CPU |
| Blob Storage + managed identity | The model file lives outside the VM, so a new VM can pull it. The VM gets a short-lived token from the Azure metadata service, so no storage key is stored anywhere; its role is *Storage Blob Data Reader*, so it can read but not write |
| CPU-only, pinned PyTorch | The server has no GPU; pinning keeps the server, CI and my laptop on the same versions |
| Azure Monitor CPU alert | Emails me when average CPU stays above 80% for 5 minutes, i.e. the server is saturated |
| External health check | GitHub's servers call `/health` from outside Azure, which catches "VM up but service unreachable" — the case a CPU alert cannot see |
| Auto-shutdown | The VM stops every night; systemd brings the service back when it is started again |

Server setup, in the order I did it:

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git
git clone https://github.com/Chen9957/clip-cloud-demo.git && cd clip-cloud-demo
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # torch / torchvision / open_clip are pinned, CPU wheels
# prototypes.npy is not in Git; systemd pulls it from Blob Storage before starting (download_model.py).
# One-off cloud setup (Azure Cloud Shell):
#   az storage account create -n clipmodel9957 -g clip-rg -l eastasia --sku Standard_LRS --allow-blob-public-access false
#   az storage container create --account-name clipmodel9957 -n models
#   az vm identity assign -g clip-rg -n clip-vm
#   az role assignment create --assignee-object-id <vm principalId> --assignee-principal-type ServicePrincipal \
#       --role "Storage Blob Data Reader" --scope <storage account id>
sudo cp deploy/clip-api.service /etc/systemd/system/
echo "API_KEY=$(openssl rand -hex 16)" | sudo tee /etc/clip-api.env && sudo chmod 600 /etc/clip-api.env
sudo systemctl daemon-reload && sudo systemctl enable --now clip-api
curl localhost:8000/health
```

## Verified

| Check | Result |
| --- | --- |
| Cat image → `cats` (laptop) | ✅ |
| PDF upload → `400`, service keeps running | ✅ |
| Latency on my laptop CPU | ~400 ms per image (~600 ms on the first request after restart) |
| Unit tests (`pytest`) | 4 passed |
| CI blocks a broken change | ✅ see below |
| `/health` from the public internet (laptop browser and a phone on 4G) | ✅ `{"status":"ok","mode":"text+prototype"}` |
| `/predict` from the public internet with the key | ✅ `200`, `cats`, 509 ms on the 2-vCPU VM |
| `/predict` without the key | ✅ `401 invalid api key` |
| Service runs under systemd (`active`, `enabled`) | ✅ |
| Service comes back after the VM is stopped and started | ✅ |
| Model file pulled from Blob Storage with the managed identity | ✅ downloaded file has the same MD5 as the original; second run skips |
| VM identity cannot write to storage | ✅ upload attempt with the VM's token → `403` |
| Service starts after the local model file is deleted | ✅ systemd pulls it from Blob, `/health` → `text+prototype` |
| Load test: 8 clients × 8 min from Azure Cloud Shell | ✅ 1070 requests, **0 failures** (see below) |
| External health check from GitHub's servers (`health-check.yml`, run by hand) | ✅ green in 7 s |
| CPU alert fires under load and emails me | ✅ fired 03:48:49 UTC (load started 03:40:52; CPU passed 80% in the 03:42 minute) |

![health check from my browser](docs/screenshots/azure-health.png)

![predict 200 and 401 from the public internet](docs/screenshots/azure-predict-401.jpg)

![systemd service active and enabled](docs/screenshots/azure-systemd.jpg)

![model pulled from Blob with the managed identity; write refused with 403](docs/screenshots/azure-blob-managed-identity.jpg)

### CI catches a broken change

Every push runs the tests on GitHub Actions. To check that it really protects the code, I pushed a change that returns `500` instead of `400` for invalid images. CI failed with `assert 500 == 400`, and reverting the change turned it green again.

![CI blocked the broken change](docs/screenshots/ci-red-blocked.png)

![green → red → green](docs/screenshots/ci-green-red-green.png)

## Load test

`loadtest/load_test.py` (standard library only) — 8 concurrent clients, each sending `POST /predict` with a 224×224 image in a loop for 8 minutes, run from Azure Cloud Shell against the public IP.

| Metric | Result |
| --- | --- |
| Requests | 1070, **0 failed** |
| Throughput | 2.21 requests/s |
| Latency P50 / P95 / P99 / max | 3618 / 4949 / 5445 / 6353 ms |
| Server-side inference time (`ms` in the response) | ~450 ms |
| CPU (1-min average, Azure Monitor) | 0.3% idle → 80% → 99.5% for the rest of the test |
| CPU alert | fired at 03:48:49 UTC |

What the numbers say:

- **The server is CPU-bound and handles one image at a time.** 1 / 0.45 s ≈ 2.2 requests/s, which is exactly the measured throughput. `predict` is an `async def` that runs CLIP directly, so the event loop is busy for each request and the others queue.
- **The extra latency is queueing, not slow inference.** With 8 requests always in flight, Little's law gives 8 ÷ 2.21 req/s ≈ 3.6 s per request — the measured P50 is 3618 ms. Each request waits for the ~7 in front of it, then takes ~0.45 s.
- **No request failed**, so under overload the service slows down instead of crashing.
- B2ls v2 is a *burstable* VM: it runs at 100% on saved CPU credits. "CPU Credits Remaining" dropped about 1.4 per minute during the test, so a long overload would eventually throttle it to the baseline. A steady production load would need a non-burstable size or more instances.

![load test result](docs/screenshots/loadtest-result.png)

![CPU alert fired; CPU per minute during the test](docs/screenshots/azure-cpu-alert-fired.png)

![external health check from GitHub Actions](docs/screenshots/github-health-check.png)

## Problems I ran into

- **API worked on the server but timed out from outside.** I checked it layer by layer: `curl localhost:8000/health` on the VM was fine (the app works), `ufw status` was inactive (no OS firewall), and a phone on 4G also timed out (not my home network). That left the cloud firewall: the NSG rule had **source** port range `8000` instead of `*`. Clients send from random source ports, so nothing matched and `DenyAllInBound` dropped it. Changing the source port range to `*` fixed it.
- **pip silently replaced the CPU build of PyTorch.** `open_clip_torch` was unpinned, so pip installed its newest version, which wanted the newest torch/torchvision and pulled CUDA builds (several GB of `nvidia-*` packages) on a server with no GPU. Fixed by pinning `torch==2.5.1+cpu`, `torchvision==0.20.1+cpu` and `open_clip_torch==3.3.0` in `requirements.txt` and installing them in one command.
- **The service stopped whenever my SSH session dropped.** Running uvicorn in the terminal ties it to the session. Moved it to a systemd unit with `Restart=on-failure` and the key in an `EnvironmentFile`.
- **The first cloud region I tried was blocked.** Azure for Students only allows a few regions per subscription (`RequestDisallowedByAzure`), and the default VM size was not available for the subscription; I used East Asia and B2ls v2.
- **Tencent Cloud first.** My original plan was Tencent Cloud, but identity verification for a Malaysia-registered account needed a Malaysian-issued document, and the free-tier CVM was sold out for several days, so I moved to Azure for Students.
- **`conda activate` did nothing (prompt stayed `(base)`)** → there were two conda installations on my laptop, so packages went into `base`, where an old torch failed with `WinError 1114` (`c10.dll`). Fixed by calling the environment's `python.exe` by full path instead of activating it.
- **Accuracy dropped when copying the coursework settings** → the blend weight was tuned for a different setup; re-sweeping it on the validation set raised accuracy from 95.77% to 98.94%.
- **Model download would never run on the server** → the download script skipped if `classes.json` existed, but that file is committed to Git. Changed the check to `prototypes.npy`.

## Run locally

```bash
# Windows, Anaconda Prompt
conda create -n clipapi python=3.10 -y
set PY=<path to the clipapi env>\python.exe
%PY% -m pip install -r requirements.txt pytest httpx   # CPU torch comes from the PyTorch index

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
| `download_model.py` | Pulls `prototypes.npy` from Azure Blob at start-up with the VM's managed identity (skips if already present; on failure the API still starts in zero-shot mode) |
| `deploy/clip-api.service` | systemd unit used on the server |
| `loadtest/load_test.py` | Load test (standard library only): concurrency, duration, P50/P95/P99 |
| `.github/workflows/health-check.yml` | External `/health` check from GitHub's servers |
| `test_app.py` | API tests run locally and on GitHub Actions |
| `.github/workflows/ci.yml` | CI workflow |

## Next steps

- Run the external health check on a schedule once the VM runs 24/7 (it is stopped at night now, so a schedule would alert every night)
- Scale out: a second VM behind a load balancer, or a queue, since one VM tops out at ~2.2 images/s
- HTTPS (Caddy or nginx with a certificate) instead of plain HTTP on port 8000
- Restrict SSH (port 22) to my own IP
