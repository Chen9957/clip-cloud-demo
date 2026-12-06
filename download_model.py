"""Pull model/prototypes.npy from Azure Blob Storage before the API starts.

Auth uses the VM's managed identity: the VM asks the Azure metadata service
(169.254.169.254, only reachable from inside the VM) for a short-lived token,
so no storage key or password is stored on the server or in Git.
The identity only has the "Storage Blob Data Reader" role on this storage account.

Env:
  AZURE_STORAGE_ACCOUNT    storage account name (required to download)
  AZURE_STORAGE_CONTAINER  container name, default "models"
  FORCE_DOWNLOAD=1         download even if the file is already here

classes.json is committed to Git, so only prototypes.npy is downloaded.
If the download fails the service still starts, in zero-shot (text-only) mode.
"""
import json
import os
import sys
import urllib.request

MODEL_DIR = os.getenv("MODEL_DIR", "./model")
TARGET = os.path.join(MODEL_DIR, "prototypes.npy")
TOKEN_URL = ("http://169.254.169.254/metadata/identity/oauth2/token"
             "?api-version=2018-02-01&resource=https://storage.azure.com/")


def get_token():
    req = urllib.request.Request(TOKEN_URL, headers={"Metadata": "true"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)["access_token"]


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if os.getenv("FORCE_DOWNLOAD") != "1" and os.path.exists(TARGET):
        print("prototypes.npy already present, skip download")
        return 0

    account = os.getenv("AZURE_STORAGE_ACCOUNT")
    if not account:
        print("AZURE_STORAGE_ACCOUNT not set, skip download (zero-shot mode if no prototypes)")
        return 0
    container = os.getenv("AZURE_STORAGE_CONTAINER", "models")
    url = f"https://{account}.blob.core.windows.net/{container}/prototypes.npy"

    try:
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {get_token()}",
            "x-ms-version": "2021-08-06",
        })
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
    except Exception as e:
        print(f"download failed, service will run in zero-shot mode: {e}", file=sys.stderr)
        return 1

    tmp = TARGET + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, TARGET)   # write to a temp file first so a half-download is never loaded
    print(f"downloaded prototypes.npy from {url} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
