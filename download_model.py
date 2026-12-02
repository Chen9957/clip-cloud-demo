import os
from qcloud_cos import CosConfig, CosS3Client

os.makedirs("model", exist_ok=True)
force = os.getenv("FORCE_DOWNLOAD") == "1"
names = ["classes.json", "prototypes.npy"]

if not force and os.path.exists("model/prototypes.npy"):
    # 本地已经有原型：跳过下载，COS 暂时连不上也不影响服务重启
    # （classes.json 已经在 GitHub 里，所以要看 prototypes.npy 在不在）
    print("model files already present, skip download")
    raise SystemExit(0)

cfg = CosConfig(
    Region=os.environ["COS_REGION"],
    SecretId=os.environ["COS_SECRET_ID"],
    SecretKey=os.environ["COS_SECRET_KEY"],
)
client = CosS3Client(cfg)
bucket = os.environ["COS_BUCKET"]

for name in names:
    try:
        client.download_file(Bucket=bucket, Key=f"model/{name}", DestFilePath=f"model/{name}")
        print("downloaded", name)
    except Exception as e:
        if name == "prototypes.npy":
            print("prototypes.npy not found, will run in zero-shot mode:", e)
        else:
            raise  # 没有类别名，服务没法工作，直接报错退出
