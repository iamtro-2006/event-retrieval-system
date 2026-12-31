"""AWS clients shared by notebook transfers and private media delivery."""
import boto3
from botocore.config import Config


def storage_session(region, secret=None):
    if secret is None:
        return boto3.Session(region_name=region)
    access_key = (secret("AWS_ACCESS_KEY_ID", True) or "").strip()
    secret_key = (secret("AWS_SECRET_ACCESS_KEY", True) or "").strip()
    if not access_key or not secret_key:
        raise ValueError("Missing AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY")
    session_token = (secret("AWS_SESSION_TOKEN", False) or "").strip() or None
    return boto3.Session(
        region_name=region,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        aws_session_token=session_token,
    )


def storage_client(session, style="virtual", dual=False):
    host = "s3.dualstack" if dual else "s3"
    return session.client(
        "s3", endpoint_url=f"https://{host}.{session.region_name}.amazonaws.com",
        config=Config(signature_version="s3v4", s3={"addressing_style": style},
                      max_pool_connections=128, tcp_keepalive=True,
                      retries={"mode": "standard", "total_max_attempts": 3},
                      connect_timeout=8, read_timeout=60),
    )


def notebook_session(region):
    """Keep AWS keys in this session, out of the environment inherited by subprocesses."""
    import os
    from getpass import getpass

    def secret(name, required=True):
        value = os.getenv(name)
        if not value:
            try:
                if os.path.isdir("/kaggle/working"):
                    from kaggle_secrets import UserSecretsClient
                    value = UserSecretsClient().get_secret(name)
                else:
                    from google.colab import userdata
                    value = userdata.get(name)
            except Exception:
                pass
        if not value and required:
            value = getpass(f"{name} (hidden): ").strip()
            if not value:
                raise ValueError(f"Missing {name}")
        return (value or "").strip()

    return storage_session(region, secret)


def download_checkpoint(client, bucket, key, target):
    import os
    from pathlib import Path
    from tqdm.auto import tqdm

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = client.head_object(Bucket=bucket, Key=key)
    size = meta["ContentLength"]
    partial = target.with_suffix(target.suffix + ".partial")
    try:
        with tqdm(
            total=size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Download {target.name}",
        ) as bar:
            client.download_file(bucket, key, str(partial), Callback=bar.update)
        actual_size = partial.stat().st_size
        if actual_size != size:
            raise EOFError(
                f"Downloaded checkpoint size mismatch for {key}: expected {size}, got {actual_size}"
            )
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return meta
