"""Optional Aliyun OSS mirror for skeleton videos. Objects live under {OSS_PREFIX}/tennis-ai/{job_id}/."""

from __future__ import annotations

from pathlib import Path

from pipeline.env import env


def configured() -> bool:
    return bool(env("OSS_ACCESS_KEY_ID") and env("OSS_ACCESS_KEY_SECRET") and env("OSS_BUCKET"))


def object_key(job_id: str, rel: str) -> str:
    return f"{env('OSS_PREFIX', 'wenbo').strip('/')}/tennis-ai/{job_id}/{rel.lstrip('/')}"


def _bucket():
    import oss2

    region = env("OSS_REGION", "oss-cn-shanghai")
    region = region if region.startswith("oss-") else f"oss-{region}"
    endpoint = (env("OSS_ENDPOINT") or f"{region}.aliyuncs.com").replace("https://", "").replace("http://", "")
    auth = oss2.Auth(env("OSS_ACCESS_KEY_ID"), env("OSS_ACCESS_KEY_SECRET"))
    return oss2.Bucket(auth, f"https://{endpoint}", env("OSS_BUCKET"), connect_timeout=60)


def _seconds() -> int:
    try:
        n = int(env("OSS_SIGNED_URL_SECONDS", str(7 * 24 * 3600)))
    except ValueError:
        n = 0
    return n if n > 60 else 7 * 24 * 3600


def sign_url(key: str) -> str:
    if env("OSS_URL_MODE", "signed").lower() == "public":
        base = env("OSS_PUBLIC_BASE_URL").rstrip("/")
        if base:
            return f"{base}/{key}"
    url = _bucket().sign_url("GET", key, _seconds(), slash_safe=True)
    return "https://" + url[len("http://"):] if url.startswith("http://") else url


def upload(path: Path, key: str) -> str:
    ctype = "video/mp4" if key.endswith(".mp4") else "image/jpeg"
    _bucket().put_object_from_file(key, str(path), headers={"Content-Type": ctype, "Content-Disposition": "inline"})
    return key
