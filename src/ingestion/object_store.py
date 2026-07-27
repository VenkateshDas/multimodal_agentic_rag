"""MinIO (S3-compatible) client for figure crop storage (spec
docs/phase2_reranking_and_grounded_images_spec.md section 6.2-6.3).

`boto3` talks to MinIO today and to real AWS S3 later with only a config
change (drop `endpoint_url`, swap credentials for IAM) -- no client code
changes required for that migration.

Two separate client configurations are required, not one:
- MINIO_ENDPOINT (container-network address, e.g. http://minio:9000) for all
  actual data operations (upload/download).
- MINIO_PUBLIC_ENDPOINT (address the end user's browser can reach, e.g.
  http://localhost:9000) used ONLY to sign presigned URLs.
A presigned URL's signature is computed against whatever endpoint_url the
signing client was configured with (AWS SigV4 signs the Host header) -- using
the container-network client for presigning would bake an unresolvable
hostname into every URL served to the browser. Same class of bug as the
AgentOS localhost-vs-0.0.0.0 bind mismatch (design_decisions_and_lessons_learned.md
section 8).
"""

from __future__ import annotations

import os

import boto3

BUCKET_NAME = "manual-figure-crops"


def get_object_store_client(endpoint_env_var: str = "MINIO_ENDPOINT"):
    return boto3.client(
        "s3",
        endpoint_url=os.environ[endpoint_env_var],
        aws_access_key_id=os.environ["MINIO_ACCESS_KEY"],
        aws_secret_access_key=os.environ["MINIO_SECRET_KEY"],
    )


def ensure_bucket_exists(client) -> None:
    """Idempotent bucket creation, called once at ingestion startup --
    avoids a separate mc/init container just to run `mc mb` once."""
    try:
        client.create_bucket(Bucket=BUCKET_NAME)
    except client.exceptions.BucketAlreadyOwnedByYou:
        pass


def upload_crop(client, manual_id: str, figure_number: str, png_bytes: bytes) -> str:
    key = f"crops/{manual_id}/{figure_number}.png"
    client.put_object(Bucket=BUCKET_NAME, Key=key, Body=png_bytes, ContentType="image/png")
    return key


def presign_crop_url(key: str, expires_in: int = 3600) -> str:
    """No network call -- generating a presigned URL is a local HMAC
    computation, so this costs nothing extra at request time."""
    presign_client = get_object_store_client("MINIO_PUBLIC_ENDPOINT")
    return presign_client.generate_presigned_url(
        "get_object", Params={"Bucket": BUCKET_NAME, "Key": key}, ExpiresIn=expires_in
    )


def get_crop_bytes(key: str) -> bytes:
    """Fetches raw crop bytes via the internal (MINIO_ENDPOINT) client.

    Used to send a figure inline (base64) as part of the reasoning model's
    own vision input -- an external provider (e.g. Google AI Studio, via
    OpenRouter) fetches image URLs server-side and refuses to reach a
    localhost-only presigned MinIO URL ("Cannot fetch from private/localhost
    URLs", confirmed live). Inline bytes need no such fetch."""
    client = get_object_store_client()
    return client.get_object(Bucket=BUCKET_NAME, Key=key)["Body"].read()
