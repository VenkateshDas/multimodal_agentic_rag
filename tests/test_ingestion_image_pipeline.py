"""Regression test for the MinIO-upload + image-embedding step in ingestion
(src/ingestion/load.py `_upload_crops_concurrently`, image_embedder.py
`embed_figure_images_batch`, spec docs/phase2_reranking_and_grounded_images_spec.md
section 6.1/12).

Guards against the same class of silent-skip/misalignment bug already found
twice in this pipeline (multi-page table dict overwrite, stray-callout
figure binding): every figure that gets a crop must get BOTH a MinIO object
key AND a figure embedding, in the SAME order as the input list -- if upload
concurrency or embedding batching ever scrambled ordering, `figures` and
`figure_embeddings` rows would silently point at the wrong image.
"""

from __future__ import annotations

from PIL import Image

from src.ingestion.image_embedder import embed_figure_images_batch
from src.ingestion.load import _upload_crops_concurrently
from src.ingestion.parse import FigureCrop


def test_upload_crops_concurrently_returns_one_object_key_per_figure_in_order(monkeypatch):
    uploaded = {}

    def fake_upload_crop(client, manual_id, figure_number, png_bytes):
        uploaded[figure_number] = png_bytes
        return f"crops/{manual_id}/{figure_number}.png"

    monkeypatch.setattr("src.ingestion.load.upload_crop", fake_upload_crop)

    figures = [
        FigureCrop(figure_number="1-12", page_number=44, caption="", image=Image.new("RGB", (4, 4))),
        FigureCrop(figure_number="1-13", page_number=44, caption="", image=Image.new("RGB", (4, 4))),
        FigureCrop(figure_number="1-14", page_number=45, caption="", image=Image.new("RGB", (4, 4))),
    ]

    object_keys = _upload_crops_concurrently(minio_client=object(), manual_id="hp-pdf_test", figures=figures)

    assert object_keys == [
        "crops/hp-pdf_test/1-12.png",
        "crops/hp-pdf_test/1-13.png",
        "crops/hp-pdf_test/1-14.png",
    ]
    assert set(uploaded) == {"1-12", "1-13", "1-14"}


def test_embed_figure_images_batch_returns_one_embedding_per_image_in_order(monkeypatch):
    def fake_embed_images_request(images):
        return [[float(i)] for i in range(len(images))]

    monkeypatch.setattr("src.ingestion.image_embedder._embed_images_request", fake_embed_images_request)

    images = [Image.new("RGB", (2, 2)) for _ in range(3)]
    embeddings = embed_figure_images_batch(images, batch_size=2)

    assert embeddings == [[0.0], [1.0], [0.0]]
