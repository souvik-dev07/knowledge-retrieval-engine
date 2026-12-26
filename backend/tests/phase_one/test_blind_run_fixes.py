"""Regression tests for defects discovered during the blind 16-PDF qualification run."""

from io import BytesIO
from unittest.mock import MagicMock

from botocore.exceptions import ClientError
from PIL import Image

from aws.bedrock import BedrockClient, BedrockModelName
from phase1.repair.vision.rendering import _encode_bounded_png


def test_encode_bounded_png_pads_extreme_wide_aspect_ratio_without_cropping():
    wide = Image.new("RGB", (600, 15), (0, 0, 0))  # 40:1 exceeds Bedrock Nova Lite's 20:1 limit
    raw, w, h = _encode_bounded_png(wide, max_bytes=4 * 1024 * 1024, max_pixels=120_000_000)
    assert w / h <= 16.0
    assert h / w <= 16.0
    assert w >= 600
    decoded = Image.open(BytesIO(raw))
    assert decoded.size == (w, h)
    # Original black formula band stays centered and unclipped.
    assert decoded.getpixel((w // 2, h // 2)) == (0, 0, 0)


def test_encode_bounded_png_pads_extreme_tall_aspect_ratio():
    tall = Image.new("RGB", (15, 600), (0, 0, 0))  # 1:40
    _, w, h = _encode_bounded_png(tall, max_bytes=4 * 1024 * 1024, max_pixels=120_000_000)
    assert h / w <= 16.0
    assert w / h <= 16.0
    assert h >= 600


def test_bedrock_retries_transient_model_error_exception(monkeypatch):
    monkeypatch.setattr("aws.bedrock.time.sleep", lambda _: None)
    runtime = MagicMock()
    err = ClientError(
        {"Error": {"Code": "ModelErrorException", "Message": "unexpected error during processing"}},
        "Converse",
    )
    ok_resp = {
        "output": {"message": {"content": [{"text": "ok"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 2},
    }
    runtime.converse.side_effect = [err, ok_resp]
    reply = BedrockClient(runtime).invoke(BedrockModelName.NOVA_LITE, "hello")
    assert reply.text == "ok"
    assert runtime.converse.call_count == 2
