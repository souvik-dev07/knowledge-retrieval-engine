from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from botocore.config import Config


@pytest.fixture(autouse=True)
def clear_legacy_factory_cache():
    from aws.infra import _legacy_factory

    _legacy_factory.cache_clear()
    yield
    _legacy_factory.cache_clear()


def test_legacy_factories_use_unified_session_and_bounded_provider_config(monkeypatch):
    import aws.infra as infra

    session = SimpleNamespace(
        region_name="ap-south-1", client=Mock(), resource=Mock(),
    )
    monkeypatch.setattr(infra.boto3, "Session", lambda **kwargs: session)
    monkeypatch.setattr(infra.settings, "ENVIRONMENT", "test")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://localhost:4566")
    client = infra.get_client("bedrock-runtime", config=Config(read_timeout=10))
    assert client is session.client.return_value
    assert session.client.call_args.args == ("bedrock-runtime",)
    assert session.client.call_args.kwargs["endpoint_url"] == "http://localhost:4566"
    assert session.client.call_args.kwargs["config"].retries["total_max_attempts"] == 1
    assert session.client.call_args.kwargs["config"].read_timeout == 10

    resource = infra.get_resource("dynamodb")
    assert resource is session.resource.return_value
    assert session.resource.call_args.args == ("dynamodb",)
    assert session.resource.call_args.kwargs["endpoint_url"] == "http://localhost:4566"
    infra.get_client("elasticache")
    assert session.client.call_args.args == ("elasticache",)
