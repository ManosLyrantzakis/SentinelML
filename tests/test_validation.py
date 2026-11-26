import pytest
from pydantic import ValidationError

from sentinelml.schemas.traffic import NetworkTraffic
from tests.conftest import SAMPLE_TRAFFIC


def with_changes(**changes):
    return {**SAMPLE_TRAFFIC, **changes}


def test_sample_is_valid():
    NetworkTraffic(**SAMPLE_TRAFFIC)


def test_api_rejects_empty_body(client):
    assert client.post("/predict", json={}).status_code == 422


def test_api_rejects_extra_field(client):
    response = client.post("/predict", json=with_changes(unexpected_field="x"))
    assert response.status_code == 422


@pytest.mark.parametrize(
    "field, value",
    [
        ("dur", -1),
        ("spkts", -5),
        ("sbytes", -1),
        ("rate", -0.1),
        ("sload", -1),
        ("sjit", -1),
        ("tcprtt", -0.01),
        ("trans_depth", -1),
    ],
)
def test_rejects_negative_values(field, value):
    with pytest.raises(ValidationError):
        NetworkTraffic(**with_changes(**{field: value}))


@pytest.mark.parametrize(
    "field, value",
    [
        ("sttl", 256),
        ("dttl", 300),
        ("swin", 65_536),
        ("stcpb", 2**32),
        ("smean", 70_000),
        ("ct_srv_src", 101),
        ("ct_state_ttl", 7),
        ("is_sm_ips_ports", 2),
        ("is_ftp_login", 5),
        ("dur", 86_401),
    ],
)
def test_rejects_values_above_protocol_limits(field, value):
    with pytest.raises(ValidationError):
        NetworkTraffic(**with_changes(**{field: value}))


@pytest.mark.parametrize(
    "field, value",
    [("proto", "not-a-protocol"), ("service", "telnet"), ("state", "fin"), ("proto", "")],
)
def test_rejects_unknown_categories(field, value):
    with pytest.raises(ValidationError):
        NetworkTraffic(**with_changes(**{field: value}))


@pytest.mark.parametrize(
    "field, value",
    [("proto", "udp"), ("proto", "a/n"), ("service", "-"), ("state", "no"), ("state", "INT")],
)
def test_accepts_dataset_categories(field, value):
    NetworkTraffic(**with_changes(**{field: value}))


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_rejects_non_finite_numbers(value):
    with pytest.raises(ValidationError):
        NetworkTraffic(**with_changes(rate=float(value)))


def test_rejects_fractional_integer_fields():
    with pytest.raises(ValidationError):
        NetworkTraffic(**with_changes(spkts=1.5))
