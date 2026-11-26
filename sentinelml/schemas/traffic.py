"""Request and response models.

Bounds come from two sources:
- protocol limits (TTL is one byte, TCP sequence numbers are 32-bit,
  window and packet sizes fit in 16 bits);
- UNSW-NB15 feature definitions (the ct_* features count connections
  among the last 100, ct_state_ttl ranges 0-6, flags are 0/1).
Volume features (bytes, packets, rates) only need to be non-negative:
an upper bound taken from the dataset maximum would reject real traffic.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from sentinelml.ml.features import PROTOCOLS, SERVICES, STATES

NonNegFloat = Annotated[float, Field(ge=0)]
NonNegInt = Annotated[int, Field(ge=0)]
Byte = Annotated[int, Field(ge=0, le=255)]
UInt16 = Annotated[int, Field(ge=0, le=65_535)]
UInt32 = Annotated[int, Field(ge=0, le=4_294_967_295)]
Seconds = Annotated[float, Field(ge=0, le=86_400)]
ConnectionCount = Annotated[int, Field(ge=0, le=100)]
Flag = Annotated[int, Field(ge=0, le=1)]


class NetworkTraffic(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    dur: Seconds
    proto: str = Field(max_length=32)
    service: str = Field(max_length=32)
    state: str = Field(max_length=8)
    spkts: NonNegInt
    dpkts: NonNegInt
    sbytes: NonNegInt
    dbytes: NonNegInt
    rate: NonNegFloat
    sttl: Byte
    dttl: Byte
    sload: NonNegFloat
    dload: NonNegFloat
    sloss: NonNegInt
    dloss: NonNegInt
    sinpkt: NonNegFloat
    dinpkt: NonNegFloat
    sjit: NonNegFloat
    djit: NonNegFloat
    swin: UInt16
    stcpb: UInt32
    dtcpb: UInt32
    dwin: UInt16
    tcprtt: Seconds
    synack: Seconds
    ackdat: Seconds
    smean: UInt16
    dmean: UInt16
    trans_depth: NonNegInt
    response_body_len: NonNegInt
    ct_srv_src: ConnectionCount
    ct_state_ttl: Annotated[int, Field(ge=0, le=6)]
    ct_dst_ltm: ConnectionCount
    ct_src_dport_ltm: ConnectionCount
    ct_dst_sport_ltm: ConnectionCount
    ct_dst_src_ltm: ConnectionCount
    # Binary in the dataset description, but the published CSVs contain 0-4.
    is_ftp_login: Annotated[int, Field(ge=0, le=4)]
    ct_ftp_cmd: NonNegInt
    ct_flw_http_mthd: NonNegInt
    ct_src_ltm: ConnectionCount
    ct_srv_dst: ConnectionCount
    is_sm_ips_ports: Flag

    @field_validator("proto")
    @classmethod
    def check_proto(cls, value: str) -> str:
        if value not in PROTOCOLS:
            raise ValueError("unknown protocol; use a value from the UNSW-NB15 dataset")
        return value

    @field_validator("service")
    @classmethod
    def check_service(cls, value: str) -> str:
        if value not in SERVICES:
            raise ValueError(f"service must be one of {sorted(SERVICES)}")
        return value

    @field_validator("state")
    @classmethod
    def check_state(cls, value: str) -> str:
        if value not in STATES:
            raise ValueError(f"state must be one of {sorted(STATES)}")
        return value


class PredictionResponse(BaseModel):
    id: int
    timestamp: str
    prediction: int
    label: str
    attack_probability: float
    threshold: float
    model: str
    model_version: str


class HistoryItem(BaseModel):
    id: int
    timestamp: str
    prediction: int
    label: str
    model: str | None = None


class HistoryResponse(BaseModel):
    history: list[HistoryItem]


class ModelInfo(BaseModel):
    name: str
    display_name: str
    version: str
    threshold: float
    default: bool


class ModelsResponse(BaseModel):
    default: str
    models: list[ModelInfo]
