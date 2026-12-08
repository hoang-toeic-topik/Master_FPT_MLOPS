from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class FrameInput(_message.Message):
    __slots__ = ("stream_id", "frame_id", "image_jpeg", "width", "height", "scale_to_original_x", "scale_to_original_y", "captured_at")
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    FRAME_ID_FIELD_NUMBER: _ClassVar[int]
    IMAGE_JPEG_FIELD_NUMBER: _ClassVar[int]
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    SCALE_TO_ORIGINAL_X_FIELD_NUMBER: _ClassVar[int]
    SCALE_TO_ORIGINAL_Y_FIELD_NUMBER: _ClassVar[int]
    CAPTURED_AT_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    frame_id: int
    image_jpeg: bytes
    width: int
    height: int
    scale_to_original_x: float
    scale_to_original_y: float
    captured_at: str
    def __init__(self, stream_id: _Optional[str] = ..., frame_id: _Optional[int] = ..., image_jpeg: _Optional[bytes] = ..., width: _Optional[int] = ..., height: _Optional[int] = ..., scale_to_original_x: _Optional[float] = ..., scale_to_original_y: _Optional[float] = ..., captured_at: _Optional[str] = ...) -> None: ...

class PredictBatchRequest(_message.Message):
    __slots__ = ("frames", "conf_threshold", "iou_threshold")
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    CONF_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    IOU_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    frames: _containers.RepeatedCompositeFieldContainer[FrameInput]
    conf_threshold: float
    iou_threshold: float
    def __init__(self, frames: _Optional[_Iterable[_Union[FrameInput, _Mapping]]] = ..., conf_threshold: _Optional[float] = ..., iou_threshold: _Optional[float] = ...) -> None: ...

class Detection(_message.Message):
    __slots__ = ("class_id", "class_name", "confidence", "x1", "y1", "x2", "y2")
    CLASS_ID_FIELD_NUMBER: _ClassVar[int]
    CLASS_NAME_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    X1_FIELD_NUMBER: _ClassVar[int]
    Y1_FIELD_NUMBER: _ClassVar[int]
    X2_FIELD_NUMBER: _ClassVar[int]
    Y2_FIELD_NUMBER: _ClassVar[int]
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    def __init__(self, class_id: _Optional[int] = ..., class_name: _Optional[str] = ..., confidence: _Optional[float] = ..., x1: _Optional[float] = ..., y1: _Optional[float] = ..., x2: _Optional[float] = ..., y2: _Optional[float] = ...) -> None: ...

class FrameResult(_message.Message):
    __slots__ = ("stream_id", "frame_id", "detections", "captured_at", "original_width", "original_height")
    STREAM_ID_FIELD_NUMBER: _ClassVar[int]
    FRAME_ID_FIELD_NUMBER: _ClassVar[int]
    DETECTIONS_FIELD_NUMBER: _ClassVar[int]
    CAPTURED_AT_FIELD_NUMBER: _ClassVar[int]
    ORIGINAL_WIDTH_FIELD_NUMBER: _ClassVar[int]
    ORIGINAL_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    stream_id: str
    frame_id: int
    detections: _containers.RepeatedCompositeFieldContainer[Detection]
    captured_at: str
    original_width: int
    original_height: int
    def __init__(self, stream_id: _Optional[str] = ..., frame_id: _Optional[int] = ..., detections: _Optional[_Iterable[_Union[Detection, _Mapping]]] = ..., captured_at: _Optional[str] = ..., original_width: _Optional[int] = ..., original_height: _Optional[int] = ...) -> None: ...

class PredictBatchResponse(_message.Message):
    __slots__ = ("results", "batch_size", "model_latency_ms", "forward_latency_ms", "model_id", "model_version", "runtime")
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    MODEL_LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    FORWARD_LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    RUNTIME_FIELD_NUMBER: _ClassVar[int]
    results: _containers.RepeatedCompositeFieldContainer[FrameResult]
    batch_size: int
    model_latency_ms: float
    forward_latency_ms: float
    model_id: str
    model_version: str
    runtime: str
    def __init__(self, results: _Optional[_Iterable[_Union[FrameResult, _Mapping]]] = ..., batch_size: _Optional[int] = ..., model_latency_ms: _Optional[float] = ..., forward_latency_ms: _Optional[float] = ..., model_id: _Optional[str] = ..., model_version: _Optional[str] = ..., runtime: _Optional[str] = ...) -> None: ...

class ModelInfoRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ModelInfo(_message.Message):
    __slots__ = ("model_id", "model_version", "runtime", "class_names", "input_size", "max_batch", "is_mock", "sha256")
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    RUNTIME_FIELD_NUMBER: _ClassVar[int]
    CLASS_NAMES_FIELD_NUMBER: _ClassVar[int]
    INPUT_SIZE_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_FIELD_NUMBER: _ClassVar[int]
    IS_MOCK_FIELD_NUMBER: _ClassVar[int]
    SHA256_FIELD_NUMBER: _ClassVar[int]
    model_id: str
    model_version: str
    runtime: str
    class_names: _containers.RepeatedScalarFieldContainer[str]
    input_size: int
    max_batch: int
    is_mock: bool
    sha256: str
    def __init__(self, model_id: _Optional[str] = ..., model_version: _Optional[str] = ..., runtime: _Optional[str] = ..., class_names: _Optional[_Iterable[str]] = ..., input_size: _Optional[int] = ..., max_batch: _Optional[int] = ..., is_mock: _Optional[bool] = ..., sha256: _Optional[str] = ...) -> None: ...

class HealthRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthResponse(_message.Message):
    __slots__ = ("ok", "status")
    OK_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    ok: bool
    status: str
    def __init__(self, ok: _Optional[bool] = ..., status: _Optional[str] = ...) -> None: ...
