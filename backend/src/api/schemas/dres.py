"""DRES request models; independent of retrieval/model dependencies."""

from pydantic import BaseModel, Field, StrictFloat


class DresLoginRequest(BaseModel):
    dres_url: str
    username: str
    password: str


class DresEvaluationsRequest(BaseModel):
    dres_url: str
    session_id: str


class DresCurrentTaskRequest(DresEvaluationsRequest):
    evaluation_id: str


class DresAnswerRequest(BaseModel):
    task: str = "kis"
    items: list[dict] = Field(default_factory=list)
    answer: str | None = None
    video_id: str | None = None
    frame_id: int | None = None
    timestamp: StrictFloat | str | None = None
    dataset: str | None = None

    @property
    def media_items(self) -> list[dict]:
        if not self.items and self.video_id:
            return [{
                "video_id": self.video_id,
                "frame_id": self.frame_id,
                "timestamp": self.timestamp,
                "dataset": self.dataset,
            }]
        return self.items


class DresSubmitRequest(DresCurrentTaskRequest, DresAnswerRequest):
    expected_task_name: str
    expected_task_type: str
