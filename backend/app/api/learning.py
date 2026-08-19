"""Learning endpoints (phase 17).

Training, evaluation, deployment and rollback are operator actions, exposed
here so the model lifecycle is visible rather than hidden inside a scheduler.

`POST /train` fits candidates and runs the validation gate. It deploys nothing
unless `activate` is set, and even then the store refuses any model the gate did
not pass — so there is no request that can put an unvalidated model into
service.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/learning", tags=["learning"])


@router.get("/status")
async def learning_status() -> dict[str, Any]:
    from learning.manager import manager

    return manager.status()


@router.get("/dataset")
async def dataset() -> dict[str, Any]:
    from learning.dataset import build

    return build().summary()


class TrainRequest(BaseModel):
    activate: bool = Field(
        default=False,
        description="Deploy the models that pass the validation gate",
    )


@router.post("/train")
async def train(payload: TrainRequest) -> dict[str, Any]:
    from learning.manager import manager

    return manager.train(activate=payload.activate)


@router.get("/models")
async def models() -> dict[str, Any]:
    from learning.store import store

    return {"records": store.catalogue()}


@router.get("/models/{model_id}")
async def model(model_id: str) -> dict[str, Any]:
    from learning.store import store

    record = store.get(model_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no model '{model_id}'")
    return record.to_dict()


@router.post("/models/{model_id}/validate")
async def validate(model_id: str) -> dict[str, Any]:
    from learning.store import store

    try:
        passed, result = store.validate(model_id)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no model '{model_id}'") from None
    return {"model_id": model_id, "validated": passed, "gate": result.to_dict()}


@router.post("/models/{model_id}/activate")
async def activate(model_id: str) -> dict[str, Any]:
    from learning.manager import manager

    try:
        return manager.activate(model_id)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no model '{model_id}'") from None
    except PermissionError as exc:
        # An unvalidated model is not a bad request to be retried differently;
        # it is a refusal with a reason.
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None


class RollbackRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


@router.post("/rollback")
async def rollback(payload: RollbackRequest) -> dict[str, Any]:
    from learning.manager import manager

    return manager.rollback(payload.name)


class AdviceRequest(BaseModel):
    task: str = Field(default="", max_length=300)
    application: str = Field(default="", max_length=120)
    intent: str = Field(default="", max_length=60)
    environment: str = Field(default="agent", max_length=40)
    device: str = Field(default="local", max_length=40)
    step_count: int = Field(default=0, ge=0, le=200)
    candidates: list[str] = Field(default_factory=list)


@router.post("/advise")
async def advise(payload: AdviceRequest) -> dict[str, Any]:
    """Rank candidate strategies. Advisory only — this grants nothing."""
    from learning.loop import advise as rank

    advice = await rank(
        task=payload.task,
        application=payload.application,
        candidates=payload.candidates or None,
        intent=payload.intent,
        environment=payload.environment,
        device=payload.device,
        step_count=payload.step_count,
    )
    return advice.to_dict()


class PredictRequest(BaseModel):
    application: str = Field(default="", max_length=120)
    strategy: str = Field(default="", max_length=160)
    intent: str = Field(default="", max_length=60)
    environment: str = Field(default="agent", max_length=40)
    device: str = Field(default="local", max_length=40)
    step_count: int = Field(default=0, ge=0, le=200)
    actions: list[str] = Field(default_factory=list)


@router.post("/predict/success")
async def predict_success(payload: PredictRequest) -> dict[str, Any]:
    from learning.models import success_model

    return (await success_model.predict(payload.model_dump())).to_dict()


@router.post("/predict/failure")
async def predict_failure(payload: PredictRequest) -> dict[str, Any]:
    from learning.models import failure_model

    return (await failure_model.predict(payload.model_dump())).to_dict()


@router.get("/applications")
async def applications() -> dict[str, Any]:
    from learning.manager import manager

    return manager.learn_applications(apply=False)


class ApplyRequest(BaseModel):
    apply: bool = Field(default=True)


@router.post("/applications/apply")
async def apply_applications(payload: ApplyRequest) -> dict[str, Any]:
    """Write measured orderings into the application profiles."""
    from learning.manager import manager

    return manager.learn_applications(apply=payload.apply)
