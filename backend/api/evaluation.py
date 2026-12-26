"""Evaluation endpoints used by the dashboard: runs, metrics, human reviews, dataset stats.

Runs are produced on a developer machine by the CLI runners (backend.evaluation.
run_retrieval_eval and run_answer_eval) and stored in the database, because a run takes
far longer than a serverless request may last. Human reviews are stored separately, so
re-running never overwrites them.
"""

import re

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from backend.api.dependencies import api_error, require_admin
from backend.config import get_settings
from backend.evaluation.citation_metrics import VERDICTS, compute_answer_metrics, iter_claims, save_review
from backend.evaluation.dataset import DatasetError, load_dataset
from backend.storage.repositories import EvaluationRepository

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])

# Only names the runners produce; anything else (e.g. "../x") is rejected.
_RUN_ID = re.compile(r"^(retrieval|answers)_\d{8}T\d{6}Z$")


class RunSummary(BaseModel):
    run_id: str
    kind: str
    timestamp: str
    git: str | None = None
    questions: int | None = None
    reviewed_claims: int | None = None


class ReviewRequest(BaseModel):
    key: str = Field(min_length=1, description="claim key: <question_id>/a<attempt>/<claim_id>")
    human_verdict: str | None = Field(default=None, description=f"one of {VERDICTS}, or null to delete")
    notes: str = Field(default="", max_length=2000)


def get_evaluation_repository(request: Request) -> EvaluationRepository:
    return EvaluationRepository(request.app.state.db)


def _load_run(run_id: str, repository: EvaluationRepository) -> dict:
    if not _RUN_ID.match(run_id):
        raise api_error(400, "invalid_run_id", "Not a valid evaluation run id.")
    run = repository.get_run(run_id)
    if run is None:
        raise api_error(404, "run_not_found", f"No evaluation run '{run_id}'.")
    run.setdefault("run_id", run_id)
    run.setdefault("kind", run_id.split("_", 1)[0])
    return run


@router.get("/runs", response_model=list[RunSummary])
def list_runs(repository: EvaluationRepository = Depends(get_evaluation_repository)) -> list[RunSummary]:
    counts = repository.review_counts()
    summaries = []
    for run in repository.list_runs():
        run_id = run.get("run_id", "")
        if not _RUN_ID.match(run_id):
            continue
        kind = run_id.split("_", 1)[0]
        questions = run.get("dataset", {}).get("evaluated") or run.get("dataset", {}).get("questions")
        summaries.append(RunSummary(run_id=run_id, kind=kind, timestamp=run.get("timestamp", ""), git=run.get("git"),
                                    questions=questions,
                                    reviewed_claims=counts.get(run_id, 0) if kind == "answers" else None))
    return summaries


@router.get("/runs/{run_id}")
def get_run(run_id: str, repository: EvaluationRepository = Depends(get_evaluation_repository)) -> dict:
    """The run, plus (answer runs) its human reviews, per-claim review rows and metrics."""
    run = _load_run(run_id, repository)
    if run["kind"] == "answers":
        reviews = repository.reviews(run_id)
        run["reviews"] = reviews
        run["metrics"] = compute_answer_metrics(run, reviews)
        run["claim_rows"] = [
            {key: row[key] for key in ("key", "question_id", "question_type", "attempt", "state")}
            | {"claim": row["claim"], "passages": [row["passages"][c["source_label"]] for c in row["claim"]["citations"]
                                                   if c["source_label"] in row["passages"]]}
            for row in iter_claims(run)
        ]
    return run


@router.get("/runs/{run_id}/metrics")
def get_metrics(run_id: str, repository: EvaluationRepository = Depends(get_evaluation_repository)) -> dict:
    run = _load_run(run_id, repository)
    if run["kind"] != "answers":
        return {"summary": run.get("summary", [])}
    return compute_answer_metrics(run, repository.reviews(run_id))


@router.put("/runs/{run_id}/reviews", dependencies=[Depends(require_admin)])
def put_review(
    run_id: str, request: ReviewRequest, repository: EvaluationRepository = Depends(get_evaluation_repository)
) -> dict:
    run = _load_run(run_id, repository)
    if run["kind"] != "answers":
        raise api_error(400, "not_reviewable", "Only answer-evaluation runs have claims to review.")
    if request.key not in {row["key"] for row in iter_claims(run)}:
        raise api_error(404, "claim_not_found", f"No claim '{request.key}' in run '{run_id}'.")
    try:
        reviews = save_review(repository, run_id, request.key, request.human_verdict, request.notes)
    except ValueError as exc:
        raise api_error(422, "invalid_verdict", str(exc)) from exc
    return {"reviewed_claims": len(reviews), "metrics": compute_answer_metrics(run, reviews)}


def _dataset_path():
    return get_settings().dataset_path


@router.get("/dataset")
def dataset_summary() -> dict:
    """Question counts by type and review state, so dataset gaps are visible."""
    path = _dataset_path()
    if not path.is_file():
        return {"path": path.name, "questions": 0, "by_type": {}, "reviewed": 0, "error": None}
    try:
        questions = load_dataset(path)
    except DatasetError as exc:
        return {"path": path.name, "questions": 0, "by_type": {}, "reviewed": 0, "error": str(exc)}
    by_type: dict[str, int] = {}
    for q in questions:
        by_type[q.type] = by_type.get(q.type, 0) + 1
    return {"path": path.name, "questions": len(questions), "by_type": by_type,
            "reviewed": sum(q.reviewed for q in questions), "error": None}
