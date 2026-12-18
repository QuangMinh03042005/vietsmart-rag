"""Route theo dõi job ingest nền."""

from fastapi import APIRouter, HTTPException, Request

from rag_core.api import schemas
from rag_core.api.deps import service_of

router = APIRouter(prefix="/v1/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=schemas.JobOut)
def get_job(request: Request, job_id: str) -> schemas.JobOut:
    job = service_of(request).get_job(job_id)
    if job is None:
        raise HTTPException(404, "Không tìm thấy job")
    return schemas.JobOut(
        id=job.id,
        status=job.status,
        document_id=job.document_id,
        error=job.error,
    )
