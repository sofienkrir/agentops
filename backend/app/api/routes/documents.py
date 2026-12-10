"""Document workspace endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Response, UploadFile
from fastapi.responses import FileResponse

from app.api.deps import get_container
from app.core.errors import AppError, NotFoundError, ValidationFailed
from app.schemas.api import DocumentOut, PageOut, UploadResponse
from app.services.container import Container

router = APIRouter(prefix="/documents", tags=["documents"])


def _out(doc: dict) -> dict:
    return {**doc, "is_sample": bool(doc.get("is_sample"))}


@router.post("", response_model=UploadResponse, summary="Upload one or more PDF files")
def upload(files: list[UploadFile] = File(..., description="PDF files"),
           c: Container = Depends(get_container)) -> dict:
    if len(files) > c.settings.max_files_per_upload:
        raise ValidationFailed(f"At most {c.settings.max_files_per_upload} files per upload.")
    saved, errors = [], []
    for upload_file in files:
        try:
            saved.append(_out(c.documents.save_upload(upload_file.file, upload_file.filename)))
        except AppError as exc:
            errors.append({"filename": upload_file.filename or "?", "code": exc.code,
                           "message": exc.message})
        finally:
            upload_file.file.close()
    if errors and not saved and len(errors) == 1:
        raise _reraise(errors[0])
    return {"documents": saved, "errors": errors}


def _reraise(error: dict) -> AppError:
    from app.core import errors as e

    cls = {"payload_too_large": e.PayloadTooLarge, "unsupported_file": e.UnsupportedFile,
           "validation_error": e.ValidationFailed}.get(error["code"], e.AppError)
    return cls(error["message"])


@router.post("/samples", response_model=UploadResponse,
             summary="Add the bundled fictional sample PDFs to the workspace")
def load_samples(c: Container = Depends(get_container)) -> dict:
    return {"documents": [_out(d) for d in c.documents.load_samples()], "errors": []}


@router.get("", response_model=list[DocumentOut], summary="List documents")
def list_documents(c: Container = Depends(get_container)) -> list[dict]:
    return [_out(d) for d in c.db.list_documents()]


@router.get("/{document_id}", summary="Document metadata and page overview")
def get_document(document_id: str, c: Container = Depends(get_container)) -> dict:
    doc = _out(c.documents.get(document_id))
    with c.db.connect() as conn:
        pages = [dict(r) for r in conn.execute(
            "SELECT page_number, char_count, substr(text, 1, 220) AS preview FROM pages "
            "WHERE document_id = ? ORDER BY page_number", (document_id,))]
    doc.pop("stored_path", None)
    return {**doc, "pages": pages}


@router.get("/{document_id}/status", summary="Processing status")
def status(document_id: str, c: Container = Depends(get_container)) -> dict:
    doc = c.documents.get(document_id)
    return {"id": doc["id"], "status": doc["status"], "error": doc["error"],
            "page_count": doc["page_count"], "chunk_count": doc["chunk_count"]}


@router.get("/{document_id}/file", summary="Original PDF (inline)", response_class=FileResponse)
def file(document_id: str, c: Container = Depends(get_container)) -> FileResponse:
    doc = c.documents.get(document_id)
    return FileResponse(c.documents.file_path(document_id), media_type="application/pdf",
                        filename=doc["filename"], content_disposition_type="inline")


@router.get("/{document_id}/pages/{page_number}", response_model=PageOut,
            summary="Extracted text of one page and the chunks on it")
def page(document_id: str, page_number: int, c: Container = Depends(get_container)) -> dict:
    doc = c.documents.get(document_id)
    row = c.db.get_page(document_id, page_number)
    if not row:
        raise NotFoundError(f"Page {page_number} does not exist in '{doc['filename']}'.")
    chunks = [{k: ch[k] for k in ("id", "chunk_index", "text", "char_start", "char_end",
                                   "injection_flag")}
              for ch in c.db.list_chunks([document_id], page_number)]
    return {"document_id": document_id, "page_number": page_number,
            "page_count": doc["page_count"], "text": row["text"], "chunks": chunks}


@router.delete("/{document_id}", status_code=204, summary="Remove a document from the workspace")
def delete(document_id: str, c: Container = Depends(get_container)) -> Response:
    c.documents.delete(document_id)
    return Response(status_code=204)
