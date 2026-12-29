"""Local FastAPI service around the outlook engine (M9).

Privacy: requests are handled in memory only. Nothing is written to disk or logged, and
responses carry `Cache-Control: no-store`. Validation errors list where and what, but never
echo the submitted values. `outlook serve` binds to 127.0.0.1 only; there is no host option.

Status codes: 200 for every outlook, including `status="refused"` (well-formed input that the
models do not cover); 413 for bodies over MAX_BYTES; 422 for malformed JSON or CSV; 503 if no
engine is built.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from glaucoma_outlook import __version__
from glaucoma_outlook.api.upload import parse_csv, template
from glaucoma_outlook.config import default_data_dir
from glaucoma_outlook.data.acquire import DataError
from glaucoma_outlook.engine import Engine, EyeHistory, OutlookResult, load
from glaucoma_outlook.engine.outlook import prepare
from glaucoma_outlook.engine.schema import DISCLAIMER

MAX_BYTES = 1_000_000
CSV_BODY = {
    "requestBody": {
        "required": True,
        "content": {"text/csv": {"schema": {"type": "string"}, "example": template()}},
    }
}
DESCRIPTION = (
    f"{DISCLAIMER}\n\nLocal research API. Uploads are processed in memory and never stored or "
    "logged. Send one eye per request, with no names, record numbers or dates."
)


class Summary(BaseModel):
    tests: int
    follow_up_years: float
    eye: str
    mtd_latest: float = Field(description="mean TD of the latest test (dB)")
    age_given: bool


class ValidationReport(BaseModel):
    valid: bool = Field(description="the engine can give an outlook for this eye")
    reasons: list[str] = Field(default_factory=list, description="why it cannot, if not valid")
    warnings: list[str] = Field(default_factory=list)
    summary: Summary | None = None


class Health(BaseModel):
    status: str
    version: str
    engine: str | None
    message: str = ""


class BodyLimit:
    """ASGI middleware: 413 as soon as a request body passes `max_bytes`.

    The bytes received are counted, so a chunked body without a Content-Length is stopped too,
    before it is held in memory or parsed.
    """

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        too_big = JSONResponse({"detail": f"Body over {self.max_bytes} bytes."}, 413,
                               headers={"Cache-Control": "no-store"})  # fmt: skip
        size = dict(scope["headers"]).get(b"content-length", b"")
        if size.isdigit() and int(size) > self.max_bytes:
            return await too_big(scope, receive, send)
        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] != "http.request":  # the client left before sending it all
                return None
            body += message.get("body", b"")
            if len(body) > self.max_bytes:
                return await too_big(scope, receive, send)
            more = message.get("more_body", False)
        whole = {"type": "http.request", "body": bytes(body), "more_body": False}
        replay = iter([whole])

        async def received():
            return next(replay, None) or await receive()

        return await self.app(scope, received, send)


def create_app(engine: Engine | None = None, data_dir: Path | None = None) -> FastAPI:
    """App factory. Pass an engine (tests) or let it load data/models/engine_v1 on first use."""
    app = FastAPI(title="Glaucoma Outlook (local research API)", version=__version__,
                  description=DESCRIPTION)  # fmt: skip

    @cache
    def _engine() -> Engine:
        return engine or load(data_dir or default_data_dir())

    def get_engine() -> Engine:
        try:
            return _engine()
        except DataError as e:
            raise HTTPException(503, f"No outlook engine: {e}") from None

    @app.middleware("http")
    async def privacy(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    app.add_middleware(BodyLimit, max_bytes=MAX_BYTES)  # added last, so it runs first

    @app.exception_handler(RequestValidationError)
    async def no_echo(_: Request, exc: RequestValidationError):
        """Where and what was wrong, without the submitted values."""
        detail = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", "")} for e in exc.errors()]
        return JSONResponse({"detail": detail}, 422)

    async def body_csv(request: Request) -> tuple[EyeHistory, list[str]]:
        parsed = parse_csv(await request.body())
        if parsed.eye is None:
            raise HTTPException(422, parsed.errors)
        return parsed.eye, parsed.warnings

    def report(eye: EyeHistory, warnings: list[str]) -> ValidationReport:
        p, reasons = prepare(eye)
        if p is None:
            return ValidationReport(valid=False, reasons=reasons, warnings=warnings)
        s = Summary(tests=len(p.t), follow_up_years=round(float(p.t[-1]), 2), eye=eye.eye,
                    mtd_latest=round(float(p.mtd[-1]), 2), age_given=p.age_given)  # fmt: skip
        if not p.age_given:
            warnings = [*warnings, "Age not given: the median development age will be used."]
        return ValidationReport(valid=True, warnings=warnings, summary=s)

    def outlook(eye: EyeHistory, warnings: list[str]) -> OutlookResult:
        res = get_engine().predict(eye)
        return res.model_copy(update={"warnings": warnings + res.warnings})

    @app.get("/health", response_model=Health)
    def health() -> Health:
        try:
            return Health(status="ok", version=__version__, engine=_engine().version)
        except DataError as e:
            return Health(status="no engine", version=__version__, engine=None, message=str(e))

    @app.get("/template.csv", response_class=PlainTextResponse)
    def csv_template() -> str:
        """Header row of the CSV upload format (54-point TD layout)."""
        return template()

    @app.post("/validate", response_model=ValidationReport)
    def validate(eye: EyeHistory) -> ValidationReport:
        """Check one eye without forecasting. Needs no engine."""
        return report(eye, [])

    @app.post("/predict", response_model=OutlookResult)
    def predict(eye: EyeHistory) -> OutlookResult:
        """Outlook for one eye."""
        return outlook(eye, [])

    @app.post("/validate/csv", response_model=ValidationReport, openapi_extra=CSV_BODY)
    async def validate_csv(request: Request) -> ValidationReport:
        """Check one eye's CSV (see /template.csv) without forecasting."""
        eye, warnings = await body_csv(request)
        return report(eye, warnings)

    @app.post("/predict/csv", response_model=OutlookResult, openapi_extra=CSV_BODY)
    async def predict_csv(request: Request) -> OutlookResult:
        """Outlook for one eye's CSV (see /template.csv)."""
        eye, warnings = await body_csv(request)
        return outlook(eye, warnings)

    return app
