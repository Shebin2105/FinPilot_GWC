"""FinPilot API."""
from fastapi import FastAPI

app = FastAPI(title="FinPilot")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
