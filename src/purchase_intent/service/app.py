from contextlib import asynccontextmanager

from fastapi import FastAPI

from purchase_intent import db
from purchase_intent.model_store import load_model
from purchase_intent.service.middleware import log_predictions
from purchase_intent.service.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline, app.state.meta, app.state.version = load_model()

    db.init()
    yield
    app.state.pipeline = None


app = FastAPI(title="purchase-intent-service", version="1.0.0", lifespan=lifespan)
app.middleware("http")(log_predictions)
app.include_router(router)
