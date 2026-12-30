import os
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from pymongo import MongoClient

from aesops_athanor.controllers.lexeme_controller import (
    AssociationRequest,
    GroupedSearchResponse,
    LexemeController,
)
from aesops_athanor.models.phonetic_engine import PhoneticEngine
from aesops_athanor.models.query_spec import GroupByMode, SearchCriteria
from aesops_athanor.models.word_entry import ArticulationClass, MeterFoot, WordEntry
from aesops_athanor.repositories.mongo_repo import MongoWordRepository

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


def get_controller(request: Request) -> LexemeController:
    return request.app.state.controller  # type: ignore[no-any-return]


def create_app(mongo_uri: str | None = None, db_name: str | None = None) -> FastAPI:
    uri = mongo_uri or os.getenv("ATHANOR_MONGO_URI", "mongodb://localhost:27017")
    database = db_name or os.getenv("ATHANOR_DB_NAME", "aesops_athanor")

    app = FastAPI(
        title="Aesop's Athanor",
        description="Phonetic, rhythmic, and semantic workbench for lyricists.",
        version="0.1.0",
    )

    client: MongoClient = MongoClient(uri)  # type: ignore[type-arg]
    collection = client[database]["lexemes"]
    engine = PhoneticEngine()
    repository = MongoWordRepository(collection=collection, phonetic_engine=engine)
    app.state.controller = LexemeController(repository=repository)

    ControllerDep = Annotated[LexemeController, Depends(get_controller)]

    @app.get("/api/v1/lexemes/{word}", response_model=WordEntry)
    def get_lexeme(word: str, ctrl: ControllerDep) -> WordEntry:
        entry = ctrl.get_lexeme(word)
        if not entry:
            raise HTTPException(status_code=404, detail=f"Lexeme '{word}' not found.")
        return entry

    @app.get("/api/v1/search", response_model=GroupedSearchResponse)
    def search_lexemes(
        ctrl: ControllerDep,
        q: Annotated[str | None, Query(description="Compound query string")] = None,
        rhyme_with: Annotated[str | None, Query()] = None,
        assonance_with: Annotated[str | None, Query()] = None,
        stress_mask: Annotated[str | None, Query()] = None,
        meter_foot: Annotated[MeterFoot | None, Query()] = None,
        dominant_texture: Annotated[ArticulationClass | None, Query()] = None,
        min_percussive: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        min_sibilance: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        min_flow: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        syllable_count: Annotated[int | None, Query(ge=1)] = None,
        group_by: Annotated[GroupByMode, Query()] = GroupByMode.NONE,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> GroupedSearchResponse:
        criteria = SearchCriteria(
            rhyme_with=rhyme_with,
            assonance_with=assonance_with,
            stress_mask=stress_mask,
            meter_foot=meter_foot,
            dominant_texture=dominant_texture,
            min_percussive=min_percussive,
            min_sibilance=min_sibilance,
            min_flow=min_flow,
            syllable_count=syllable_count,
            group_by=group_by,
            limit=limit,
        )
        return ctrl.query_lexemes(q, criteria)

    @app.post("/api/v1/lexemes/{word}/associations", response_model=WordEntry)
    def add_association(
        word: str,
        payload: AssociationRequest,
        ctrl: ControllerDep,
    ) -> WordEntry:
        updated = ctrl.add_association(word, payload)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Lexeme '{word}' not found.")
        return updated

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


app = create_app()

