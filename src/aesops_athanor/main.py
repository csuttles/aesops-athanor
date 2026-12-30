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
    return request.app.state.controller


ControllerDep = Annotated[LexemeController, Depends(get_controller)]


def create_app(
    mongo_uri: str = "mongodb://localhost:27017",
    db_name: str = "aesops_athanor",
    controller_override: LexemeController | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Aesop's Athanor",
        description="Phonetic, Metrical, & Associative Rhyme Forge",
        version="0.1.0",
    )

    if controller_override is not None:
        app.state.controller = controller_override
    else:
        client: MongoClient = MongoClient(mongo_uri)
        engine = PhoneticEngine(use_g2p_fallback=True)
        repository = MongoWordRepository(collection=client[db_name]["lexemes"], phonetic_engine=engine)
        app.state.controller = LexemeController(repository=repository)

    @app.get("/api/v1/lexemes/{word}", response_model=WordEntry)
    def get_lexeme(word: str, controller: ControllerDep) -> WordEntry:
        entry = controller.inspect_word(word)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Lexeme '{word}' not found in Athanor.")
        return entry

    @app.post("/api/v1/lexemes/{word}/associations", response_model=WordEntry)
    def add_lexeme_association(
        word: str,
        payload: AssociationRequest,
        controller: ControllerDep,
    ) -> WordEntry:
        updated = controller.link_association(word=word, payload=payload)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Lexeme '{word}' not found in Athanor.")
        return updated

    @app.get("/api/v1/search", response_model=GroupedSearchResponse)
    def search_lexemes(
        controller: ControllerDep,
        q: Annotated[str, Query(description="Compound query (#tag @texture 10 ~rhyme wild* -exclude)")] = "",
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
        limit: Annotated[int, Query(ge=1, le=250)] = 60,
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
        return controller.query_lexemes(raw_q=q, criteria=criteria)

    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()

