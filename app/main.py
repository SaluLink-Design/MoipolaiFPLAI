from fastapi import FastAPI, Query
from pydantic import BaseModel
from typing import List, Optional, Literal
import orjson

from .services.fetchers import DataService
from .services.weighting import WeightingService, GameweekContext
from .services.optimizer import SquadOptimizer

app = FastAPI(title="MoipolaiAI FPL Squad Generator", version="0.1.0")

data_service = DataService()
weighting_service = WeightingService()
optimizer = SquadOptimizer()


class GenerateRequest(BaseModel):
	gameweek: Optional[int] = None
	mode: Literal[
		"default",
		"double",
		"blank",
		"wildcard",
		"end_season",
	] = "default"
	budget: float = 100.0
	prefer_differentials: bool = False
	max_from_club: int = 3


class PlayerOut(BaseModel):
	id: int
	name: str
	position: str
	team: str
	price: float
	score: float


class SquadOut(BaseModel):
	players: List[PlayerOut]
	total_cost: float
	total_score: float
	gameweek: int
	captain_id: Optional[int]
	vice_captain_id: Optional[int]


@app.get("/health")
async def health():
	return {"status": "ok"}


@app.post("/generate", response_model=SquadOut)
async def generate_squad(payload: GenerateRequest):
	current_gw = await data_service.get_current_gameweek() if payload.gameweek is None else payload.gameweek
	context = GameweekContext.from_mode(payload.mode)
	players_df, fixtures_df = await data_service.get_player_and_fixture_data(current_gw)
	player_scores = weighting_service.score_players(players_df, fixtures_df, current_gw, context)
	squad = optimizer.build_optimal_squad(
		player_scores,
		budget=payload.budget,
		max_from_club=payload.max_from_club,
		prefer_differentials=payload.prefer_differentials,
	)
	return squad


@app.post("/reshuffle", response_model=SquadOut)
async def reshuffle_squad(
	payload: GenerateRequest,
	bias: Literal["form", "fixtures", "value", "rotation", "differentials"] = Query("differentials")
):
	# Adjust mode/weights based on bias, then reuse generate
	mode = payload.mode
	context = GameweekContext.from_mode(mode).with_bias(bias)
	current_gw = await data_service.get_current_gameweek() if payload.gameweek is None else payload.gameweek
	players_df, fixtures_df = await data_service.get_player_and_fixture_data(current_gw)
	player_scores = weighting_service.score_players(players_df, fixtures_df, current_gw, context)
	squad = optimizer.build_optimal_squad(
		player_scores,
		budget=payload.budget,
		max_from_club=payload.max_from_club,
		prefer_differentials=True if bias == "differentials" else payload.prefer_differentials,
	)
	return squad
