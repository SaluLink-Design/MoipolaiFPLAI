from __future__ import annotations

from typing import Optional
import pandas as pd
from pydantic import BaseModel
import pulp

# FPL constraints
TOTAL_PLAYERS = 15
POSITION_REQUIREMENTS = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
MAX_PER_CLUB_DEFAULT = 3


class PlayerOut(BaseModel):
	id: int
	name: str
	position: str
	team: str
	price: float
	score: float


class SquadOut(BaseModel):
	players: list[PlayerOut]
	total_cost: float
	total_score: float
	gameweek: int
	captain_id: Optional[int] = None
	vice_captain_id: Optional[int] = None


class SquadOptimizer:
	def build_optimal_squad(
		self,
		player_scores: pd.DataFrame,
		budget: float = 100.0,
		max_from_club: int = MAX_PER_CLUB_DEFAULT,
		prefer_differentials: bool = False,
		gameweek: int | None = None,
	) -> SquadOut:
		df = player_scores.copy()
		df = df.dropna(subset=["position","price","score"]).reset_index(drop=True)

		# If prefer differentials, lightly boost lower ownership players
		if prefer_differentials and "selected_by_percent" in df.columns:
			ownership = pd.to_numeric(df["selected_by_percent"], errors="coerce").fillna(0.0)
			boost = (ownership.max() - ownership) / (ownership.max() or 1.0)
			df["score"] = df["score"] * (1.0 + 0.1 * boost)

		# Decision variables
		indices = list(df.index)
		x = pulp.LpVariable.dicts("x", indices, lowBound=0, upBound=1, cat=pulp.LpBinary)

		problem = pulp.LpProblem("FPL_Squad_Optimization", pulp.LpMaximize)
		problem += pulp.lpSum([x[i] * float(df.loc[i, "score"]) for i in indices])

		# Budget constraint
		problem += pulp.lpSum([x[i] * float(df.loc[i, "price"]) for i in indices]) <= budget

		# Total players
		problem += pulp.lpSum([x[i] for i in indices]) == TOTAL_PLAYERS

		# Position constraints (at least the required numbers)
		for pos, required in POSITION_REQUIREMENTS.items():
			problem += pulp.lpSum([x[i] for i in indices if df.loc[i, "position"] == pos]) == required

		# Club constraints
		for club_id in df["team"].dropna().unique():
			problem += pulp.lpSum([x[i] for i in indices if df.loc[i, "team"] == club_id]) <= max_from_club

		# Solve
		problem.solve(pulp.PULP_CBC_CMD(msg=False))

		selected = df[[i for i in indices if x[i].value() == 1]]
		players = []
		for i in selected.index:
			players.append(
				PlayerOut(
					id=int(selected.loc[i, "id"]),
					name=str(selected.loc[i, "name"]),
					position=str(selected.loc[i, "position"]),
					team=str(selected.loc[i, "team_name"] if "team_name" in selected.columns else selected.loc[i, "team"]),
					price=float(selected.loc[i, "price"]),
					score=float(selected.loc[i, "score"]),
				)
			)

		total_cost = float(selected["price"].sum()) if not selected.empty else 0.0
		total_score = float(selected["score"].sum()) if not selected.empty else 0.0

		captain_id = None
		vice_captain_id = None
		if not selected.empty:
			best_two = selected.sort_values("score", ascending=False).head(2)
			if len(best_two) >= 1:
				captain_id = int(best_two.iloc[0]["id"])
			if len(best_two) >= 2:
				vice_captain_id = int(best_two.iloc[1]["id"])

		return SquadOut(
			players=players,
			total_cost=total_cost,
			total_score=total_score,
			gameweek=gameweek or 0,
			captain_id=captain_id,
			vice_captain_id=vice_captain_id,
		)
