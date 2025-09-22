from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import pandas as pd


@dataclass
class Weights:
	predicted_points: float
	fixture_difficulty: float
	value_per_million: float
	rotation_minutes: float
	form: float


def _normalize(weights: Weights) -> Weights:
	total = (
		weights.predicted_points
		+ weights.fixture_difficulty
		+ weights.value_per_million
		+ weights.rotation_minutes
		+ weights.form
	)
	if total == 0:
		return weights
	scale = 1.0 / total
	return Weights(
		predicted_points=weights.predicted_points * scale,
		fixture_difficulty=weights.fixture_difficulty * scale,
		value_per_million=weights.value_per_million * scale,
		rotation_minutes=weights.rotation_minutes * scale,
		form=weights.form * scale,
	)


@dataclass
class GameweekContext:
	mode: Literal["default","double","blank","wildcard","end_season"] = "default"
	weights: Weights = None

	@staticmethod
	def from_mode(mode: str) -> "GameweekContext":
		mode = mode.lower()
		if mode == "double":
			w = Weights(0.45, 0.30, 0.05, 0.20, 0.0)
		elif mode == "blank":
			w = Weights(0.35, 0.20, 0.15, 0.25, 0.05)
		elif mode == "wildcard":
			w = Weights(0.40, 0.30, 0.05, 0.10, 0.15)
		elif mode == "end_season":
			w = Weights(0.40, 0.20, 0.05, 0.15, 0.20)
		else:
			w = Weights(0.40, 0.25, 0.10, 0.15, 0.10)
		return GameweekContext(mode=mode if mode in {"double","blank","wildcard","end_season"} else "default", weights=_normalize(w))

	def with_bias(self, bias: str) -> "GameweekContext":
		w = self.weights
		if bias == "form":
			w = Weights(w.predicted_points, w.fixture_difficulty, w.value_per_million, w.rotation_minutes, w.form + 0.1)
		elif bias == "fixtures":
			w = Weights(w.predicted_points, w.fixture_difficulty + 0.1, w.value_per_million, w.rotation_minutes, w.form)
		elif bias == "value":
			w = Weights(w.predicted_points, w.fixture_difficulty, w.value_per_million + 0.1, w.rotation_minutes, w.form)
		elif bias == "rotation":
			w = Weights(w.predicted_points, w.fixture_difficulty, w.value_per_million, w.rotation_minutes + 0.1, w.form)
		elif bias == "differentials":
			# handled later in optimizer via prefer_differentials
			return self
		return GameweekContext(mode=self.mode, weights=_normalize(w))


class WeightingService:
	def score_players(self, players_df: pd.DataFrame, fixtures_df: pd.DataFrame, gw: int, context: GameweekContext) -> pd.DataFrame:
		w = context.weights
		df = players_df.copy()

		# Derive or fallback metrics from FPL bootstrap data
		df["predicted_points"] = df.get("ep_next").astype(float).fillna(0.0)
		df["form_val"] = pd.to_numeric(df.get("form"), errors="coerce").fillna(0.0)
		df["minutes_recent"] = pd.to_numeric(df.get("minutes"), errors="coerce").fillna(0.0) / max(df.get("minutes").max() or 1, 1)
		df["value_per_m"] = pd.to_numeric(df.get("now_cost"), errors="coerce").replace(0, pd.NA)
		df["value_per_m"] = (pd.to_numeric(df.get("total_points"), errors="coerce").fillna(0.0)) / (df["value_per_m"].fillna(1) / 10.0)

		# Simple fixture difficulty proxy: average of opponent difficulty for the gw
		fixture_diff = 0.0
		if fixtures_df is not None and not fixtures_df.empty:
			# FPL fixtures include team_a, team_h and team_a_difficulty, team_h_difficulty
			team_difficulty = {}
			for _, row in fixtures_df.iterrows():
				team_difficulty[row["team_h"]] = row.get("team_h_difficulty", 3)
				team_difficulty[row["team_a"]] = row.get("team_a_difficulty", 3)
			# Map player's team to its upcoming diff (lower is easier so invert)
			df["fixture_difficulty"] = df["team"].map(lambda t: 6 - team_difficulty.get(t, 3))
		else:
			df["fixture_difficulty"] = 3.0

		# Normalize columns to 0-1 scale for weighted sum
		def safe_norm(series: pd.Series) -> pd.Series:
			min_v = float(series.min()) if len(series) else 0.0
			max_v = float(series.max()) if len(series) else 1.0
			if max_v - min_v == 0:
				return series.fillna(0.0) * 0
			return (series - min_v) / (max_v - min_v)

		df["n_pred"] = safe_norm(df["predicted_points"])
		df["n_fix"] = safe_norm(df["fixture_difficulty"])
		df["n_vpm"] = safe_norm(df["value_per_m"])
		df["n_min"] = safe_norm(df["minutes_recent"])
		df["n_form"] = safe_norm(df["form_val"])

		df["score"] = (
			w.predicted_points * df["n_pred"]
			+ w.fixture_difficulty * df["n_fix"]
			+ w.value_per_million * df["n_vpm"]
			+ w.rotation_minutes * df["n_min"]
			+ w.form * df["n_form"]
		)

		# Attach essentials expected downstream
		df.rename(columns={"web_name": "name", "now_cost": "price_tenths"}, inplace=True)
		df["price"] = (pd.to_numeric(df["price_tenths"], errors="coerce").fillna(0.0) / 10.0).round(1)
		df["position"] = df["element_type"].map({1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"})
		df["team_name"] = df.get("short_name").fillna(df.get("name"))

		# Minimal columns
		return df[["id","name","position","team_name","price","selected_by_percent","score","element_type","team"]].copy()
