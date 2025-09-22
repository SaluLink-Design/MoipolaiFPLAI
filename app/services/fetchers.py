from __future__ import annotations

import asyncio
from typing import Tuple
import httpx
import pandas as pd
from datetime import datetime, timezone

FPL_BOOTSTRAP_STATIC = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES = "https://fantasy.premierleague.com/api/fixtures/"
FPL_EVENT_STATUS = "https://fantasy.premierleague.com/api/event-status/"


class DataService:
	def __init__(self):
		self._client = httpx.AsyncClient(timeout=20)
		self._cache: dict[str, tuple[datetime, object]] = {}
		self._ttl_seconds = 600

	async def _get_json(self, url: str):
		key = f"json::{url}"
		now = datetime.now(timezone.utc)
		if key in self._cache:
			cached_at, value = self._cache[key]
			if (now - cached_at).total_seconds() < self._ttl_seconds:
				return value
		resp = await self._client.get(url)
		resp.raise_for_status()
		data = resp.json()
		self._cache[key] = (now, data)
		return data

	async def get_current_gameweek(self) -> int:
		status = await self._get_json(FPL_EVENT_STATUS)
		events = status.get("status", [])
		for ev in events:
			if ev.get("status") in ("P","L"):
				return int(ev.get("event", 1))
		# Fallback from bootstrap if needed
		bs = await self._get_json(FPL_BOOTSTRAP_STATIC)
		for ev in bs.get("events", []):
			if ev.get("is_current"):
				return int(ev.get("id", 1))
		return int(bs.get("next_event", 1) or 1)

	async def get_player_and_fixture_data(self, gameweek: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
		bootstrap, fixtures = await asyncio.gather(
			self._get_json(FPL_BOOTSTRAP_STATIC), self._get_json(FPL_FIXTURES)
		)
		players = pd.DataFrame(bootstrap.get("elements", []))
		teams = pd.DataFrame(bootstrap.get("teams", []))[["id","name","short_name"]].rename(columns={"id":"team_id"})
		players = players.merge(teams, left_on="team", right_on="team_id", how="left")

		fx_df = pd.DataFrame(fixtures)
		if not fx_df.empty:
			fx_df = fx_df[fx_df["event"] == gameweek]
		return players, fx_df

	async def aclose(self):
		await self._client.aclose()
