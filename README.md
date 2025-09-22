## MoipolaiAI - FPL Squad Generator

### Quickstart

1. Create a virtual env and install deps

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the API

```bash
uvicorn app.main:app --reload
```

3. Endpoints

- `GET /health` → status
- `POST /generate` → generate optimal 15-man squad
- `POST /reshuffle` → reshuffle with different bias

### Request examples

`POST /generate`

```json
{
  "gameweek": null,
  "mode": "default",
  "budget": 100.0,
  "prefer_differentials": false,
  "max_from_club": 3
}
```

`POST /reshuffle?bias=differentials`

```json
{
  "gameweek": null,
  "mode": "default",
  "budget": 100.0,
  "prefer_differentials": false,
  "max_from_club": 3
}
```

### Weighting modes

- default, double (DGW), blank (BGW), wildcard, end_season

### Notes

- Data sources: FPL bootstrap, fixtures, and event status APIs
- Optimizer uses PuLP with CBC to satisfy FPL constraints
- Prices are in millions; budget default is 100.0
