.PHONY: train forecast lint test

train:
	python -m src.models.train --config configs/params.yaml

forecast:
	python -m src.models.infer --future_csv data/external/future_calendar.csv --out_csv models/artifacts/forecast_42d.csv

lint:
	python -m pip install black isort
	black .
	isort .

test:
	pytest -q
