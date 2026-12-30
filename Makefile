.PHONY: install ui api chat test lint format eval migrate migration seed mcp docker demo

install:
	pip install -e ".[dev]"

ui:
	streamlit run src/support_agent/ui/app.py

api:
	uvicorn support_agent.api.app:app_factory --factory --reload --port 8000

demo:
	DEMO_MODE=true streamlit run src/support_agent/ui/app.py

chat:  # make chat c=C-1001
	support chat --customer $(c)

test:
	pytest --cov=support_agent --cov-report=term-missing

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

eval:
	support-eval --dataset data/eval/cases.jsonl

seed:
	support seed

mcp:
	support mcp-server

migrate:
	alembic upgrade head

migration:  # make migration m="add column"
	alembic revision --autogenerate -m "$(m)"

docker:
	docker compose up --build
