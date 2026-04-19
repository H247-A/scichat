.PHONY: up down logs logs-backend test lint evaluate clean

up:
	docker compose up -d --build
	@echo ""
	@echo "Stack is up:"
	@echo "  Frontend:       http://localhost:3000"
	@echo "  Backend docs:   http://localhost:8000/docs"
	@echo "  Backend health: http://localhost:8000/health"

down:
	docker compose down

logs:
	docker compose logs -f

logs-backend:
	docker compose logs -f backend

test:
	cd backend && python -m pytest tests/ -v

lint:
	cd backend && ruff check app/ tests/

evaluate:
	cd backend && python -m app.evaluation.run

clean:
	docker compose down -v
	rm -rf backend/data/chroma backend/data/papers
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
