.PHONY: install dev backend frontend test lint clean help

help:
	@echo ""
	@echo "  make install     Install all dependencies"
	@echo "  make dev         Start backend + frontend concurrently"
	@echo "  make backend     Start backend only"
	@echo "  make frontend    Start frontend only"
	@echo "  make test        Run backend test suite"
	@echo "  make clean       Remove runtime data (uploads, meta, __pycache__)"
	@echo ""

install:
	cd backend && pip install -r requirements.txt
	cd frontend && npm install

dev:
	@echo "Starting backend and frontend..."
	@trap 'kill 0' SIGINT; \
	  cd backend && uvicorn app.main:app --reload --port 8000 & \
	  cd frontend && npm run dev & \
	  wait

backend:
	cd backend && uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

test:
	cd backend && python -m pytest

clean:
	rm -rf backend/uploads/* backend/meta/*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
