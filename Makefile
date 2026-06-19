.PHONY: install test lint clean run-pipeline

install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v --cov=. --cov-report=term-missing

lint:
	black . --check
	flake8 . --max-line-length=100 --exclude=.git,__pycache__,outputs,data
	isort . --check-only

format:
	black .
	isort .

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov outputs/reports/coverage

run-pipeline:
	python scripts/run_pipeline.py --stage all --model rf

run-pipeline-xgb:
	python scripts/run_pipeline.py --stage all --model xgb

run-pipeline-unet:
	python scripts/run_pipeline.py --stage all --model unet

mlflow-ui:
	mlflow ui --backend-store-uri mlruns --port 5000
