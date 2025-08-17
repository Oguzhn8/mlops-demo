.PHONY: train run docker
train:
	python -m pipeline.train
run:
	uvicorn app.api:app --reload --port 8000
docker:
	docker build -t mlops-demo:latest .