IMAGE_NAME := yubi-bond-engine:latest

.PHONY: run ui test build clean

build:
	docker build -t $(IMAGE_NAME) .

run: build
	docker run --rm $(IMAGE_NAME)

ui: build
	docker run --rm -p 8000:8000 $(IMAGE_NAME) uvicorn bond_engine.api:app --host 0.0.0.0 --port 8000

test: build
	docker run --rm $(IMAGE_NAME) pytest -v

clean:
	docker rmi -f $(IMAGE_NAME)
