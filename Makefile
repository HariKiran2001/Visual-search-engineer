.PHONY: install demo index app test lint docker

install:
	pip install -r requirements-dev.txt

demo:
	python scripts/create_demo_catalog.py --output data/demo_catalog

index:
	python -m visual_search_engine.indexer --image-dir data/demo_catalog/images --metadata data/demo_catalog/catalog.csv --output-dir artifacts/index

app:
	streamlit run app/streamlit_app.py

test:
	pytest -q

lint:
	ruff check .

docker:
	docker build -t visual-search-engine .
