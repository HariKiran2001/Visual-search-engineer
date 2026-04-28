# Visual Search Engine

CLIP-powered multimodal visual search for apparel recommendations. The system embeds product images with Hugging Face Transformers, indexes vectors with FAISS, and serves image-to-image search through a Streamlit UI. Optional object-level detection crops people, shirts, pants, shoes, and bags before retrieval for context-aware matching.

## Highlights

- CLIP image embeddings with PyTorch and Transformers
- FAISS nearest-neighbor retrieval for low-latency search over large catalogs
- Optional object-level crop extraction using a Hugging Face zero-shot detector
- Streamlit upload UI for visually similar apparel recommendations
- Batch indexing CLI for 100K+ image catalogs
- Dockerfile, SageMaker entrypoint, tests, and GitHub Actions CI

## Architecture

```text
catalog images + metadata
        |
        v
CLIP embedding pipeline
        |
        v
FAISS index + metadata store
        |
        v
Streamlit search UI / Python API
        |
        v
similar apparel results
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Build a demo index from sample catalog records
python scripts/create_demo_catalog.py --output data/demo_catalog
python -m visual_search_engine.indexer \
  --image-dir data/demo_catalog/images \
  --metadata data/demo_catalog/catalog.csv \
  --output-dir artifacts/index

streamlit run app/streamlit_app.py
```

The first run downloads CLIP model weights from Hugging Face. Use a CUDA-enabled PyTorch install for GPU acceleration.

## Dataset Format

The indexer expects images plus an optional CSV metadata file:

```csv
image_id,image_path,title,category,brand,price,url
img_001,images/red_dress.jpg,Red Dress,dress,Demo,49.99,https://example.com/red-dress
```

`image_path` may be absolute or relative to `--image-dir`.

## CLI Usage

Build an index:

```bash
python -m visual_search_engine.indexer \
  --image-dir /path/to/fashion/images \
  --metadata /path/to/catalog.csv \
  --output-dir artifacts/index \
  --batch-size 64 \
  --device cuda
```

Query an index:

```bash
python -m visual_search_engine.search \
  --query-image /path/to/upload.jpg \
  --index-dir artifacts/index \
  --top-k 8
```

Enable object-level retrieval:

```bash
python -m visual_search_engine.search \
  --query-image /path/to/outfit.jpg \
  --index-dir artifacts/index \
  --detect-objects \
  --top-k 8
```

## Configuration

Copy `.env.example` to `.env` for local overrides.

| Variable | Default | Description |
| --- | --- | --- |
| `VSE_MODEL_NAME` | `openai/clip-vit-base-patch32` | CLIP model from Hugging Face |
| `VSE_INDEX_DIR` | `artifacts/index` | FAISS index directory |
| `VSE_DEVICE` | auto | `cuda`, `mps`, or `cpu` |
| `VSE_DETECTION_MODEL` | `google/owlvit-base-patch32` | Optional zero-shot object detector |

## SageMaker Deployment

The repository includes a SageMaker-compatible inference entrypoint in `sagemaker/inference.py`.

```bash
docker build -t visual-search-engine .
docker run -p 8501:8501 visual-search-engine
```

For managed inference, upload `artifacts/index` to the model artifact bundle and use `sagemaker/inference.py` as the serving module.

## Performance Notes

For a 100K image catalog, use GPU embedding batches during index creation and FAISS inner-product search with normalized vectors. On commodity GPU instances, query latency is typically dominated by CLIP inference; FAISS search itself is usually single-digit milliseconds for 100K vectors.

## Project Structure

```text
app/                         Streamlit UI
visual_search_engine/        Core retrieval package
scripts/                     Demo data and utility scripts
sagemaker/                   SageMaker inference handler
tests/                       Unit tests
.github/workflows/           CI
```

## License

MIT
