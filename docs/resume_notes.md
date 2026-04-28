# Resume Notes

Use these points to explain the project in interviews:

- CLIP converts uploaded apparel images and catalog products into normalized embedding vectors.
- FAISS stores the vectors and performs inner-product nearest-neighbor search, equivalent to cosine similarity after normalization.
- Object-level retrieval uses OWL-ViT detections to crop entities such as people, shirts, jackets, bags, and shoes before searching.
- Streamlit provides the interactive upload UI, while the same retrieval engine powers CLI and SageMaker inference.
- The system is designed so expensive embedding work happens offline during indexing; online queries only embed the uploaded image and run FAISS search.

Suggested demo flow:

1. Generate demo data with `make demo`.
2. Build the index with `make index`.
3. Launch the app with `make app`.
4. Upload a product image or use text search.
