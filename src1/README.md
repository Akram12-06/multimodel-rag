# src1 package test harness

This folder is an integration test harness for `multimodal_rag` only.

It builds embeddings into a separate vector store:
- `./chroma_db_experiment`

Run build + retrieval:

```bash
python3 -m src1.app --rebuild --skip-audio --max-text 500 --max-image 300 --max-audio 0 "traffic in cities" --show-retrieved
```

When CLAP is cached/available, include audio:

```bash
python3 -m src1.app --rebuild --max-text 500 --max-image 300 --max-audio 300 "traffic in cities" --show-retrieved
```
