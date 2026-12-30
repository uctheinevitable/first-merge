# FirstMerge

FirstMerge helps contributors find code related to a GitHub issue and prepare a tested pull request locally.

## Local code embeddings

The optional dense retrieval experiment uses [Jina AI's Jina Code Embeddings 0.5B](https://huggingface.co/jinaai/jina-code-embeddings-0.5b).
The model weights are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for non-commercial use.
The first run of `python -m backend.index.embeddings` downloads the pinned model to the ignored `weights/` directory.
Use `python -m backend.index.embeddings --offline` to repeat the sample from that cache.
