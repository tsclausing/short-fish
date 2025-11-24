# Short Fish

A just-for-fun example of LLMs playing a simplified version of the card game [Go Fish](https://en.wikipedia.org/wiki/Go_Fish).

**Why?** To play with features of [Pydantic](https://pydantic.dev/), [Pydantic AI](https://ai.pydantic.dev/), [Pydantic Graph](https://ai.pydantic.dev/graph/), and [Pydantic Logfire](https://pydantic.dev/logfire), to present at [AI Tinkerers](https://post-training.aitinkerers.org/p/community-spotlights-issue-9).

## Dependencies

- [uv](https://docs.astral.sh/uv/)
- [Marimo](https://marimo.io/)
- [LM Studio](https://lmstudio.ai/)
- Python 3.14

### Open Telemetry

Recommend running [SigNoz locally in Docker](https://signoz.io/docs/install/docker/#install-signoz-using-docker-compose).

## Setup

Create a `.env` file in the project root by copying from `.env.sample` and replacing the values with your own, or leaving them as-is if developing locally with LM Studio.

Clone this repository, install dependencies, and run the Marimo notebook.

```
cd short-fish

uv sync
uv run marimo edit src/play.py
```

## Configure models

In the notebook, configure your models under the heading "We need: Models!"

The project was [demonstrated at AI Tinkerers](https://youtu.be/ly3lANZQFEw?t=189) with the following models running locally in LM Studio:

- mistralai/magistral-small-2509
- openai/gpt-oss-20b

Make sure your LM Studio server is running with these models loaded if you plan to do the same.
