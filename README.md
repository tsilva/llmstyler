<p align="center">
  <img src="https://raw.githubusercontent.com/tsilva/llmstyler/main/logo.png" alt="llmstyler logo" width="412" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🧵 Change how your LLM talks 🧵</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/llmstyler/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/llmstyler/ci.yml?branch=main&amp;label=CI" alt="CI workflow status on main" /></a>
  <a href="https://github.com/tsilva/llmstyler/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/Python-%E2%89%A53.11-blue" alt="Python 3.11 or newer" /></a>
  <a href="https://github.com/tsilva/llmstyler/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license" /></a>
</p>

llmstyler turns a voice guide and sample conversations into a fine-tuning dataset. Preview the instructions locally before using AgentBridge to rewrite assistant responses or generating a Runbook configuration for Unsloth QLoRA.

## Quickstart

From the checkout root, use Python 3.11 or newer and uv.

```bash
uv sync --config-file uv.toml --frozen --all-extras
uv run --frozen llmstyler preview --style styles/warm-direct.yaml --compile-only
```

The preview prints the compiled conversation without calling a model. Edit an example in `styles/warm-direct.yaml` and rerun the preview to see what changed.

See the [workflow guide](https://github.com/tsilva/llmstyler/blob/main/docs/guide.md)
for live previews, AgentBridge configuration, dataset generation and training configuration. Remote training is paused.
The [Studio experiment](https://github.com/tsilva/llmstyler/blob/main/docs/studio-experiment.md)
documents the optional Unsloth Studio path.

## License

[MIT License](https://github.com/tsilva/llmstyler/blob/main/LICENSE).
