# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Arcadia is a CLI tool for fine-tuning and chatting with LLMs using Tinker. It provides LoRA-based fine-tuning on custom datasets and an interactive chat interface.

## Commands

```bash
# Install in development mode
pip install -e ".[dev]"

# Run the CLI
arcadia train data/sample.jsonl --model Qwen/Qwen3-30B-A3B-Base --epochs 1
arcadia chat --checkpoint tinker://checkpoint-name
arcadia chat --model Qwen/Qwen3-30B-A3B-Base  # base model without fine-tuning

# Lint
ruff check src/

# Run tests
pytest
```

## Architecture

### Data Flow

**Training:** JSONL data → `ArcadiaRenderer.build_supervised_example()` → Tinker training client → checkpoint saved

**Chat:** User input → `ArcadiaRenderer.build_generation_prompt()` → Tinker sampling client → `ArcadiaRenderer.parse_response()` → displayed output

### Key Components

- **`cli.py`**: Typer entry point exposing `train` and `chat` commands
- **`train.py`**: Loads JSONL, runs forward-backward passes with loss masking, saves checkpoint
- **`chat.py`**: Interactive REPL that maintains conversation history
- **`renderer.py`**: Handles tokenization and formatting for completions

### Completion Format

The `ArcadiaRenderer` handles raw text completions with no special chat tokens. For training, loss is only applied to the completion portion (assistant messages), not the prompt (user messages).

### Training Data Format

JSONL with message pairs:
```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

### Tinker Integration

All ML operations go through Tinker clients:
- `ServiceClient` → creates training/sampling clients
- `create_lora_training_client()` → for fine-tuning
- `forward_backward()` / `optim_step()` → training loop
- `save_weights_and_get_sampling_client()` → for inference
- `save_state(name)` → saves checkpoint, returns result with `.path` field
- Operations return futures; call `.result()` to block

**Docs:** https://tinker-docs.thinkingmachines.ai/llms-full.txt
