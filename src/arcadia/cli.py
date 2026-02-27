"""CLI entry point for Arcadia."""

from dotenv import load_dotenv

load_dotenv()

import typer
from rich.console import Console

app = typer.Typer(
    name="arcadia",
    help="Fine-tune models and chat with them using Tinker.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def train(
    data_path: str = typer.Argument(..., help="Path to training data (JSONL)"),
    base_model: str = typer.Option(
        "Qwen/Qwen3-30B-A3B-Base", "--model", "-m", help="Base model to fine-tune"
    ),
    checkpoint_name: str = typer.Option(
        "arcadia-checkpoint", "--name", "-n", help="Name for the saved checkpoint"
    ),
    learning_rate: float = typer.Option(1e-4, "--lr", help="Learning rate"),
    rank: int = typer.Option(32, "--rank", "-r", help="LoRA rank"),
    epochs: int = typer.Option(1, "--epochs", "-e", help="Number of training epochs"),
):
    """Fine-tune a base model on your data."""
    from arcadia.train import run_training

    run_training(
        data_path=data_path,
        base_model=base_model,
        checkpoint_name=checkpoint_name,
        learning_rate=learning_rate,
        rank=rank,
        epochs=epochs,
    )


@app.command()
def chat(
    checkpoint: str = typer.Option(
        None, "--checkpoint", "-c", help="Checkpoint path to load (tinker://...)"
    ),
    base_model: str = typer.Option(
        "Qwen/Qwen3-30B-A3B-Base", "--model", "-m", help="Base model (if no checkpoint)"
    ),
    temperature: float = typer.Option(0.7, "--temperature", "-t", help="Sampling temperature"),
    max_tokens: int = typer.Option(256, "--max-tokens", help="Max tokens to generate"),
):
    """Chat with a fine-tuned model."""
    from arcadia.chat import run_chat

    run_chat(
        checkpoint=checkpoint,
        base_model=base_model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    app()
