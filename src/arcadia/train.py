"""Training logic for fine-tuning models with Tinker."""

import json

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()


def load_training_data(data_path: str) -> list[dict]:
    """Load training examples from a JSONL file."""
    examples = []
    with open(data_path) as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def run_training(
    data_path: str,
    base_model: str,
    checkpoint_name: str,
    learning_rate: float,
    rank: int,
    epochs: int,
) -> None:
    """Run the fine-tuning process."""
    import tinker
    from tinker import types

    from arcadia.renderer import ArcadiaRenderer

    console.print(f"[bold blue]Loading training data from {data_path}...[/]")
    examples = load_training_data(data_path)
    console.print(f"[green]Loaded {len(examples)} examples[/]")

    console.print(f"[bold blue]Connecting to Tinker service...[/]")
    service_client = tinker.ServiceClient()

    console.print(f"[bold blue]Creating training client for {base_model}...[/]")
    training_client = service_client.create_lora_training_client(
        base_model=base_model,
        rank=rank,
    )

    # Get tokenizer and create renderer
    tokenizer = training_client.get_tokenizer()
    renderer = ArcadiaRenderer(tokenizer)

    # Convert examples to Datum objects
    console.print("[bold blue]Preparing training data...[/]")
    data = []
    for example in examples:
        messages = example["messages"]
        datum = renderer.build_supervised_example(messages)
        data.append(datum)

    # Training loop
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        for epoch in range(epochs):
            task = progress.add_task(f"[cyan]Epoch {epoch + 1}/{epochs}...", total=len(data))

            for i, datum in enumerate(data):
                # Forward-backward pass
                fwd_bwd_future = training_client.forward_backward(
                    [datum],
                    loss_fn="cross_entropy",
                )
                fwd_bwd_result = fwd_bwd_future.result()

                # Optimization step
                optim_future = training_client.optim_step(
                    types.AdamParams(learning_rate=learning_rate)
                )
                optim_future.result()

                progress.advance(task)

                if (i + 1) % 10 == 0:
                    loss = fwd_bwd_result.loss_fn_outputs.get("loss", "N/A")
                    console.print(f"  Step {i + 1}: loss = {loss}")

    # Save checkpoint
    console.print(f"[bold blue]Saving checkpoint as '{checkpoint_name}'...[/]")
    save_result = training_client.save_state(name=checkpoint_name).result()
    checkpoint_path = save_result.path
    console.print(f"[bold green]Training complete![/]")
    console.print(f"[bold green]Checkpoint saved to: {checkpoint_path}[/]")
    console.print(f"\n[dim]To chat with this model:[/]")
    console.print(f"[dim]  arcadia chat --checkpoint {checkpoint_path}[/]")
