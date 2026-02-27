"""Chat interface for interacting with fine-tuned models."""

import tinker
from rich.console import Console
from rich.prompt import Prompt
from tinker import types

from arcadia.renderer import ArcadiaRenderer

console = Console()


def run_chat(
    checkpoint: str | None,
    base_model: str,
    temperature: float,
    max_tokens: int,
) -> None:
    """Run an interactive chat session."""
    console.print("[bold blue]Connecting to Tinker service...[/]")
    service_client = tinker.ServiceClient()

    if checkpoint:
        console.print(f"[bold blue]Loading checkpoint: {checkpoint}[/]")
        training_client = service_client.create_training_client_from_state(path=checkpoint)
        sampling_client = training_client.save_weights_and_get_sampling_client(
            name="chat-session"
        )
    else:
        console.print(f"[bold blue]Using base model: {base_model}[/]")
        training_client = service_client.create_lora_training_client(
            base_model=base_model,
            rank=32,
        )
        sampling_client = training_client.save_weights_and_get_sampling_client(
            name="chat-session"
        )

    tokenizer = training_client.get_tokenizer()
    renderer = ArcadiaRenderer(tokenizer)

    console.print("\n[bold green]Chat started![/] Type 'clear' to reset, 'quit' to end.\n")

    messages: list[dict] = []

    while True:
        try:
            user_input = Prompt.ask("[bold cyan]You[/]")
        except (KeyboardInterrupt, EOFError):
            break

        if user_input.lower() in ("quit", "exit"):
            break

        if user_input.lower() in ("clear", "/clear"):
            messages.clear()
            console.print("[dim]Chat history cleared.[/]\n")
            continue

        if not user_input.strip():
            continue

        messages.append({"role": "user", "content": user_input})

        # Build prompt for generation
        model_input = renderer.build_generation_prompt(messages)

        # Sample from the model
        result = sampling_client.sample(
            prompt=model_input,
            sampling_params=types.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                stop=renderer.get_stop_sequences(),
            ),
            num_samples=1,
        ).result()

        # Parse the response
        response_text = renderer.parse_response(result.sequences[0].tokens)
        messages.append({"role": "assistant", "content": response_text})

        console.print(f"[bold magenta]Assistant[/]: {response_text}\n")

    console.print("\n[bold blue]Goodbye![/]")
