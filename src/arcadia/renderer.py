"""Renderer for Arcadia completions.

Handles tokenization and formatting with special chat tokens.

Format:
    <|user|>
    {message}
    <|end|>
    <|{name}-{role}|>
    {response}
    <|end|>

Default uses <|arcadia-assistant|>, but name and role are configurable.
"""

from typing import Any

import numpy as np
import tinker
from tinker import types

# Special tokens
USER_START = "<|user|>"
ASSISTANT_START = "<|arcadia-assistant|>"
END = "<|end|>"


class ArcadiaRenderer:
    """Renderer for Arcadia chat format.

    Uses special tokens to delimit user/assistant turns.
    Supports different names and roles via configurable tokens.

    Examples:
        ArcadiaRenderer(tok, name="arcadia", role="assistant")  # <|arcadia-assistant|>
        ArcadiaRenderer(tok, name="arcadia", role="agent")      # <|arcadia-agent|>
        ArcadiaRenderer(tok, name="hal", role="assistant")      # <|hal-assistant|>
    """

    def __init__(self, tokenizer: Any, name: str = "arcadia", role: str = "assistant"):
        self.tokenizer = tokenizer
        self.name = name
        self.role = role
        self.assistant_start = f"<|{name}-{role}|>"

    def _format_message(self, role: str, content: str) -> str:
        """Format a single message with special tokens."""
        if role == "user":
            return f"{USER_START}\n{content}\n{END}\n"
        else:
            return f"{self.assistant_start}\n{content}\n{END}\n"

    def build_generation_prompt(self, messages: list[dict]) -> tinker.ModelInput:
        """Build a prompt for generation.

        Formats all messages and ends with assistant token to prompt response.
        """
        prompt_text = ""
        for msg in messages:
            prompt_text += self._format_message(msg["role"], msg["content"])

        # Add assistant start token to prompt generation
        prompt_text += f"{self.assistant_start}\n"

        tokens = self.tokenizer.encode(prompt_text, add_special_tokens=False)

        return tinker.ModelInput(
            chunks=[types.EncodedTextChunk(tokens=tokens)]
        )

    def build_supervised_example(self, messages: list[dict]) -> tinker.Datum:
        """Build a training example with loss weights.

        Loss is only applied to assistant responses, not user messages or special tokens.
        """
        all_tokens = []
        all_weights = []

        for msg in messages:
            formatted = self._format_message(msg["role"], msg["content"])
            msg_tokens = self.tokenizer.encode(formatted, add_special_tokens=False)

            if msg["role"] == "user":
                # No loss on user messages
                all_tokens.extend(msg_tokens)
                all_weights.extend([0.0] * len(msg_tokens))
            else:
                # Loss only on assistant content, not the special tokens
                start_text = f"{self.assistant_start}\n"
                end_text = f"\n{END}\n"

                start_tokens = self.tokenizer.encode(start_text, add_special_tokens=False)
                content_tokens = self.tokenizer.encode(msg["content"], add_special_tokens=False)
                end_tokens = self.tokenizer.encode(end_text, add_special_tokens=False)

                all_tokens.extend(start_tokens)
                all_weights.extend([0.0] * len(start_tokens))

                all_tokens.extend(content_tokens)
                all_weights.extend([1.0] * len(content_tokens))

                all_tokens.extend(end_tokens)
                all_weights.extend([0.0] * len(end_tokens))

        model_input = tinker.ModelInput(
            chunks=[types.EncodedTextChunk(tokens=all_tokens)]
        )

        return tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": all_tokens[1:] + [self.tokenizer.eos_token_id],
                "weights": np.array(all_weights[1:] + [0.0], dtype=np.float32),
            },
        )

    def parse_response(self, tokens: list[int]) -> str:
        """Decode generated tokens and clean up response text."""
        text = self.tokenizer.decode(tokens, skip_special_tokens=False)
        # Remove end token if present
        if END in text:
            text = text.split(END)[0]
        return text.strip()

    def get_stop_sequences(self) -> list[str]:
        """Get stop sequences for generation."""
        return [END]
