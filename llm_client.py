"""
Provider adapter — wraps Anthropic (Claude) and Google (Gemini via OpenAI-compat endpoint).

Exposes two interfaces:
  - single_call()   : one-shot structured output (metrics agent, classifier)
  - LoopSession     : multi-turn tool-use loop (scraping agent, market agent)

Usage:
    from llm_client import LLMClient
    client = LLMClient(provider="claude",  api_key="sk-ant-...")
    client = LLMClient(provider="gemini",  api_key="AIza...")
"""

import json
from dataclasses import dataclass, field


# ─────────────────────────────────────────────
# Shared data classes
# ─────────────────────────────────────────────

@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass
class LLMResponse:
    stop_reason: str        # "end_turn" | "tool_use"
    text: str | None
    tool_calls: list[ToolCall]
    usage: Usage


# ─────────────────────────────────────────────
# Format converters
# ─────────────────────────────────────────────

def _to_openai_tools(anthropic_tools: list) -> list:
    """Convert Anthropic tool schema → OpenAI function schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t["input_schema"],
            },
        }
        for t in anthropic_tools
    ]


def _to_openai_tool_choice(tc: dict) -> str | dict:
    if tc.get("type") == "any":
        return "required"
    if tc.get("type") == "tool":
        return {"type": "function", "function": {"name": tc["name"]}}
    return "auto"


def _parse_openai_response(resp) -> LLMResponse:
    msg = resp.choices[0].message
    tcs = []
    if msg.tool_calls:
        for tc in msg.tool_calls:
            try:
                inp = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                inp = {}
            tcs.append(ToolCall(id=tc.id, name=tc.function.name, input=inp))
    return LLMResponse(
        stop_reason="tool_use" if tcs else "end_turn",
        text=msg.content,
        tool_calls=tcs,
        usage=Usage(resp.usage.prompt_tokens, resp.usage.completion_tokens),
    )


# ─────────────────────────────────────────────
# Main client
# ─────────────────────────────────────────────

# Pricing per million tokens (for reference — Gemini free tier costs $0)
_PRICING = {
    "claude": {"input": 3.0,  "output": 15.0},
    "gemini": {"input": 0.10, "output": 0.40},
}

GEMINI_MODELS = {
    "default": "gemini-2.0-flash-lite",
}

CLAUDE_MODELS = {
    "default": "claude-sonnet-4-6",
}


class LLMClient:
    def __init__(self, provider: str, api_key: str, model: str = None):
        self.provider = provider
        self._pricing = _PRICING.get(provider, _PRICING["claude"])

        if provider == "claude":
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
            self.model = model or CLAUDE_MODELS["default"]
        elif provider == "gemini":
            from openai import OpenAI
            self._client = OpenAI(
                api_key=api_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            )
            self.model = model or GEMINI_MODELS["default"]
        else:
            raise ValueError(f"Unknown provider: {provider!r}. Choose 'claude' or 'gemini'.")

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            input_tokens  / 1_000_000 * self._pricing["input"]
            + output_tokens / 1_000_000 * self._pricing["output"],
            4,
        )

    def single_call(
        self,
        system: str,
        messages: list,         # Anthropic-format: [{"role": "user", "content": "..."}]
        tools: list,            # Anthropic tool schema
        tool_choice: dict,      # {"type": "any"} etc.
        max_tokens: int = 2048,
    ) -> LLMResponse:
        if self.provider == "claude":
            return self._claude_single(system, messages, tools, tool_choice, max_tokens)
        return self._gemini_single(system, messages, tools, tool_choice, max_tokens)

    def _claude_single(self, system, messages, tools, tool_choice, max_tokens) -> LLMResponse:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            tools=tools,
            tool_choice=tool_choice,
            messages=messages,
        )
        text = next((b.text for b in resp.content if b.type == "text"), None)
        tcs  = [ToolCall(id=b.id, name=b.name, input=b.input)
                for b in resp.content if b.type == "tool_use"]
        return LLMResponse(
            stop_reason=resp.stop_reason,
            text=text,
            tool_calls=tcs,
            usage=Usage(resp.usage.input_tokens, resp.usage.output_tokens),
        )

    def _gemini_single(self, system, messages, tools, tool_choice, max_tokens) -> LLMResponse:
        oai_msgs = [{"role": "system", "content": system}]
        for m in messages:
            content = m["content"]
            oai_msgs.append({
                "role": m["role"],
                "content": content if isinstance(content, str) else str(content),
            })
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=oai_msgs,
            tools=_to_openai_tools(tools),
            tool_choice=_to_openai_tool_choice(tool_choice),
        )
        return _parse_openai_response(resp)

    def start_loop(self, system: str, initial_message: str, tools: list, max_tokens: int = 1024) -> "LoopSession":
        return LoopSession(self, system, initial_message, tools, max_tokens)


# ─────────────────────────────────────────────
# Loop session (multi-turn tool-use)
# ─────────────────────────────────────────────

class LoopSession:
    """Maintains message history across multiple turns of a tool-use loop."""

    def __init__(self, client: LLMClient, system: str, initial_message: str, tools: list, max_tokens: int):
        self._client    = client
        self._system    = system
        self._tools     = tools
        self._max_tokens = max_tokens
        self.total_input_tokens  = 0
        self.total_output_tokens = 0

        if client.provider == "claude":
            self._messages = [{"role": "user", "content": initial_message}]
        else:
            self._messages = [
                {"role": "system",  "content": system},
                {"role": "user",    "content": initial_message},
            ]

    def next_turn(self) -> LLMResponse:
        if self._client.provider == "claude":
            return self._claude_turn()
        return self._gemini_turn()

    def _claude_turn(self) -> LLMResponse:
        resp = self._client._client.messages.create(
            model=self._client.model,
            max_tokens=self._max_tokens,
            system=self._system,
            tools=self._tools,
            messages=self._messages,
        )
        self.total_input_tokens  += resp.usage.input_tokens
        self.total_output_tokens += resp.usage.output_tokens

        # Append raw assistant turn (Claude needs the original block objects in history)
        self._messages.append({"role": "assistant", "content": resp.content})

        text = next((b.text for b in resp.content if b.type == "text"), None)
        tcs  = [ToolCall(id=b.id, name=b.name, input=b.input)
                for b in resp.content if b.type == "tool_use"]
        return LLMResponse(
            stop_reason=resp.stop_reason,
            text=text,
            tool_calls=tcs,
            usage=Usage(resp.usage.input_tokens, resp.usage.output_tokens),
        )

    def _gemini_turn(self) -> LLMResponse:
        resp = self._client._client.chat.completions.create(
            model=self._client.model,
            max_tokens=self._max_tokens,
            messages=self._messages,
            tools=_to_openai_tools(self._tools),
            tool_choice="auto",
        )
        self.total_input_tokens  += resp.usage.prompt_tokens
        self.total_output_tokens += resp.usage.completion_tokens

        msg = resp.choices[0].message

        # Append assistant turn in OpenAI format
        asst: dict = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            asst["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        self._messages.append(asst)

        return _parse_openai_response(resp)

    def add_tool_results(self, results: list[dict]):
        """
        results: [{"tool_use_id": "...", "content": "..."}]
        Appends tool results to history in the provider's native format.
        """
        if self._client.provider == "claude":
            self._messages.append({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": r["tool_use_id"], "content": r["content"]}
                    for r in results
                ],
            })
        else:
            for r in results:
                self._messages.append({
                    "role": "tool",
                    "tool_call_id": r["tool_use_id"],
                    "content": r["content"],
                })
