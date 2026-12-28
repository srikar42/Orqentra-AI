"""Isolated schema audit with Guardrails AI. No remote re-asking."""

import sys

from guardrails import Guard
from pydantic import BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(min_length=1, max_length=90000)


if __name__ == "__main__":
    output = sys.stdin.buffer.read(500000).decode("utf-8")
    outcome = Guard.for_pydantic(output_class=Answer).parse(output, num_reasks=0)
    if not outcome.validation_passed:
        raise SystemExit(1)
    Answer.model_validate(outcome.validated_output)
