"""Optional evaluation of a frozen, reviewable set of example answers."""

import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from services.model import DEFAULT, Model


class Judge(InstructorBaseRagasLLM):
    """RAGAS structured judgments via the selected provider."""

    def __init__(self, api):
        self.api = api
        self.model = api.model

    async def agenerate(self, prompt, response_model, **kwargs):
        return await self.api.ask(
            "Evaluate the supplied example using the rubric.", prompt, response_model
        )

    def generate(self, prompt, response_model, **kwargs):
        return asyncio.run(self.agenerate(prompt, response_model, **kwargs))


class Embeddings(BaseRagasEmbedding):
    async def aembed_text(self, text, **kwargs):
        from mcp_tools.documents import encoder

        return await asyncio.to_thread(lambda: next(encoder().embed([text])).tolist())

    def embed_text(self, text, **kwargs):
        return asyncio.run(self.aembed_text(text, **kwargs))


async def main():
    load_dotenv()
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GOOGLE_API_KEY first.")
    api = Model(key, os.getenv("GEMINI_MODEL") or DEFAULT)
    async with api.client:
        llm = Judge(api)
        embeddings = Embeddings()
        for row in json.loads(Path(__file__).with_name("cases.json").read_text()):
            q, a, r, h = [
                row[k] for k in ("question", "answer", "reference", "contexts")
            ]
            scores = {}
            for metric, args in [
                (Faithfulness(llm=llm), (q, a, h)),
                (AnswerRelevancy(llm=llm, embeddings=embeddings), (q, a)),
                (ContextPrecision(llm=llm), (q, r, h)),
                (ContextRecall(llm=llm), (q, h, r)),
            ]:
                scores[type(metric).__name__] = (await metric.ascore(*args)).value
            print(q, json.dumps(scores))


if __name__ == "__main__":
    asyncio.run(main())
