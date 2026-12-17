"""A proprietary model behind an OpenAI-compatible proxy, with the interface of ``OllamaModel``.

Used by the detector competition's period builder (``detection/validator/period_generator.py``): the
builder runs on a rented GPU pod, so it never holds an API key. It calls a proxy on ``base_url`` (an
ssh tunnel to the evaluator's host), which adds the key, allows only the models of the period's plan and
books every call in the spend ledger (``humanizer/src/detector_eval/or_proxy.py``).

Sampling is drawn per ``init_model()`` like ``OllamaModel`` (temperature ~ N(1, 0.3) clipped to [0, 2],
greedy 10% of the time, top_p ~ U(0.5, 1)); APIs ignore what they do not support. Unlike ``OllamaModel``
a call does not retry forever: after ``max_attempts`` it raises ``RemoteModelError`` and the builder
moves on (a paid call must never loop).
"""

import random
import time

import numpy as np
import requests

from detection.validator.text_postprocessing import TextCleaner

#: the validator's Ollama prompt ("You're a text completion model, just complete text that user sended you") makes
#: chat-tuned API models finish the sentence and stop (2-12 words in the pilot of 2026-12-16): a text labelled AI
#: with no AI in it. The API models get the length the validator's models produce (num_predict 900 tokens),
#: drawn per text so that the AI part's length is not a constant a detector could learn.
COMPLETION_SYSTEM = (
    "You are a text completion model. Continue the user's text from exactly where it stops, in the same style, "
    "voice and register, as if you were its author. Write about {n} words. Output only the continuation: no title, "
    "no preface, no quotes, no commentary."
)


class RemoteModelError(RuntimeError):
    pass


class RemoteModel:
    def __init__(self, model_name, base_url="http://127.0.0.1:8765", num_predict=3000,
                 in_the_middle_generation=False, extra=None, max_attempts=3, timeout=300, sampling=None):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.num_predict = num_predict
        self.in_the_middle_generation = in_the_middle_generation
        self.extra = dict(extra or {})  # per-model request fields of the plan, e.g. {"reasoning": {...}}
        # per-model limits of the sampling draw: {"top_p": false} (Kimi K3.1 Pro answers 400 to any top_p),
        # {"min_temperature": 0.3} (Mistral Large 4 at temperature 0 loops in its reasoning: empty texts),
        # {"max_temperature": 1.0} (Kimi K3.1 Pro answers 400 above 1)
        self.sampling = dict(sampling or {})
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.params = {}
        self.text_cleaner = TextCleaner()
        self.init_model()

    def init_model(self):
        temperature = float(np.clip(np.random.normal(loc=1, scale=0.3), a_min=0, a_max=2))
        top_p = float(np.random.uniform(low=0.5, high=1))
        if random.random() < 0.1:
            temperature = 0.0
        temperature = max(temperature, float(self.sampling.get("min_temperature", 0.0)))
        temperature = min(temperature, float(self.sampling.get("max_temperature", 2.0)))
        self.params = {"temperature": temperature, "top_p": top_p}
        if self.sampling.get("top_p") is False:
            del self.params["top_p"]

    def _chat(self, messages) -> str:
        body = {"model": self.model_name, "messages": messages, "max_tokens": self.num_predict,
                **self.params, **self.extra}
        last = None
        for attempt in range(self.max_attempts):
            try:
                r = requests.post(f"{self.base_url}/chat", json=body, timeout=self.timeout)
                if r.status_code == 200:
                    text = r.json().get("text")
                    if isinstance(text, str) and text.strip():
                        return text
                    last = "empty completion"
                elif r.status_code in (402, 403):  # out of budget / model not allowed: never retried
                    raise RemoteModelError(f"{self.model_name}: proxy refused ({r.status_code}): {r.text[:200]}")
                else:
                    last = f"http {r.status_code}: {r.text[:200]}"
            except requests.RequestException as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
        raise RemoteModelError(f"{self.model_name}: {last}")

    def __call__(self, prompt: str, text_completion_mode=False) -> str:
        if text_completion_mode:
            n = random.randint(150, 400)
            messages = [{"role": "system", "content": COMPLETION_SYSTEM.format(n=n)}, {"role": "user", "content": prompt}]
        else:
            messages = [{"role": "user", "content": prompt}]
        return self.text_cleaner.clean_text(self._chat(messages))

    def classic_invoke(self, messages: list[dict]) -> str:
        return self._chat(messages)

    def __repr__(self) -> str:
        return f"{self.model_name}"
