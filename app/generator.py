from __future__ import annotations

from typing import Any, Iterable, List
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class Generator:
    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct",
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
            trust_remote_code=True,
        )

    @staticmethod
    def _format_contexts(contexts: Iterable[Any]) -> tuple[str, List[str]]:
        texts: List[str] = []
        sources: List[str] = []
        for item in contexts:
            if isinstance(item, str):
                texts.append(item)
                sources.append("")
            elif isinstance(item, dict):
                text = str(item.get("text", ""))
                source = str(item.get("source", ""))
                texts.append(text)
                sources.append(source)
            else:
                texts.append(str(item))
                sources.append("")
        combined = "\n\n".join(texts)
        return combined, sources

    def _build_prompt(self, query: str, combined_context: str, sources: List[str]) -> str:
        system = (
            "You are a verified medical assistant. Use ONLY the context provided below. "
            "If unknown, say 'I don't know'."
        )
        sources_hint = "\n".join([s for s in sources if s])
        citation_note = (
            "Cite sources in-line like (Source: Cardiology Book, 2023). "
            "Only use sources present in the context."
        )

        # ✅ Corrected this part — concatenate f-strings to avoid backslash issues
        sources_part = f"Sources:\n{sources_hint}" if sources_hint else ""
        user = (
            f"Context:\n{combined_context}\n\n"
            f"Query: {query}\n\n"
            f"{citation_note}\n"
            f"{sources_part}"
        )

        # Prefer chat template if available
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"[SYSTEM]\n{system}\n[/SYSTEM]\n[USER]\n{user}\n[/USER]\n[ASSISTANT]"
        return prompt

    def generate_answer(self, query: str, contexts: Iterable[Any]) -> str:
        combined_context, sources = self._format_contexts(contexts)
        prompt = self._build_prompt(query, combined_context, sources)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature,
                top_p=self.top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        decoded = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        answer = decoded
        if "[/USER]" in decoded and "[ASSISTANT]" in decoded:
            try:
                answer = decoded.split("[ASSISTANT]", 1)[1].strip()
            except Exception:
                pass

        parts = [p.strip() for p in answer.split("\n") if p.strip()]
        return parts[-1] if parts else answer.strip()


__all__ = ["Generator"]
