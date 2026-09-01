from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class AnswerGenerator:

    def __init__(
        self,
        model_name="Qwen/Qwen2.5-1.5B-Instruct"
    ):

        print("Loading LLM...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )

        print("LLM Loaded Successfully")

    def build_prompt(
        self,
        query,
        contexts
    ):

        context_text = "\n\n".join(
            [
                context["text"]
                for context in contexts
            ]
        )

        prompt = f"""
You are a financial document assistant.

Answer ONLY from the provided context.

If the answer is not available in the context,
respond with:

"I could not find the answer in the document."

Context:
{context_text}

Question:
{query}

Answer:
"""

        return prompt

    def generate_answer(
        self,
        query,
        contexts
    ):

        prompt = self.build_prompt(
            query,
            contexts
        )

        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            text,
            return_tensors="pt"
        ).to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=250,
            temperature=0.1,
            do_sample=False
        )

        generated_ids = outputs[
            0,
            inputs.input_ids.shape[1]:
        ]

        answer = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )

        return answer.strip()


if __name__ == "__main__":

    generator = AnswerGenerator()