class DenseGenerator:

    def __init__(
        self,
        model_name="" #input the model name/
    ):

        self.model_name = model_name

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype="auto"
        )

        self.generator = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            return_full_text=False
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 100
    ) -> str:

        result = self.generator(
            prompt,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.1
        )

        return result[0]["generated_text"]
