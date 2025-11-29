import json
import subprocess

class LocalLlama:
    """Calling Local LLaMA models via command line interface."""

    def __init__(self,model = "llama3.1"):
        self.model = model
        print(f"Local LLaMA model '{self.model}' is ready.")

    def generate(self, prompt):
        """Send a prompt to the local LLaMA model and get the generated text.

        This uses the `ollama` CLI present on the system. The method returns
        the model's stdout as a stripped string. If the process fails, the
        stderr will be raised as a RuntimeError.
        """

        results = subprocess.run(
            [
                "ollama",
                "run",
                self.model
            ],
            input=prompt,
            text=True,
            capture_output=True,
        )

        if results.returncode != 0:
            raise RuntimeError(f"Local model returned error: {results.stderr}")

        return results.stdout.strip()

