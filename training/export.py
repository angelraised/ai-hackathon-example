"""Export merged Qwen3.5 weights to a single GGUF using the organizer's llama.cpp version."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

LLAMA_TAG = "b13075"
QUANTIZATION = "Q4_K_M"


def export(model: Path, output: Path):
    model, output = model.resolve(), output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((model / "training_manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="gguf-", dir=output.parent) as scratch:
        temporary = Path(scratch)
        llama = temporary / "llama.cpp"
        subprocess.run([
            "git", "clone", "--depth", "1", "--branch", LLAMA_TAG,
            "https://github.com/ggml-org/llama.cpp.git", str(llama),
        ], check=True)
        archive = temporary / "llama.tar.gz"
        urllib.request.urlretrieve(
            f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz",
            archive,
        )
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(temporary)], check=True)
        quantizer = next(temporary.rglob("llama-quantize"))
        env = dict(os.environ, LD_LIBRARY_PATH=f"{quantizer.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}")

        unquantized = temporary / "model-f16.gguf"
        subprocess.run([
            sys.executable, str(llama / "convert_hf_to_gguf.py"), str(model),
            "--outtype", "f16", "--outfile", str(unquantized),
        ], check=True)
        quantized = temporary / "model.gguf"
        subprocess.run([str(quantizer), str(unquantized), str(quantized), QUANTIZATION, "4"], env=env, check=True)
        with quantized.open("rb") as file:
            if file.read(4) != b"GGUF":
                raise ValueError("Quantization did not produce a GGUF file")
            file.seek(0)
            metadata["sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        metadata.update(llama_tag=LLAMA_TAG, quantization=QUANTIZATION, file_size=quantized.stat().st_size)
        shutil.move(quantized, output)

    manifest = output.with_name("training_manifest.json")
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{output}: SHA-256 {metadata['sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    export(arguments.model, arguments.output)
