"""Create fictional files for the partner review tutorial. Never submit them."""

import hashlib
import json
from pathlib import Path


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    root = Path("practice")
    root.mkdir(mode=0o700)
    run = root / "submission"
    run.mkdir()
    build = {
        "image_digest": digest(b"practice"),
        "engine_commit": "1" * 40,
        "files": {},
    }
    save(root / "release.json", build)
    save(run / "eval.json", {"example_only": True, "correct": 2, "total": 2})
    points = []
    for concurrency in (1, 2):
        point = run / f"c{concurrency}"
        data = point / "aiperf_artifacts"
        data.mkdir(parents=True)
        recipe = f"example_only: true\nconcurrency: {concurrency}\n".encode()
        (point / "recipe.yaml").write_bytes(recipe)
        points.append(
            {"concurrency": concurrency, "gpus": 1, "recipe_digest": digest(recipe)}
        )
        save(point / "runtime.json", {"build": build, "harness": "1.0.14"})
        (point / "benchmark_command.txt").write_text(
            "Practice only. No benchmark ran.\n"
        )
        (point / "aiperf.log").write_text("Practice only. Two simulated requests.\n")
        fields = {
            "weights": "demo/model@12345678",
            "hardware": "example-gpu",
            "gpus": 1,
            "concurrency": concurrency,
            "harness": "1.0.14",
            "router_dtype": "fp32",
            "image_digest": build["image_digest"],
            "engine_commit": build["engine_commit"],
            "files_digest": digest(b"{}"),
            "recipe_digest": digest(recipe),
        }
        (point / "server.log").write_text(
            "".join(f"INFX_EVIDENCE {key}={value}\n" for key, value in fields.items())
        )
        save(data / "server_metrics_export.json", {"requests": 2})
        save(data / "profile_export_aiperf.json", {"request_count": {"avg": 2}})
        duration = 1000 if concurrency == 1 else 1500
        with (data / "profile_export.jsonl").open("w") as output:
            for i in range(2):
                start = 1_000_000_000 * (1 + i // concurrency)
                record = {
                    "metadata": {
                        "request_start_ns": start,
                        "request_end_ns": start + duration * 1_000_000,
                        "benchmark_phase": "profiling",
                    },
                    "metrics": {
                        "input_sequence_length": {"value": 100},
                        "output_sequence_length": {"value": 50},
                        "request_latency": {"value": duration},
                        "inter_token_latency": {"value": duration / 50},
                    },
                }
                output.write(json.dumps(record) + "\n")
    policy = {
        "source": "practice-only",
        "model": "demo/model",
        "hardware": "example-gpu",
        "build": build,
        "weights": "demo/model@12345678",
        "precision": {"router_dtype": "fp32"},
        "harness": "1.0.14",
        "points": points,
        "speculative": False,
        "error_limit": 0.1,
    }
    save(root / "policy.json", policy)
    print(
        "Created practice/submission with 2 fictional points. Do not submit these files."
    )


if __name__ == "__main__":
    main()
