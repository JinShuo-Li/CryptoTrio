"""Plan, generate, and inspect a natural cryptography prose pilot."""

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.corpus.generator import (  # noqa: E402
    DEFAULT_BASE_URL, DEFAULT_MODEL, CorpusGenerationError,
)
from app.services.corpus.natural import (  # noqa: E402
    LENGTH_PROFILES, analyze_corpus, create_plan, generate_corpus,
)


def load_api_environment(path: Path) -> None:
    """Load only supported settings as literals, preserving exported values."""
    if not path.is_file():
        return
    supported = {"DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        name, separator, value = line.partition("=")
        if not separator or name.strip() not in supported:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if not os.environ.get(name.strip()):
            os.environ[name.strip()] = value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "generate", "analyze"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "cryptography-pilot")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--count", type=int, default=10, help="Initial plan size, from 1 to 10.")
    parser.add_argument(
        "--length-profile", choices=tuple(LENGTH_PROFILES), default="standard",
        help="Article length profile; each profile must use its own output directory.",
    )
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    try:
        load_api_environment(args.env_file)
        if args.command == "plan" or (args.command == "generate" and not (output / "plan.json").exists()):
            create_plan(output, os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL,
                        os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL,
                        args.count, args.length_profile)
            print("Article catalog: " + str(output / "catalog.md"), flush=True)
        if args.command == "generate":
            api_key = os.environ.get("DEEPSEEK_API_KEY")
            if not api_key:
                raise ValueError("DEEPSEEK_API_KEY is missing; export it or set it in the root .env file. The article plan is saved; no API calls were made.")
            generate_corpus(output, api_key, args.timeout)
        if args.command in ("generate", "analyze"):
            report = analyze_corpus(output)
            print(f"Analyzed {report['documents']} articles; {report['total_characters']} characters.")
            print("Vocabulary report: " + str(output / "vocabulary.md"))
        return 0
    except (OSError, ValueError, KeyError, CorpusGenerationError) as exc:
        print("Error: " + str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Saved articles will be reused on the next generate run.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
