"""Entry point for NV1 diagnostics and the communication prototype."""

import sys

from scripts.test_audio import main as audio_diagnostic


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["communicate"]:
        from interface.terminal import main as communicate

        return communicate(args[1:])
    if args in (["-h"], ["--help"]):
        print("For keyboard and webcam controls, run python main.py communicate --help.")
    return audio_diagnostic(args)

if __name__ == "__main__":
    raise SystemExit(main())
