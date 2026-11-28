"""Entry point for NV1 diagnostics and the communication prototype."""

import sys

from scripts.test_audio import main as audio_diagnostic


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["communicate"]:
        from interface.terminal import main as communicate

        return communicate(args[1:])
    if args[:1] == ["profile"]:
        from interface.profile_cli import main as profile

        return profile(args[1:])
    if args[:1] == ["dashboard"]:
        from interface.dashboard import main as dashboard

        return dashboard(args[1:])
    if args in (["-h"], ["--help"]):
        print("For keyboard and webcam controls, run python main.py communicate --help.")
        print("For local personalization, run python main.py profile --help.")
        print("For the desktop dashboard, run python main.py dashboard --help.")
    return audio_diagnostic(args)

if __name__ == "__main__":
    raise SystemExit(main())
