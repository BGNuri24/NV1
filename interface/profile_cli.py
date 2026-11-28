"""Manage the local NV1 profile without starting the microphone or using the network."""

import argparse
import sys

from personalization.profile import ProfileError, ProfileStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="main.py profile", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create an inactive JSON profile.")
    commands.add_parser("show", help="Print the local profile.")
    commands.add_parser("validate", help="Check the profile after editing its JSON.")
    enable = commands.add_parser("enable", help="Authorize use of the profile and choose permissions.")
    enable.add_argument("--learn", action="store_true", help="Save confirmed and delivered text pairs locally.")
    enable.add_argument("--share-context", action="store_true", help="Allow relevant profile text in cloud reconstruction.")
    commands.add_parser("disable", help="Turn off profile use and revoke learning and sharing.")
    delete = commands.add_parser("delete", help="Remove the local profile.")
    delete.add_argument("--yes", action="store_true", required=True, help="Confirm removal of the profile file.")
    args = parser.parse_args(argv)
    store = ProfileStore()
    try:
        if args.command == "init":
            store.initialize()
            print(f"Created inactive profile at {store.path}")
        elif args.command == "enable":
            store.authorize(True, learn=args.learn, share=args.share_context)
            print("Profile enabled for communication runs started with --personalize.")
        elif args.command == "disable":
            store.authorize(False)
            print("Profile disabled.")
        elif args.command == "delete":
            store.delete()
            print("Local profile removed.")
        else:
            profile = store.read(detailed=True)
            if profile is None:
                raise ProfileError("No local profile. Run profile init to create one.")
            print(profile.model_dump_json(indent=2) if args.command == "show" else "Profile is valid.")
    except ProfileError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0
