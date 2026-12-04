"""Configure command for SimpleTuner CLI."""

from pathlib import Path


def cmd_configure(args) -> int:
    """Run the interactive configuration wizard."""
    try:
        from simpletuner.configure import run_configurator

        output_file = args.output_file
        if output_file is None and Path("config.json").is_file():
            output_file = "config.json"
        return run_configurator(output_file)
    except KeyboardInterrupt:
        print("\nConfiguration cancelled by user.")
        return 130
    except Exception as exc:
        print(f"Error running configuration wizard: {exc}")
        return 1
