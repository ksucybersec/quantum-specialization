import sys

from cps_window import launch

if __name__ == "__main__":
    try:
        selection = launch.parse_args(sys.argv[1:])          # before Qt sees any argument
    except launch.LaunchError as e:
        print(f"cps_window: {e}", file=sys.stderr)
        raise SystemExit(2)
    from cps_window.app import main
    raise SystemExit(main([sys.argv[0]], selection=selection))
