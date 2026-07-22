# modules/foo.py
NAME = "foo"

def add_args(parser):
    parser.add_argument("--bar", required=True)

def run(args) -> int:
    print(f"foo running with bar={args.bar}")
    return 0