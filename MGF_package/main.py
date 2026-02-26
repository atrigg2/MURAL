import sys
from modules import BB_analysis
from modules import GRB_name

def show_help():
    print('Available commands:')
    for name in commands:
        print(' -', name)

#Dictionary to map command names to their corresponding functions
commands = {
    'bayblocks': BB_analysis.run,
    'grb': GRB_name.run,
    'help': show_help,
}

if len(sys.argv) < 2:
    show_help()
    sys.exit(0)

command = sys.argv[1].lower()

if command in commands:
    commands[command]()
else:
    print('Unknown command.')

