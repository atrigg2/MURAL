from modules import GRB_name, data_redux, BB_analysis, bkgd_fit

ANALYSES = [
    ("Bayesian Blocks analysis", BB_analysis.run),
    ("Background Fitting Test", bkgd_fit.run),
]

def show_analysis_menu():
    print("\nAnalysis options:")
    for i, (label, _) in enumerate(ANALYSES, start=1):
        print(f" {i}. {label}")
    print(" 0. Quit")

def main():
    burst_dir = GRB_name.run()
    if not burst_dir:
        print("Stopping (could not prepare GRB data).")
        return 1

    prep = data_redux.run(burst_dir)
    if not prep:
        print("Stopping (data reduction failed).")
        return 1
    
    session = {
        'prep': prep,
        'bb_result': None,
    }

    print("\nRunning Bayesian Blocks (pipeline step)...")
    session["bb_result"] = BB_analysis.run(session)
    if session["bb_result"] is None:
        print("Stopping (Bayesian Blocks failed).")
        return 1

    while True:
        show_analysis_menu()
        choice = input("Choose an option: ").strip()

        if choice == "0":
            print("Exiting.")
            return 0

        if not choice.isdigit():
            print("Please enter a number.")
            continue

        idx = int(choice)
        if 1 <= idx <= len(ANALYSES):
            _, fn = ANALYSES[idx - 1]
            result = fn(session)
            if fn == BB_analysis.run:
                session["bb_result"] = result
        else:
            print("Invalid option.")

if __name__ == "__main__":
    raise SystemExit(main())