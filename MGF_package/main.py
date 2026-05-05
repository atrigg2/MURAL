from modules import GRB_name, data_redux, BB_analysis, bkgd_fit, lightcurve_plot, t90_analysis, MGF_temp_test, spectral_fitting

ANALYSES = [
    ("Bayesian Blocks analysis", BB_analysis.run),
    ("Light curve plotting", None),
    ("Duration calculation", None),
    ("MGF temporal test", MGF_temp_test.run),
    ("Spectral fitting", None),
]

def show_analysis_menu():
    print("\nAnalysis options:")
    for i, (label, _) in enumerate(ANALYSES, start=1):
        print(f" {i}. {label}")
    print(" 0. Quit")

def show_spectral_time_menu():
    print('\nSpectral fitting options:')
    print(' 1. Time-integrated spectral fit')
    print(' 2. Time-resolved spectral fit')
    print(' 0. Back to main menu')


def show_time_resolved_interval_menu():
    print('\nTime-resolved interval options:')
    print(' 1. Bayesian Block intervals')
    print(' 2. User-defined intervals')
    print(' 0. Back to spectral fitting menu')


def show_spectral_model_menu():
    print('\nSpectral fitting model options:')
    print(' 1. Best-fit model')
    print(' 2. Power-law')
    print(' 3. Comptonized')
    print(' 4. Band')
    print(' 0. Back')


def show_spectral_stat_menu():
    print('\nSpectral fitting statistic options:')
    print(' 1. cstat')
    print(' 2. pstat')
    print(' 3. pgstat')
    print(' 0. Back')


def show_user_interval_input_menu():
    print('\nUser-defined interval options:')
    print(' 1. Enter a bin size to divide T100')
    print(' 2. Manual bin edges')
    print(' 0. Back to interval menu')


def choose_user_defined_intervals():
    while True:
        show_user_interval_input_menu()
        choice = input('Choose a user-defined interval option: ').strip()

        if choice == '0':
            return None

        elif choice == '1':
            value = input(
                'Enter a bin size in seconds. '
                'T100 will be divided into consecutive intervals of this length, '
                'with any remainder used as the final interval: '
            ).strip()

            try:
                bin_width = float(value)
            except ValueError:
                print('Please enter a valid number.')
                continue

            if bin_width <= 0:
                print('Bin width must be positive.')
                continue

            return {
                'user_interval_mode': 'bin_width',
                'bin_width': bin_width,
            }

        elif choice == '2':
            value = input(
                'Enter comma-separated bin edges in seconds '
                '(example: -0.012, -0.004, 0.004, 0.012): '
            ).strip()

            try:
                edges = [float(x.strip()) for x in value.split(',') if x.strip() != '']
            except ValueError:
                print('Please enter only comma-separated numeric values.')
                continue

            if len(edges) < 2:
                print('You must provide at least two edges.')
                continue

            if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
                print('Bin edges must be strictly increasing.')
                continue

            return {
                'user_interval_mode': 'manual_edges',
                'bin_edges': edges,
            }

        else:
            print('Invalid option.')


def choose_spectral_model():
    while True:
        show_spectral_model_menu()
        choice = input('Choose a spectral model option: ').strip()

        if choice == '0':
            return None
        elif choice == '1':
            return 'best_fit'
        elif choice == '2':
            return 'powerlaw'
        elif choice == '3':
            return 'comptonized'
        elif choice == '4':
            return 'band'
        else:
            print('Invalid option.')


def choose_spectral_statistic():
    while True:
        show_spectral_stat_menu()
        choice = input('Choose a fitting statistic: ').strip()

        if choice == '0':
            return None
        elif choice == '1':
            return 'cstat'
        elif choice == '2':
            return 'pstat'
        elif choice == '3':
            return 'pgstat'
        else:
            print('Invalid option.')


def choose_time_resolved_interval_mode():
    while True:
        show_time_resolved_interval_menu()
        choice = input('Choose a time-resolved interval option: ').strip()

        if choice == '0':
            return None
        elif choice == '1':
            return 'bb_intervals'
        elif choice == '2':
            return 'user_intervals'
        else:
            print('Invalid option.')


def run_spectral_menu(session):
    while True:
        show_spectral_time_menu()
        time_choice = input('Choose a spectral fitting option: ').strip()

        if time_choice == '0':
            return

        elif time_choice == '1':
            mode = 'time_integrated'
            interval_mode = None
            interval_input = None

        elif time_choice == '2':
            mode = 'time_resolved'
            interval_mode = choose_time_resolved_interval_mode()
            if interval_mode is None:
                continue

            interval_input = None
            if interval_mode == 'user_intervals':
                interval_input = choose_user_defined_intervals()
                if interval_input is None:
                    continue

        else:
            print('Invalid option.')
            continue

        model = choose_spectral_model()
        if model is None:
            continue

        statistic = choose_spectral_statistic()
        if statistic is None:
            continue

        if mode == 'time_integrated':
            print('\nRunning time-integrated spectral analysis...')
            session['spectral_result'] = spectral_fitting.run(
                session,
                mode='time_integrated',
                model=model,
                statistic=statistic,
            )
        else:
            print('\nRunning time-resolved spectral analysis...')
            session['spectral_result'] = spectral_fitting.run(
                session,
                mode='time_resolved',
                interval_mode=interval_mode,
                interval_input=interval_input,
                model=model,
                statistic=statistic,
            )
            

def show_lightcurve_menu():
    print('\nLight curve plotting options:')
    print(' 1. Light curve')
    print(' 2. Light curve + background')
    print(' 3. Light curve + background + Bayesian Blocks')
    print(' 0. Back to main menu')

def run_lightcurve_menu(session):
    while True:
        show_lightcurve_menu()
        choice = input('Choose a light curve option: ').strip()

        if choice == '0':
            return
        
        elif choice == '1':
            print('\nPlotting light curve...')
            lightcurve_plot.run(session, mode='without_background')

        elif choice == '2':
            print('\nPlotting light curve with background...')
            lightcurve_plot.run(session, mode='with_background')

        elif choice == '3':
            print('\nPlotting light curve with background and Bayesian Blocks...')
            lightcurve_plot.run(session, mode='with_background_and_bb')

        else:
            print('Invalid option.')


def show_duration_menu():
    print('\nDuration calculation options:')
    print(' 1. T50')
    print(' 2. T90')
    print(' 3. T100')
    print(' 0. Back to main menu')


def run_duration_menu(session):
    while True:
        show_duration_menu()
        choice = input('Choose a duration option: ').strip()

        if choice == '0':
            return
        
        elif choice == '1':
            print('\nCalculating T50...')
            session['duration_result'] = t90_analysis.run(session, mode='t50')

        elif choice == '2':
            print('\nCalculating T90...')
            session['duration_result'] = t90_analysis.run(session, mode='t90')

        elif choice == '3':
            print('\nCalculating T100...')
            session['duration_result'] = t90_analysis.run(session, mode='t100')

        else:
            print('Invalid option.')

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
        'bkgd_fit': None,
        'duration_result': None,
        'mgf_temp_result': None,
        'spectral_result': None,
    }

    print("\nRunning Bayesian Blocks (pipeline step)...")
    session["bb_result"] = BB_analysis.run(session)
    if session["bb_result"] is None:
        print("Stopping (Bayesian Blocks failed).")
        return 1
    
    print("\nRunning background fitting (pipeline step)...")
    session["bkgd_fit"] = bkgd_fit.run(session)
    if session["bkgd_fit"] is None:
        print("Stopping (background fitting failed).")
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
        if not (1 <= idx <= len(ANALYSES)):
            print('Plpease enter a number.')
            continue
        
        label, fn = ANALYSES[idx - 1]
        
        if label == 'Light curve plotting':
            run_lightcurve_menu(session)
            continue

        if label == 'Duration calculation':
            run_duration_menu(session)
            continue

        if label == 'Spectral fitting':
            run_spectral_menu(session)
            continue

        print(f"\nRunning {label}...")
        result = fn(session)

        if fn == BB_analysis.run:
            session["bb_result"] = result
            if result is not None:
                print('Re-running background fitting with updated Bayesian Blocks...')
                session["bkgd_fit"] = bkgd_fit.run(session)
                
        elif fn == MGF_temp_test.run:
            session["mgf_temp_result"] = result

if __name__ == "__main__":
    raise SystemExit(main())