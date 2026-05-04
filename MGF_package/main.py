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

def show_spectral_model_menu():
    print('\nSpectral fitting model options:')
    print(' 1. Best-fit model')
    print(' 2. Power-law')
    print(' 3. Comptonized')
    print(' 4. Band')
    print(' 0. Back to main menu')


def show_spectral_stat_menu():
    print('\nSpectral fitting statistic options:')
    print(' 1. cstat')
    print(' 2. pstat')
    print(' 3. pgstat')
    print(' 0. Back to model menu')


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


def run_spectral_menu(session):
    while True:
        show_spectral_model_menu()
        choice = input('Choose a spectral fitting option: ').strip()

        if choice == '0':
            return

        elif choice == '1':
            statistic = choose_spectral_statistic()
            if statistic is None:
                continue
            print('\nRunning best-fit spectral model analysis...')
            session['spectral_result'] = spectral_fitting.run(
                session,
                mode='time_integrated',
                model='best_fit',
                statistic=statistic,
            )

        elif choice == '2':
            statistic = choose_spectral_statistic()
            if statistic is None:
                continue
            print('\nRunning power-law spectral analysis...')
            session['spectral_result'] = spectral_fitting.run(
                session,
                mode='time_integrated',
                model='powerlaw',
                statistic=statistic,
            )

        elif choice == '3':
            statistic = choose_spectral_statistic()
            if statistic is None:
                continue
            print('\nRunning comptonized spectral analysis...')
            session['spectral_result'] = spectral_fitting.run(
                session,
                mode='time_integrated',
                model='comptonized',
                statistic=statistic,
            )

        elif choice == '4':
            statistic = choose_spectral_statistic()
            if statistic is None:
                continue
            print('\nRunning Band spectral analysis...')
            session['spectral_result'] = spectral_fitting.run(
                session,
                mode='time_integrated',
                model='band',
                statistic=statistic,
            )

        else:
            print('Invalid option.')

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