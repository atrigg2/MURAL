from modules import GRB_name, data_redux, BB_analysis, bkgd_fit, lightcurve_plot, t90_analysis, MGF_temp_test, spectral_fitting
from pathlib import Path

import argparse
import pandas as pd

try:
    from modules.batch_manifest import load_burst_manifest
except ImportError:
    from batch_manifest import load_burst_manifest

ANALYSES = [
    ("Bayesian Blocks analysis", BB_analysis.run),
    ("Light curve plotting", None),
    ("Duration calculation", None),
    ("MGF temporal test", MGF_temp_test.run),
    ("Spectral fitting", None),
]

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fermi GBM burst analysis pipeline"
    )

    parser.add_argument(
        "-f",
        "--file",
        dest="manifest_file",
        default=None,
        help="CSV file containing a batch list of bursts to analyze.",
    )

    return parser.parse_args()

def show_analysis_menu():
    print("\nAnalysis options:")
    for i, (label, _) in enumerate(ANALYSES, start=1):
        print(f" {i}. {label}")
    print(" 0. Quit")

def show_batch_analysis_menu():
    print("\nBatch analysis options:")
    print(" 1. Duration calculation")
    print(" 2. MGF temporal test")
    print(" 3. Time-integrated spectral fitting")
    print(" 4. Time-resolved spectral fitting")
    print(" 5. Light curve plotting")
    print(" 0. Done selecting analyses")


def choose_batch_analyses():
    selected = []

    while True:
        if selected:
            print("\nCurrently selected batch analyses:")
            for analysis in selected:
                print(f" - {analysis}")

        show_batch_analysis_menu()
        choice = input("Choose a batch analysis option: ").strip()

        if choice == "0":
            break

        elif choice == "1":
            if "duration" not in selected:
                selected.append("duration")

        elif choice == "2":
            if "mgf_temp" not in selected:
                selected.append("mgf_temp")

        elif choice == "3":
            if "spectral_time_integrated" not in selected:
                selected.append("spectral_time_integrated")

        elif choice == "4":
            if "spectral_time_resolved" not in selected:
                selected.append("spectral_time_resolved")

        elif choice == "5":
            if "lightcurve" not in selected:
                selected.append("lightcurve")

        else:
            print("Invalid option.")

    return selected    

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


def choose_batch_lightcurve_modes():
    selected = []

    while True:
        print("\nBatch light curve options:")
        print(" 1. Light curve")
        print(" 2. Light curve + background")
        print(" 3. Light curve + background + Bayesian Blocks")
        print(" 4. All light curve plots")
        print(" 0. Done selecting light curve options")

        if selected:
            print("Currently selected light curve modes:")
            for mode in selected:
                print(f" - {mode}")

        choice = input("Choose a light curve option: ").strip()

        if choice == "0":
            break

        elif choice == "1":
            if "without_background" not in selected:
                selected.append("without_background")

        elif choice == "2":
            if "with_background" not in selected:
                selected.append("with_background")

        elif choice == "3":
            if "with_background_and_bb" not in selected:
                selected.append("with_background_and_bb")

        elif choice == "4":
            selected = [
                "without_background",
                "with_background",
                "with_background_and_bb",
            ]
            break

        else:
            print("Invalid option.")

    return selected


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

def choose_batch_duration_modes():
    selected = []

    while True:
        print("\nBatch duration options:")
        print(" 1. T50")
        print(" 2. T90")
        print(" 3. T100")
        print(" 4. All durations")
        print(" 0. Done selecting duration options")

        if selected:
            print("Currently selected duration modes:")
            for mode in selected:
                print(f" - {mode}")

        choice = input("Choose a duration option: ").strip()

        if choice == "0":
            break

        elif choice == "1":
            if "t50" not in selected:
                selected.append("t50")

        elif choice == "2":
            if "t90" not in selected:
                selected.append("t90")

        elif choice == "3":
            if "t100" not in selected:
                selected.append("t100")

        elif choice == "4":
            selected = ["t50", "t90", "t100"]
            break

        else:
            print("Invalid option.")

    return selected        

def _safe_column_name(value):
    value = str(value).strip().lower()
    value = value.replace(" ", "_")
    value = value.replace("-", "_")
    value = value.replace("/", "_")
    value = value.replace("(", "")
    value = value.replace(")", "")
    return value


def _add_spectral_result_to_batch_row(batch_row, prefix, spectral_result):
    if spectral_result is None:
        return

    batch_row[f"{prefix}_model"] = spectral_result.model_name
    batch_row[f"{prefix}_statistic"] = spectral_result.statistic_name

    if spectral_result.fitter is not None:
        batch_row[f"{prefix}_fit_statistic"] = spectral_result.fitter.statistic
        batch_row[f"{prefix}_dof"] = spectral_result.fitter.dof

    parameters = getattr(spectral_result, "parameters", None)

    if parameters is not None:
        for parameter in parameters:
            name = _safe_column_name(parameter.get("name", "unknown"))

            batch_row[f"{prefix}_{name}_value"] = parameter.get("value")
            batch_row[f"{prefix}_{name}_err_minus"] = parameter.get("err_minus")
            batch_row[f"{prefix}_{name}_err_plus"] = parameter.get("err_plus")
            batch_row[f"{prefix}_{name}_confidence_level"] = parameter.get("confidence_level")

    fluence = getattr(spectral_result, "fluence", None)

    if fluence is not None:
        for key, value in fluence.items():
            column = f"{prefix}_{_safe_column_name(key)}"

            if isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    batch_row[f"{column}_{i}"] = item
            else:
                batch_row[column] = value    


def _batch_burst_dir_from_trigger(trigger_name):
    trigger_text = str(trigger_name).strip()

    if trigger_text.upper().startswith("GRB"):
        trigger_text = trigger_text[3:]

    return Path("OUT_DIR") / f"GRB{trigger_text}" / "data"


def _preprocess_config_to_yaml_section(cfg):
    return {
        "nai": {"emin": cfg.nai_emin, "emax": cfg.nai_emax},
        "bgo": {"emin": cfg.bgo_emin, "emax": cfg.bgo_emax},
        "source_window": {"start": cfg.src_t0, "stop": cfg.src_t1},
        "background_window": {"start": cfg.bkg_t0, "stop": cfg.bkg_t1},
    }


def _save_batch_preprocess_defaults(trigger_name, cfg):
    burst_dir = _batch_burst_dir_from_trigger(trigger_name)

    defaults = data_redux.load_burst_defaults(burst_dir)

    if defaults is None:
        defaults = {}

    defaults["preprocess"] = _preprocess_config_to_yaml_section(cfg)

    data_redux.save_burst_defaults(burst_dir, defaults)

    print(
        "Saved batch preprocess defaults: "
        f"{data_redux.burst_defaults_config_path(burst_dir)}"
    )


def run_batch_pipeline(manifest, selected_analyses, batch_options, batch_preprocess_config=None):
    print("\nPreparing batch pipeline...")
    print(f"Number of bursts: {len(manifest)}")

    batch_rows = []    

    for row_index, row in manifest.iterrows():
        trigger_name = row["trigger_name"]

        batch_row = {
            "trigger_name": trigger_name,
        }

        if "ra" in manifest.columns:
            batch_row["input_ra"] = row["ra"]

        if "dec" in manifest.columns:
            batch_row["input_dec"] = row["dec"]        

        print("\nBatch burst:")
        print(f" row_index: {row_index}")
        print(f" trigger_name: {trigger_name}")

        if "ra" in manifest.columns and "dec" in manifest.columns:
            print(f" input_ra: {row['ra']}")
            print(f" input_dec: {row['dec']}")

        print(" requested analyses:")
        for analysis in selected_analyses:
            print(f"  - {analysis}")

        print(" requested options:")
        for key, value in batch_options.items():
            print(f"  - {key}: {value}")

        if batch_preprocess_config is not None:
            _save_batch_preprocess_defaults(
                trigger_name,
                batch_preprocess_config,
            )

        burst_dir = GRB_name.run_for_trigger(trigger_name)

        print(f" prepared_burst_dir: {burst_dir}")

        if not burst_dir:
            print(" Could not prepare burst data; skipping this burst.")
            continue

        prep = data_redux.run(burst_dir)
        if not prep:
            print(" Data reduction failed; skipping this burst.")
            continue

        session = {
            "prep": prep,
            "bb_result": None,
            "bkgd_fit": None,
            "duration_result": None,
            "mgf_temp_result": None,
            "spectral_result": None,
        }

        print("\nRunning Bayesian Blocks (batch pipeline step)...")
        session["bb_result"] = BB_analysis.run(session)
        if session["bb_result"] is None:
            print(" Bayesian Blocks failed; skipping this burst.")
            continue

        print("\nRunning background fitting (batch pipeline step)...")
        session["bkgd_fit"] = bkgd_fit.run(session)
        if session["bkgd_fit"] is None:
            print(" Background fitting failed; skipping this burst.")
            continue

        print(" Batch setup complete for this burst.")    

        if "duration" in selected_analyses:
            for duration_mode in batch_options.get("duration_modes", []):
                print(f"\nRunning batch duration calculation: {duration_mode}")
                session["duration_result"] = t90_analysis.run(
                    session,
                    mode=duration_mode,
                )

                duration_result = session["duration_result"]

                if duration_result is not None:
                    prefix = duration_result.mode
                    batch_row[f"{prefix}_duration"] = duration_result.duration
                    batch_row[f"{prefix}_duration_err"] = duration_result.duration_err
                    batch_row[f"{prefix}_t_lo"] = duration_result.t_lo
                    batch_row[f"{prefix}_t_hi"] = duration_result.t_hi

       
        if "mgf_temp" in selected_analyses:
            print("\nRunning batch MGF temporal test...")
            session["mgf_temp_result"] = MGF_temp_test.run(session)

            mgf_result = session["mgf_temp_result"]

            if mgf_result is not None:
                for key, value in vars(mgf_result).items():
                    if isinstance(value, (str, int, float, bool)):
                        batch_row[f"mgf_{key}"] = value


        if "spectral_time_integrated" in selected_analyses:
            spectral_options = batch_options["spectral_time_integrated"]

            print("\nRunning batch time-integrated spectral fitting...")
            session["spectral_result"] = spectral_fitting.run(
                session,
                mode="time_integrated",
                model=spectral_options["model"],
                statistic=spectral_options["statistic"],
            )

            spectral_result = session["spectral_result"]

            if spectral_result is not None:
                _add_spectral_result_to_batch_row(
                    batch_row,
                    "time_integrated",
                    spectral_result,
                )

        if "spectral_time_resolved" in selected_analyses:
            spectral_options = batch_options["spectral_time_resolved"]

            print("\nRunning batch time-resolved spectral fitting...")
            session["spectral_result"] = spectral_fitting.run(
                session,
                mode="time_resolved",
                interval_mode=spectral_options["interval_mode"],
                interval_input=spectral_options["interval_input"],
                model=spectral_options["model"],
                statistic=spectral_options["statistic"],
            )

            spectral_result = session["spectral_result"]

            if spectral_result is not None:
                batch_row["time_resolved_model"] = spectral_options["model"]
                batch_row["time_resolved_statistic"] = spectral_options["statistic"]
                batch_row["time_resolved_interval_mode"] = spectral_options["interval_mode"]
                batch_row["time_resolved_completed"] = True                

        if "lightcurve" in selected_analyses:
            for lightcurve_mode in batch_options.get("lightcurve_modes", []):
                print(f"\nRunning batch light curve plot: {lightcurve_mode}")
                lightcurve_plot.run(
                    session,
                    mode=lightcurve_mode,
                )

                batch_row[f"lightcurve_{lightcurve_mode}_created"] = True                

        batch_rows.append(batch_row)           
        
    results = pd.DataFrame(batch_rows)

    print("\nBatch results:")
    print(results)

    output_dir = Path("OUT_DIR") / "batch_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "batch_results.csv"
    results.to_csv(output_file, index=False)

    print(f"\nSaved batch results: {output_file}")                     

def main():
    args = parse_args()

    if args.manifest_file is not None:
        manifest = load_burst_manifest(args.manifest_file)

        print("Loaded batch burst manifest:")
        print(manifest)
        print(manifest.dtypes)

        first_trigger_name = manifest.iloc[0]["trigger_name"]
        first_burst_dir = _batch_burst_dir_from_trigger(first_trigger_name)

        print("\nBatch preprocess inputs")
        print(
            "These values will be applied to every burst in this batch "
            "before file download."
        )

        batch_preprocess_config = data_redux.configure_preprocess_defaults(
            first_burst_dir
        )

        if batch_preprocess_config is None:
            print("Batch preprocess configuration failed. Exiting.")
            return 1

        selected_analyses = choose_batch_analyses()

        if not selected_analyses:
            print("No batch analyses selected. Exiting.")
            return 0

        print("Selected batch analyses:")
        for analysis in selected_analyses:
            print(f" - {analysis}")

        batch_options = {}

        if "duration" in selected_analyses:
            duration_modes = choose_batch_duration_modes()

            if not duration_modes:
                print("Duration was selected, but no duration modes were chosen.")
                return 0

            batch_options["duration_modes"] = duration_modes

        if "spectral_time_integrated" in selected_analyses:
            print("\nChoose batch time-integrated spectral model:")
            spectral_model = choose_spectral_model()

            if spectral_model is None:
                print("Time-integrated spectral fitting was selected, but no model was chosen.")
                return 0

            print("\nChoose batch time-integrated spectral statistic:")
            spectral_statistic = choose_spectral_statistic()

            if spectral_statistic is None:
                print("Time-integrated spectral fitting was selected, but no statistic was chosen.")
                return 0

            batch_options["spectral_time_integrated"] = {
                "model": spectral_model,
                "statistic": spectral_statistic,
            }

        if "spectral_time_resolved" in selected_analyses:
            print("\nChoose batch time-resolved interval mode:")
            interval_mode = choose_time_resolved_interval_mode()

            if interval_mode is None:
                print("Time-resolved spectral fitting was selected, but no interval mode was chosen.")
                return 0

            interval_input = None

            if interval_mode == "user_intervals":
                interval_input = choose_user_defined_intervals()

                if interval_input is None:
                    print("Time-resolved spectral fitting was selected, but no user intervals were chosen.")
                    return 0

            print("\nChoose batch time-resolved spectral model:")
            spectral_model = choose_spectral_model()

            if spectral_model is None:
                print("Time-resolved spectral fitting was selected, but no model was chosen.")
                return 0

            print("\nChoose batch time-resolved spectral statistic:")
            spectral_statistic = choose_spectral_statistic()

            if spectral_statistic is None:
                print("Time-resolved spectral fitting was selected, but no statistic was chosen.")
                return 0

            batch_options["spectral_time_resolved"] = {
                "interval_mode": interval_mode,
                "interval_input": interval_input,
                "model": spectral_model,
                "statistic": spectral_statistic,
            }            

        if "lightcurve" in selected_analyses:
            lightcurve_modes = choose_batch_lightcurve_modes()

            if not lightcurve_modes:
                print("Light curve plotting was selected, but no light curve modes were chosen.")
                return 0

            batch_options["lightcurve_modes"] = lightcurve_modes            

        print("Selected batch options:")
        for key, value in batch_options.items():
            print(f" - {key}: {value}")

        run_batch_pipeline(
            manifest,
            selected_analyses,
            batch_options,
            batch_preprocess_config=batch_preprocess_config,
        )

        return 0
    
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