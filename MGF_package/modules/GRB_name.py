# import glob
from pathlib import Path
from gdt.missions.fermi.gbm.finders import TriggerFinder
from gdt.missions.fermi.gbm.catalogs import BurstCatalog, TriggerCatalog
from modules import localize_trigger

NAME = 'grb'

def file_exists(burst_dir, det_name=None, file_type="tte"):
    if file_type == "trigdat":
        for f in burst_dir.iterdir():
            name = f.name.lower()
            if "trigdat" in name and name.endswith(".fit"):
                return True
        return False

    det_name = det_name.lower()

    if file_type == "tte":
        # Look for any file that contains "_tte_" and the detector token
        for f in burst_dir.iterdir():
            name = f.name.lower()
            if "_tte_" in name and f"_{det_name}_" in name:
                return True
        return False

    if file_type == "rsp2":
        # Look for any *.rsp2 file that contains the detector token
        for f in burst_dir.iterdir():
            name = f.name.lower()
            if name.endswith(".rsp2") and f"_{det_name}_" in name:
                return True
        return False

    raise ValueError("file_type must be 'tte', 'rsp2', or 'trigdat'")


def run():
    user_input = input('Enter GBM Burst ID: ').strip()

    # Validate the input format (e.g., "bnYYMMDDfff")
    if not user_input.isdigit() or len(user_input) != 9:
        print('Error: input must be 9 digits.')
        return None
    
    grb_full_name = f'GRB{user_input}'
    GBM_id = f'bn{user_input}'  
    print(f'GRB full name: {grb_full_name}')

    trig_finder = None

    in_burst_catalog = False
    detectors = None

    try:
        burstcat = BurstCatalog()
        burst = burstcat.slice('trigger_name', lo=GBM_id, hi=GBM_id)
        burst_table = burst.get_table(columns=['BCAT_DETECTOR_MASK'])

        if len(burst_table) > 0:
            detectors = str(burst_table['BCAT_DETECTOR_MASK'][0])
            in_burst_catalog = True
            print(f'Found GRB in Burst Catalog: {burst}')

    except Exception as e:
        print(f'Burst Catalog lookup failed or event was not found there: {e}')

    if not in_burst_catalog:
        try:
            trigcat = TriggerCatalog()
            trigger = trigcat.slice('trigger_name', lo=GBM_id, hi=GBM_id)
            trigger_table = trigger.get_table(columns=['TRIGGER_NAME'])

            if len(trigger_table) == 0:
                print(f'Error: {GBM_id} was not found in the GBM Trigger Catalog.')
                return None

            print(f'Found non-GRB or non-burst-catalog trigger in Trigger Catalog: {trigger}')
            print('This event will require TRIGDAT localization before detector selection.')

        except Exception as e:
            print(f'Error retrieving trigger from Trigger Catalog: {e}')
            return None
        
    try:
        trig_finder = TriggerFinder(user_input)
    except Exception as e:
        print(f'Error accessing HEASARC trigger data directory for {GBM_id}: {e}')
        return None
    
    # Create base output directory
    base_dir = Path("OUT_DIR")
    base_dir.mkdir(exist_ok=True)

    # Create GRB-specific directory
    burst_dir = base_dir / grb_full_name / 'data'
    burst_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using directory: {burst_dir.resolve()}")

    if not file_exists(burst_dir, file_type="trigdat"):
        print("Downloading TRIGDAT file...")
        trig_finder.get_trigdat(burst_dir)
    else:
        print("TRIGDAT file already exists. Skipping.")

    if not in_burst_catalog:
        print('\nThis trigger is not in the GBM Burst Catalog.')
        print('Running TRIGDAT localization with Bayesian Blocks-derived intervals...')

        loc_result = localize_trigger.run(
            trigger_directory=burst_dir,
            trigger_number=user_input,
            source_intervals=None,
            background_intervals=None,
            timescale=0.064,
            poly_order=1,
            channels_selection='standard',
        )

        print('\nPreliminary localization complete.')
        selected_detectors = loc_result['selected_detectors']['all_selected']

        print('\nDownloading TTE/RSP2 files for localized detector selection...')

        for det_name in selected_detectors:
            print(f"Detector {det_name} selected from localization.")

            if not file_exists(burst_dir, det_name, "tte"):
                trig_finder.get_tte(burst_dir, dets=det_name)
            else:
                print(f"TTE for {det_name} already exists. Skipping.")

            if not file_exists(burst_dir, det_name, "rsp2"):
                trig_finder.get_rsp2(burst_dir, ctime=False, dets=det_name)
            else:
                print(f"RSP2 for {det_name} already exists. Skipping.")

        return burst_dir

    # Logic using dectcor mask to determine which detectors were involved in the GRB analysis
    nai_names = ['n0', 'n1', 'n2', 'n3', 'n4', 'n5', 'n6', 'n7', 'n8', 'n9', 'na', 'nb']

    for i, det_name in enumerate(nai_names):
        if detectors[i] == '1':
            print(f"Detector {det_name} was involved in the GRB analysis.")
            if not file_exists(burst_dir, det_name, "tte"):
                trig_finder.get_tte(burst_dir, dets=det_name)
            else:
                print(f"TTE for {det_name} already exists. Skipping.")

            if not file_exists(burst_dir, det_name, "rsp2"):
                trig_finder.get_rsp2(burst_dir, ctime=False, dets=det_name)
            else:
                print(f"RSP2 for {det_name} already exists. Skipping.")
    
    bgo_1 = sum(float(x) for x in detectors[0:6])
    bgo_2 = sum(float(x) for x in detectors[6:13])

    bgo_det = "b0" if bgo_1 >= bgo_2 else "b1"

    print(f"Selected BGO detector: {bgo_det}")

    if not file_exists(burst_dir, bgo_det, "tte"):
        trig_finder.get_tte(burst_dir, dets=bgo_det)
    else:
        print(f"TTE for {bgo_det} already exists. Skipping.")

    if not file_exists(burst_dir, bgo_det, "rsp2"):
        trig_finder.get_rsp2(burst_dir, ctime=False, dets=bgo_det)
    else:
        print(f"RSP2 for {bgo_det} already exists. Skipping.")

    return burst_dir