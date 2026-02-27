from pathlib import Path
from gdt.missions.fermi.gbm.finders import TriggerFinder
from gdt.missions.fermi.gbm.catalogs import TriggerCatalog

NAME = 'grb'

def run():
    user_input = input('Enter GBM Burst ID: ').strip()

    # Validate the input format (e.g., "bnYYMMDDfff")
    if not user_input.isdigit() or len(user_input) != 9:
        print('Error: input must be 9 digits.')
        return None
    
    grb_full_name = f'GRB{user_input}'
    GBM_id = f'bn{user_input}'  
    print(f'GRB full name: {grb_full_name}')

    trigcat = TriggerCatalog()
    try:
        trigger = trigcat.slice('trigger_name', lo=GBM_id, hi=GBM_id)
        detectors = trigger.get_table(columns=['DETECTOR_MASK', ])
        detectors = str(detectors['DETECTOR_MASK'][0])
        print(f'Found trigger: {trigger}')
        trig_finder = TriggerFinder(user_input)
    except Exception as e:
        print(f'Error retrieving trigger: {e}')
        return None
    
    # Create base output directory
    base_dir = Path("OUT_DIR")
    base_dir.mkdir(exist_ok=True)

    # Create GRB-specific directory
    burst_dir = base_dir / grb_full_name / 'data'
    burst_dir.mkdir(exist_ok=True)

    print(f"Using directory: {burst_dir.resolve()}")

    # Logic using dectcor mask to determine which detectors were involved in the GRB analysis
    nai_names = ['n0', 'n1', 'n2', 'n3', 'n4', 'n5', 'n6', 'n7', 'n8', 'n9', 'na', 'nb']

    for i, det_name in enumerate(nai_names):
        if detectors[i] == '1':
            print(f"Detector {det_name} was involved in the GRB analysis.")
            trig_finder.get_tte(burst_dir, det_name)
            trig_finder.get_rsp2(burst_dir, ctime=False, dets=det_name)
    
    bgo_1 = sum(float(x) for x in detectors[0:6])
    bgo_2 = sum(float(x) for x in detectors[6:13])

    trig_finder.get_tte(burst_dir, dets="b0" if bgo_1 >= bgo_2 else "b1")
    trig_finder.get_rsp2(burst_dir, ctime=False, dets="b0" if bgo_1 >= bgo_2 else "b1")

    return burst_dir