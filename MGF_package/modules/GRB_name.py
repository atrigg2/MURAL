from gdt.missions.fermi.gbm.finders import TriggerFinder
from gdt.missions.fermi.gbm.catalogs import TriggerCatalog

NAME = 'grb'

def run():
    user_input = input('Enter GBM Burst ID: ').strip()

    # Validate the input format (e.g., "bnYYMMDDfff")
    if not user_input.isdigit() or len(user_input) != 9:
        print('Error: input must be 8 digits.')
        return 1
    
    grb_full_name = f'GRB{user_input}'
    GBM_id = f'bn{user_input}'  
    print(f'GRB full name: {grb_full_name}')

    trigcat = TriggerCatalog()
    try:
        trigger = trigcat.slice('trigger_name', lo=GBM_id, hi=GBM_id)
        detectors = trigger.get_table(columns=('trigger_name'))
        print(f'Found trigger: {detectors}')
    except Exception as e:
        print(f'Error retrieving trigger: {e}')
        return 1

    return 0