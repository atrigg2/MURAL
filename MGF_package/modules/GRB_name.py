NAME = 'grb'

def run():
    user_input = input('Enter GBM Burst ID: ').strip()

    # Validate the input format (e.g., "bnYYMMDDfff")
    if not user_input.isdigit() or len(user_input) != 8:
        print('Error: input must be 8 digits.')
        return 1
    
    grb_full_name = f'GRB{user_input}'
    print(f'GRB full name: {grb_full_name}')

    return 0