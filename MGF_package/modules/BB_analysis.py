from pathlib import Path

def run(prep):
    cfg = prep.config
    print("\nBB_analysis received:")
    print(" burst_dir:", cfg.burst_dir)
    print(" energy NaI:", cfg.nai_emin, "-", cfg.nai_emax)
    print(" energy BGO:", cfg.bgo_emin, "-", cfg.bgo_emax)
    print(" source window:", cfg.src_t0, "to", cfg.src_t1)
    print(" bkg window:", cfg.bkg_t0, "to", cfg.bkg_t1)
    print(" merged_tte type:", type(prep.merged_tte))
    print(" NaI backgrounds:", len(prep.nai_backgrounds))
    print(" BGO background present:", prep.bgo_background is not None)
    return 0