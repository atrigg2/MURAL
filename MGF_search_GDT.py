import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy
from astropy.stats import bayesian_blocks
from astropy.visualization import hist
from gdt.missions.fermi.gbm.tte import GbmTte as TTE
from gdt.core.binning.unbinned import bin_by_time
from gdt.core.plot.lightcurve import Lightcurve
# from gbm.data.primitives import EventList, TimeBins
from gdt.core.background.fitter import BackgroundFitter
from gdt.core.background.binned import Polynomial
from gdt.core.background.primitives import TimeEnergyBins#, BackgroundRates
import glob
import os
from datetime import datetime
from gdt.core.data_primitives import Ebounds


def _sum(arr):
    sum = 0
    for i in arr:
        sum = sum + i

    return(sum)

def sum_time(bkgds):
    """Sum multiple BackgroundRates together if they have the same time 
    range.  Example use would be summing two backgrounds from two detectors.
    
    Args:
        bkgds (list of :class:`BackgroundRates`):
            A list containing the BackgroundRates to be summed
    
    Returns:
        (:class:`BackgroundRates`)
    """
    rates = np.zeros_like(bkgds[0].rates)
    rates_var = np.zeros_like(bkgds[0].rates)
    for bkgd in bkgds:
        assert bkgd.num_times == bkgds[0].num_times, \
            "The backgrounds must all have the same support"
        rates += np.array(bkgd.rates)
        rates_var += bkgd.rate_uncertainty ** 2
    
    ebounds = Ebounds.from_bounds(bkgds[0].emin, bkgds[0].emax)
    for bkgd in bkgds[1:]:
        eb = Ebounds.from_bounds(bkgd.emin, bkgd.emax)
        ebounds = Ebounds.merge(ebounds, eb)

    # averaged exposure, sampling times
    exposure = np.mean([bkgd.exposure for bkgd in bkgds], axis=0)
    tstart = np.mean([bkgd.tstart for bkgd in bkgds], axis=0)
    tstop = np.mean([bkgd.tstop for bkgd in bkgds], axis=0)
    emin = ebounds.low_edges()
    emax = ebounds.high_edges()
    sum_bkgd = BackgroundRates(rates, np.sqrt(rates_var), tstart, tstop, emin, emax,
                    exposure=exposure)
    return sum_bkgd

class BackgroundRates(TimeEnergyBins):
    """Class containing the background rate data.

    Parameters:
        rates (np.array): The array of background rates in each bin
        rate_uncertainty (np.array): The array of background rate uncertainties 
                                     in each bin
        tstart (np.array): The low-value edges of the time bins
        tstop (np.array): The high-value edges of the time bins
        emin (np.array): The low-value edges of the energy bins
        emax (np.array): The high-value edges of the energy bins
        exposure (np.array, optional): The exposure of each bin    
    """
    def __init__(self, rates, rate_uncertainty, tstart, tstop, emin, emax,
                 exposure=None):
        print(np.shape(rates))
        # try:
        #     iter(rates)
        #     rates = np.asarray(rates)
        # except:
        #     raise TypeError('rates must be an iterable')
        # if rates.ndim != 2:
        #     raise TypeError('rates must be a 2-dimensional array')

        # try:
        #     iter(rate_uncertainty)
        #     rate_uncertainty = np.asarray(rate_uncertainty)
        # except:
        #     raise TypeError('rate_uncertainty must be an iterable')
        # if rate_uncertainty.ndim != 2:
        #     raise TypeError('rate_uncertainty must be a 2-dimensional array')
        # if rate_uncertainty.shape != rates.shape:
        #     raise TypeError('rate_uncertainty must be the same shape as rates')
        
        if exposure is None:
            exposure = np.zeros_like(tstart)
        else:
            exposure = np.asarray(exposure)
        print(np.shape(tstart), np.shape(tstop), np.shape(exposure), np.shape(emin))
        counts = np.squeeze(rates * exposure[:, np.newaxis])
        if counts.ndim == 1:
            counts = counts.reshape(tstart.size, emin.size)
        print(np.shape(counts))
        super().__init__(counts, tstart, tstop, exposure, emin, emax)
        self._count_uncertainty = np.squeeze(rate_uncertainty * exposure[:, np.newaxis])
        self._rates = rates.squeeze()
        self._rate_uncertainty = rate_uncertainty.squeeze()


# get current date and time
current_datetime = datetime.now().strftime("%Y-%m-%d_%H")
current_date = datetime.now().strftime("%Y-%m-%d")
str_current_datetime = str(current_datetime)  
str_current_date = str(current_date)  

#variables
#bin_rate = 0.002			#value to control binning of data for lightcurve
time_hi = 2.0				#upper limit for lightcurve time slices
time_lo = -2.0				#lower limit for lightcurve time slices
bkgd_time_hi = 15.0         #upper limit for background time slices
bkgd_time_lo = -15.0        #lower limit for background time slices
E_n_hi = 500				#upper limit for energy slices of NaI detectors
E_n_lo = 10  				#lower limit for energy slices of NaI detectors
E_b_hi = E_n_hi				#upper limit for energy slices of BGO detectors
E_b_lo = E_n_lo				#lower limit for energy slices of BGO detectors
xres_min = -0.1                         #lower offset for x axis of graphs
xres_max = 0.5                          #upper offset for x axis of graphs
erange_nai = (E_n_lo, E_n_hi)           #energy range for NaI detector
erange_bgo = (E_b_lo, E_b_hi)           #energy range for BGO detector
max_width = 0.02                        #max time width for largest BB bin
sig_SNR = 3.5                           #SNR threshold to determine if bin value is significant
nearest_sig_bin = 0.02                  #max time separation between first sig bin and max bin
out_array = []                          #empty array to hold event names to write to file

#read in target list and assign arrays  
path = '/mnt/c/Users/unhol/OneDrive - Louisiana State University/Documents/Research/MGFs/'
index_list = np.loadtxt(path+'MGF_target_list_4.dat', dtype=str)
targ = index_list[:,0]
t90_array = index_list[:,3]
t90_start_array = index_list[:,4]
t90_err_array = index_list[:,5]

# a_file = open('candidate_list.txt', 'a')
# a_file.write('trigger_name')
# a_file.write('   ')
# a_file.write('trigger_time')
# a_file.write('\n')
# a_file.close()

dictionary = {'trigger_name': [], 't_50': [], 't90_start':[], 't_90': [], 't_90_err':[], 'trigger_time': []}
df = pd.DataFrame(dictionary)

#loop through all values on target list and determine what detector data is available for a given event
for i in range(len(targ)):
    parent_dir =  targ[i]                        #holds event name desigantion 
    t90 = float(t90_array[i])                   #t90 value
    t90_start = float(t90_start_array[i])       #t90 start time
    t90_err = float(t90_err_array[i])           #t90 error
    merge = []                                  #empty array to merge detector data
    bkgd_list = []                              #empty array to hold/manipulate background data
    tot_bkgd = []                               #empty array for summing NaI/BGO background data
    t_centers = []
    xres_lo = xres_min+t90_start-t90_err        #lower value for histogram x-axis resolution
    xres_hi = xres_max+t90_start+t90            #upper value for histogram x-axis resolution
    print(parent_dir)
    #elif test to determine binning based on t90 value
    if t90 <= 0.1:
        bin_rate = 0.002
    elif t90 > 0.1 and t90 <= 1.0:
        bin_rate = 0.010
    else:
        bin_rate = 0.050
    	
    #find all detector files in event folder
    n_detect = glob.glob(path + parent_dir + '/*tte_n*.fit')
    b_detect = glob.glob(path + parent_dir + '/*tte_b*.fit')
    
    #loop to read in available detector file, apply time/energy slices 
    for j in range(len(n_detect)):
        tte_n = dict()
        bkgd = dict()
        tte_n = TTE.open(n_detect[j-1])
        bkgd = tte_n.slice_time([bkgd_time_lo, bkgd_time_hi])
        tte_n = tte_n.slice_time([time_lo, time_hi])
        tte_n = tte_n.slice_energy((E_n_lo, E_n_hi))
        
        #test to merge time/energy sliced NaI and background data files
        if j == 0:
            n0 = bkgd
            tte_0 = tte_n
            bkgd_list.append(n0)
            merge.append(tte_0)
        elif j ==1:
            n1 = bkgd
            tte_1 = tte_n
            bkgd_list.append(n1)
            merge.append(tte_1)
        elif j == 2:
            n2 = bkgd
            tte_2 = tte_n
            bkgd_list.append(n2)
            merge.append(tte_2)
        elif j == 3:
            n3 = bkgd
            tte_3 = tte_n
            bkgd_list.append(n3)
            merge.append(tte_3)
        elif j == 4:
            n4 = bkgd
            tte_4 = tte_n
            bkgd_list.append(n4)
            merge.append(tte_4)
        elif j == 5:
            n5 = bkgd
            tte_5 = tte_n
            bkgd_list.append(n5)
            merge.append(tte_5)
        elif j == 6:
            n6 = bkgd
            tte_6 = tte_n
            bkgd_list.append(n6)
            merge.append(tte_6)
        elif j == 7:
            n7 = bkgd
            tte_7 = tte_n
            bkgd_list.append(n7)
            merge.append(tte_7)
        elif j == 8:
            n8 = bkgd
            tte_8 = tte_n
            bkgd_list.append(n8)
            merge.append(tte_8)
        elif j == 9:
            n9 = bkgd
            tte_9 = tte_n
            bkgd_list.append(n9)
            merge.append(tte_9)
        elif j == 10:
            n10 = bkgd
            tte_10 = tte_n
            bkgd_list.append(n10)
            merge.append(tte_10)
        elif j == 11:
            n11 = bkgd
            tte_11 = tte_n
            bkgd_list.append(n11)
            merge.append(tte_11)
    
    #test if and BGO data files exist in folder, apply time/energy slices, and merge with NaI data   
    tte_b = TTE.open(b_detect[0])
    b = tte_b.slice_time([bkgd_time_lo, bkgd_time_hi])
    tte_b = tte_b.slice_time([time_lo, time_hi])
    tte_b = tte_b.slice_energy((E_b_lo, E_b_hi))
    merge.append(tte_b)
    tte_merge = TTE.merge(merge, force_unique=True)
    
        
    #assign time values, apply BB and determine time of largest bin OLD!
    t = tte_merge.data.times
    # counts, bins = astropy.stats.histogram(t, bins='blocks')
    # rates = counts/(bins[1:]-bins[:-1])/(1.0-2.6E-6*counts)
    # maxBB = np.amax(rates)
    # result = np.where(rates == maxBB)

    #assign time values, apply BB and determine time of largest bin NEW!!!!!
    bb_phaii = tte_merge.to_phaii(bin_by_time, 0.001, time_ref=0.0)
    edges = bayesian_blocks(t, fitness='events', p0=0.01)
    for edge in edges:
        int = round(edge, 4)
    phaii_rates = []
    bb_counts = []
    for j in range(len(edges)-1):
        lc_hist = bb_phaii.to_lightcurve(time_range=(edges[j], edges[j+1]))
        sum_cnts = _sum(lc_hist.counts)
        sum_exps = _sum(lc_hist.exposure)
        phaii_rates.append(sum_cnts/sum_exps)
        bb_counts.append(sum_cnts)
    maxBB = np.amax(phaii_rates)
    result = np.where(phaii_rates == maxBB)
        
   
    
    #test to filter out events based on time width of largest BB bin
    if edges[result[0]+1]-edges[result[0]] < max_width:

        #find center time value for each BB bin, initialize empty arrays for background center tims and SNR
        t_centers = (np.abs(edges[1:])-np.abs(edges[:-1]))/2
        bkgd_centers = []
        SNR = []
        
        #merge background and create new time binned Cspec file to plot lightcurve and background
        bkgd_merge = TTE.merge(bkgd_list, force_unique=True)

        phaii = tte_merge.to_phaii(bin_by_time, bin_rate, time_ref=0.0)
        bkgd_phaii = bkgd_merge.to_phaii(bin_by_time, bin_rate, time_ref=0.0)
        b_bkgd_phaii = b.to_phaii(bin_by_time, bin_rate, time_ref=0.0)        
  
        # initialize the fitters and add to collection, making sure the collection knows which background
        # goes with which detector
        src_range = [(bkgd_phaii.data.tstart[0]+0.1, t90_start-0.5), (t90+1.0, bkgd_phaii.data.tstop[-1]-0.1)]
        backfitter_n = BackgroundFitter.from_phaii(bkgd_phaii, Polynomial, time_ranges=src_range)
        backfitter_b = BackgroundFitter.from_phaii(b_bkgd_phaii, Polynomial, time_ranges=src_range)

        # do the fit
        backfitter_n.fit(order=1)
        backfitter_b.fit(order=1)
        bkgd_n = backfitter_n.interpolate_bins(bkgd_phaii.data.tstart, bkgd_phaii.data.tstop)
        bkgd_b = backfitter_b.interpolate_bins(bkgd_phaii.data.tstart, bkgd_phaii.data.tstop)

        # the lightcurves
        data_lcs = phaii.to_lightcurve()

        # the energy-integrated background
        bkgd_n = bkgd_n.integrate_energy(*erange_nai)
        bkgd_b = bkgd_b.integrate_energy(*erange_bgo)

        #sum backgrounds for NaI and BGO detectors        
        lc_bkgd = sum_time([bkgd_n, bkgd_b])

        #iterate through central BB time values to find closest corresponding background time bin
        for t_center in t_centers:
            bkgd_center = lc_bkgd.closest_time_edge(t_center, which='low')
            bkgd_result = np.where(lc_bkgd.tstart == bkgd_center)
            bkgd_center = bkgd_result[0][0]
            bkgd_centers.append(bkgd_center)

        #calculate SNR and find first significant BB bin
        SNR = (bb_counts-lc_bkgd.rates[bkgd_centers]*2*np.abs(t_centers))/np.sqrt(lc_bkgd.rates[bkgd_centers]*2*np.abs(t_centers))
        sig_bin = next(x for x, val in enumerate(SNR) if val > sig_SNR)
        
        #determine if first sig bin is beyond set time threshold
        if np.abs(edges[result]-edges[sig_bin]) < nearest_sig_bin:

            new_row = {'trigger_name': parent_dir, 't_50': index_list[i,1], 't_90_start': index_list[i,3], 't_90': index_list[i,2],
                       't_90_err': index_list[i,5], 'trigger_time': index_list[i,6]}
            df = df.append(new_row, ignore_index=True)
            
            # a_file = open('candidate_list.txt', 'a')
            # a_file.write(parent_dir)
            # a_file.write('   ')
            # a_file.write(index_list[i,6])
            # a_file.write(' ')
            # a_file.write(str(tte_merge.trigtime))
            # a_file.write('\n')
            # a_file.close()
            
            odir = 'OUT_DIR/Lightcurves/'
            if not os.path.exists(odir):
                os.makedirs(odir)

            #Plot the lightcurves with the selections and background fitand overlay Baesian Blocks
            lcplots = Lightcurve(data=data_lcs, background=lc_bkgd)
    
            plt.hist(edges[:-1], edges, weights=phaii_rates, zorder=1005, histtype='step', color='#d55e00', linewidth=2, linestyle='solid')
            # plt.hist(bins[:-1], bins, weights=rates, zorder=10, histtype='step', color='orange')
            plt.axvspan(t90_start, t90, color='blue', alpha=0.3)
            #plt.axvspan(t90_start-t90_err, t90_start, color='green', alpha=0.3)
            plt.xlim(xres_lo, xres_hi)
            plt.title(targ[i])
            plt.savefig('OUT_DIR/Lightcurves/filtered_selections_graphs_20ms/%s.png' % parent_dir)
            plt.close()
        with open(path + 'OUT_DIR/{}/candidate_list_{}.txt' .format(str_current_date, str_current_datetime),
                  'a') as MGF_list:
            df_string = df.to_string(index=False)
            MGF_list.write(df_string)

