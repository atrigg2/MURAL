
import warnings
from astropy.cosmology import Planck18 as cosmo, z_at_value
import numpy as np
# import astropy.units as u
from astropy.cosmology import Planck18 as cosmo, z_at_value
import numpy as np
import astropy.units as u
from astropy.io import fits
import matplotlib.pyplot as plt
from scipy import stats, integrate
from scipy.odr import *
from scipy.optimize import curve_fit
# import os


def change_fluence_mult(E_1, f_1, E_2, f2):
    k = np.trapz(E_2*f2, E_2) / np.trapz(E_1*f_1, E_1)
    return k


def Liso_from_P(P, z, E_det, f1, E_bolo, f2):
    k = np.trapz(E_bolo*f2/(1+z), E_bolo/(1+z)) / np.trapz(E_det*f1, E_det)
    d_l = cosmo.luminosity_distance(z).value * 3.086*pow(10, 24)  # Mpc to cm
    Liso = 4*np.pi*k*pow(d_l, 2)*P
    return Liso


def pl_2(p, x):
    return p[0]*x**p[1]


def power_law(x, a, b):
    return a*np.power(x/1000, b)

# def Liso_from_P_dL(P, d, E_det, f1, E_bolo, f2):
#     k = np.trapz(E_bolo*f2, E_bolo/(1+z)) / np.trapz(E_det*f1, E_det)
#     d_l = cosmo.luminosity_distance(z).value * 3.086*pow(10,24) #Mpc to cm
#     Liso = 4*np.pi*k*pow(d_l,2)*P
#     return Liso


def P_from_Liso(Liso, z, E_det, f1, E_bolo, f2):
    k = np.trapz(E_bolo*f2/(1+z), E_bolo/(1+z)) / np.trapz(E_det*f1, E_det)
    d_l = cosmo.luminosity_distance(z).value * 3.086*pow(10, 24)  # Mpc to cm
    P = Liso / (4*np.pi*k*pow(d_l, 2))
    return P


def Eiso_from_S(S, z, E_det, f1, E_bolo, f2):
    k = np.trapz(E_bolo*f2/(1+z), E_bolo/(1+z)) / np.trapz(E_det*f1, E_det)
    d_l = cosmo.luminosity_distance(z).value * 3.086*pow(10, 24)  # Mpc to cm
    Eiso = 4*np.pi*k*pow(d_l, 2)*S / (1+z)
    return Eiso


def pwrl(index, E):
    return pow(E/100, index)


def comp(index, Epeak, E):
    return pow(E/100, index)*np.exp(-(index+2)*E/Epeak)


def band(alpha, Epeak, beta, E):
    w1 = np.where(E < (alpha-beta)*Epeak/(2+alpha))
    w2 = np.where(E >= (alpha-beta)*Epeak/(2+alpha))

    fband = np.zeros(len(E))
    fband[w1] = pow(E[w1]/100, alpha)*np.exp(-(alpha+2)*E[w1]/Epeak)
    fband[w2] = pow(E[w2]/100, beta)*np.exp(beta-alpha) * \
        pow((alpha-beta)*Epeak/(100*(alpha+2)), (alpha-beta))
    return fband


def blackbody(kT, E):
    val = 8.0525*pow(E, 2)/(pow(kT, 4)*(np.exp(E/kT)-1))
    return val


def ENFlux_from_PHFlux(phflux, f, E):
    numerator = np.trapz(f*E, E)
    denominator = np.trapz(f, E)
    enflux = phflux*numerator/denominator
    return enflux * 1.60218e-9


def PHFlux_from_ENFlux(enflux, f, E):
    numerator = np.trapz(f, E)
    denominator = np.trapz(f*E, E)
    phflux = enflux*numerator/denominator
    return phflux / 1.60218e-9


def k_correction_factor(E1_OBS, E2_OBS, E1_REST, E2_REST, REDSHIFT, alpha, beta, Epeak, NINT=1000, BAND=True):
    energy_range_obs = 10**np.linspace(np.log10(E1_OBS),
                                       np.log10(E2_OBS), NINT)
    energy_range_rest = 10**np.linspace(
        np.log10(E1_REST / (1. + REDSHIFT)), np.log10(E2_REST / (1. + REDSHIFT)), NINT)

    if beta != 0. and BAND:

        nominator = band(alpha, Epeak, beta, energy_range_rest)
        denominator = band(alpha, Epeak, beta, energy_range_obs)
        # nominator        = [gamma_band(x, Epeak, alpha, beta) for x in energy_range_rest]
        # denominator      = [gamma_band(x, Epeak, alpha, beta) for x in energy_range_obs]

    elif beta != 0. and not BAND:
        nominator = sbpl(alpha, Epeak, beta, energy_range_rest)
        denominator = sbpl(alpha, Epeak, beta, energy_range_obs)

    elif beta == 0. and alpha != 0.:
        nominator = comp(alpha, Epeak, energy_range_rest)
        denominator = comp(alpha, Epeak, energy_range_obs)
        # nominator        = [gamma_cpl(x, EPEAK, ALPHA) for x in energy_range_rest]
        # denominator      = [gamma_cpl(x, EPEAK, ALPHA) for x in energy_range_obs]

    else:
        print(alpha, '\t', beta, '\t', band)
        nominator = 0.
        denominator = 1.

    return integrate.simps(nominator * energy_range_rest, energy_range_rest) / \
        integrate.simps(denominator * energy_range_obs,  energy_range_obs)


def p_correction_factor(E1_OBS, E2_OBS, E1_REST, E2_REST, REDSHIFT, alpha, beta, Epeak, NINT=1000, BAND=True):
    energy_range_obs = 10**np.linspace(np.log10(E1_OBS),
                                       np.log10(E2_OBS), NINT)
    energy_range_rest = 10**np.linspace(
        np.log10(E1_REST / (1. + REDSHIFT)), np.log10(E2_REST / (1. + REDSHIFT)), NINT)

    if beta != 0. and BAND:

        nominator = band(alpha, Epeak, beta, energy_range_rest)
        denominator = band(alpha, Epeak, beta, energy_range_obs)
        # nominator        = [gamma_band(x, Epeak, alpha, beta) for x in energy_range_rest]
        # denominator      = [gamma_band(x, Epeak, alpha, beta) for x in energy_range_obs]

    elif beta != 0. and not BAND:
        nominator = sbpl(alpha, Epeak, beta, energy_range_rest)
        denominator = sbpl(alpha, Epeak, beta, energy_range_obs)

    elif beta == 0. and alpha != 0.:
        nominator = comp(alpha, Epeak, energy_range_rest)
        denominator = comp(alpha, Epeak, energy_range_obs)
        # nominator        = [gamma_cpl(x, EPEAK, ALPHA) for x in energy_range_rest]
        # denominator      = [gamma_cpl(x, EPEAK, ALPHA) for x in energy_range_obs]

    else:
        nominator = 0.
        denominator = 1.

    return integrate.simps(nominator, energy_range_rest) / \
        integrate.simps(denominator,  energy_range_obs)


def get_scales(e_l, e_h, z, a, b, e, temp_bright, bright, bandflag, NMC, photonflag=False, b_el=None, b_eh=None):

    if b_el is None and b_eh is None:
        b_el = 8
        b_eh = 10000
    if photonflag == False:
        # kcf_base_to_high = np.array([k_correction_factor(10, 1000, e_l2, e_h2, z[x], \
        #                         a[x], b[x], e[x], BAND=bandflag) for x in range(NMC)])
        # # if e_l==10 and e_h==
        kcf_10_1000_50_300 = np.array([k_correction_factor(b_el, b_eh, e_l, e_h, z[x],
                                                           a[x], b[x], e[x], BAND=bandflag) for x in range(NMC)])
        # kcf_10_1000_50_300 = kcf_base_to_high / kcf_base_to_low
        # kcf_10_1000_50_300 = kcf_10_1000_50_300[~np.isnan(kcf_10_1000_50_300)]
        # tc_10_1000_50_300 = temp_ergfluence * kcf_10_1000_50_300 / fluence_ergflnc
        tc_10_1000_50_300 = temp_bright * kcf_10_1000_50_300 / bright
        # kcf_10_1000_50_300 = kcf_10_1000_50_300[~np.isnan(kcf_10_1000_50_300)]
        tc_10_1000_50_300 = tc_10_1000_50_300[~np.isnan(tc_10_1000_50_300)]
        # kcf_10_1000_50_300 = kcf_10_1000_50_300[e<e_l]

    else:
        pcf_10_1000_50_300 = np.array([p_correction_factor(b_el, b_eh, e_l, e_h, z[x],
                                                           a[x], b[x], e[x], BAND=bandflag) for x in range(NMC)])
        # tc_10_1000_50_300 = temp_phtfluence * pcf_10_1000_50_300 / fluence_phtflnc
        # temp_bright= temp_bright[~np.isnan(pcf_10_1000_50_300)]
        tc_10_1000_50_300 = temp_bright * pcf_10_1000_50_300 / bright
        # pcf_10_1000_50_300 = pcf_10_1000_50_300[~np.isnan(pcf_10_1000_50_300)]
        # pcf_10_1000_50_300 = pcf_10_1000_50_300[~np.isnan(pcf_10_1000_50_300)]
        tc_10_1000_50_300 = tc_10_1000_50_300[~np.isnan(tc_10_1000_50_300)]

    # a = np.percentile(tc_10_1000_50_300, 50)
    # print(a)
    return np.array([np.percentile(tc_10_1000_50_300, 50),
                     -(np.percentile(tc_10_1000_50_300, 50) -
                       np.percentile(tc_10_1000_50_300, 50-68.2/2.)),
                     np.percentile(tc_10_1000_50_300, 50+68.2/2.) - np.percentile(tc_10_1000_50_300, 50)])


def sample_param(parameter, error_neg, error_pos, NMC):
    draw = np.random.uniform(size=NMC)
    if error_neg != 0 and error_pos != 0:
        return np.where(draw < 0.5, stats.norm.ppf(draw, parameter, error_neg),
                        stats.norm.ppf(draw, parameter, error_pos))
    else:
        return parameter + np.zeros(NMC)


NMC = 1000
fluxflag = False
BBflag = False
ODRflag = True

E_det = np.logspace(1, 3, 10000)
E_trig = np.logspace(np.log10(50), np.log10(300), 10000)
E_bolo = np.logspace(0, 4, 10000)

################# 180112815 #################

# dirname='/Users/orobert2/GRBs-BA/MGF_Candidates/bn180128215/'

# alpha=0.0
filename = 'glg_scat_all1_180128_05z_v03.fit'

# alpha=calculated value
# filename='glg_scat_all0_180128_05z_584-616-8ms-Compt.fit'
# [-0.04, 0.0, 0.04, 0.08, 0.12]
time = [-0.016, -0.008, 0.0, 0.008, 0.016, 0.024, 0.032]
f1 = filename
hdulist = fits.open(f1)
fit = hdulist['fit params'].data
t = (time[0]+time[6])/2  # (fit['timebin'][:,0]+fit['timebin'][:,1])/2
te = (-fit['timebin'][:, 0]+fit['timebin'][:, 1])/2
# [764.1, 331.3, 186.6, 153.7]  # fit['param1'][:,0]
Ep = [724.2, 834, 560.6, 440.1, 279.6, 56.24]
# [148, 83.7, 112, 84]  # fit['param1'][:,1]
Epe = [178, 195, 207, 209, 194, 41.3]
A = fit['param0'][:, 0]
Ae = fit['param0'][:, 1]
alpha = fit['param2'][:, 0]
alphae = fit['param2'][:, 1]
# [13., 3.1, 0.528, 0.462]  # fit['NRGFLUX'][:,0] #energy fluence
Flux = [28.7e-6, 37.7e-6, 9.57e-6, 6.36e-6, 2.15e-6, 0.308e-6]
# [2.9, 0.85, 0.31, 0.24]  # fit['NRGFLUX'][:,1] #energy fluence
Fluxe = [8.0e-6, 10.0e-6, 4.1e-6, 3.4e-6, 1.6e-6, 0.23e-6]
PhFlux1 = fit['PHTFLUX'][:, 0]  # energy fluence
PhFluxe1 = fit['PHTFLUX'][:, 1]  # energy fluence

################# 200415A #################

# dirname2='/Users/orobert2/GRBs-BA/MGF_Candidates/bn180128215/'
filename2 = 'glg_scat_all_bn200415367_Comp_8ms.fit'
f2 = filename2
hdulist2 = fits.open(f2)
fit2 = hdulist2['fit params'].data
t2 = (fit2['timebin'][:, 0]+fit2['timebin'][:, 1])/2
te2 = (-fit2['timebin'][:, 0]+fit2['timebin'][:, 1])/2
Ep2 = fit2['param1'][:, 0]
Epe2 = fit2['param1'][:, 1]
A2 = fit2['param0'][:, 0]
Ae2 = fit2['param0'][:, 1]
alpha2 = fit2['param2'][:, 0]
alphae2 = fit2['param2'][:, 1]
Flux2 = fit2['NRGFLUX'][:, 0]  # energy fluence
Fluxe2 = fit2['NRGFLUX'][:, 1]  # energy fluence
PhFlux12 = fit2['PHTFLUX'][:, 0]  # energy fluence
PhFluxe12 = fit2['PHTFLUX'][:, 1]  # energy fluence

################# 150101B #################

# dirname3='/Users/orobert2/GRBs-BA/MGF_Candidates/bn150101641/'

# alpha=0.0
filename3 = 'glg_scat_all_bn150101641_v03.fit'

# alpha=calculated value
# filename3 = 'glg_scat_all_bn150101641_v00_8ms_comp.fit'
time3 = [-0.016, -0.008, 0.000, 0.008, 0.016,
         0.024, 0.032, 0.040, 0.048, 0.056, 0.064]
f3 = filename3
hdulist3 = fits.open(f3)
fit3 = hdulist3['fit params'].data
t3 = (time3[0]+time3[10])/2  # (fit3['timebin'][:, 0]+fit3['timebin'][:, 1])/2
te3 = (-fit3['timebin'][:, 0]+fit3['timebin'][:, 1])/2
Ep3 = [804.2, 128.9, 43.11, 19.77, 6.226, 29.93, 18.59,
       42.81, 23.97, 9.49]  # fit3['param1'][:, 0]
Epe3 = [212, 16.3, 9.96, 12.1, 2.64, 11.3, 11.6,
        12.6, 8.55, 2.7]  # fit3['param1'][:, 1]
A3 = fit3['param0'][:, 0]
Ae3 = fit3['param0'][:, 1]
alpha3 = fit3['param2'][:, 0]
alphae3 = fit3['param2'][:, 1]
Flux3 = [1.33E-05, 3.99E-06, 8.25E-07, 2.41E-07, 3.02E-07, 3.95E-07, 2.50E-07,
         5.36E-07, 3.78E-07, 5.32E-07]  # fit3['NRGFLUX'][:, 0]  # energy fluence
Fluxe3 = [4.10E-06, 5.40E-07, 1.80E-07, 1.10E-07, 1.30E-07, 1.30E-07, 1.10E-07,
          1.60E-07, 1.20E-07, 1.40E-07]  # fit3['NRGFLUX'][:, 1]  # energy fluence
PhFlux13 = fit3['PHTFLUX'][:, 0]  # energy fluence
PhFluxe13 = fit3['PHTFLUX'][:, 1]  # energy fluence
# entries in fit_array are for each fit
# Epeak, alpha, erg flux, erg flux error, tstart (ms), tstop (ms)


warnings.filterwarnings("ignore")


ms = (t*1000)-592
mse = (te*1000)

# ms4 = (t4*1000)-592
# mse4 = (te4*1000)

ms2 = (t2*1000)
mse2 = (te2*1000)

ms3 = (t3*1000)+8
mse3 = (te3*1000)


# entries in fit_array are for each fit
# Epeak, alpha, erg flux, erg flux error, tstart (ms), tstop (ms)

print('\t\t')
fit_arrays = [[245.1,  49.5, 5.671, 4.89, 17.1, 4.6, -12, -10],
              [561.7, 137, 0.7068, 0.558, 64.5, 9.5, -10, -7],
              [398.8, 120, 8.229, 13.2, 10.3, 4.1, -7, -3],
              [485.6, 146, 0.732, 0.784, 45.7, 10., -3, -1],
              [186, 20.4,  4.851, 2.26, 3.67, 0.66, -1, 18],
              [118.4, 28.8,  1.559, 1.73, 0.397, 0.011, 18, 143]]  # ,              [280, 50,  0.9, 0.6, 2.3, 0.4, 0, 155]]


print('GRB180128A')

if fluxflag:
    print('Flux \t\t\t Fluence')
    Flux_array_1801 = []
    Flux_err_array_1801 = []
    Flux_array_2004 = []
    Flux_err_array_2004 = []
    Flux_array_1501 = []
    Flux_err_array_1501 = []

else:
    print('Liso \t\t\t Eiso')
    Liso_array_1801 = []
    Liso_err_array_1801 = []
    Liso_array_2004 = []
    Liso_err_array_2004 = []
    Liso_array_1501 = []
    Liso_err_array_1501 = []


z = 0.0008345173015289576  # calculated from d_L = 3.7 Mpc

# for f in range(0, 4):
# fa = fit_arrays[f]
if BBflag:
    Ep = []
    Epe = []
    for fa in fit_arrays:
        epeak = fa[0]
        epeak_err = fa[1]
        alpha = fa[2]
        alpha_err = fa[3]
        flux = fa[4]*1E-6
        flux_err = fa[5]*1E-6
        tstart = fa[6]
        tstop = fa[7]
        dur = (tstop-tstart)/1000.
        fluence = dur*flux
        fluence_err = dur*flux_err

        Ep.append(float(epeak))
        Epe.append(float(epeak_err))

        # temp_phtfluence = sample_param(fluence_phtflnc, fluence_phtflnc_eneg, fluence_phtflnc_epos, NMC)
        temp_ergfluence = sample_param(fluence, fluence_err, fluence_err, NMC)
        temp_ergflux = sample_param(flux, flux_err, flux_err, NMC)
        temp_alpha = sample_param(alpha, alpha_err, alpha_err, NMC)
        temp_epeak = sample_param(epeak, epeak_err, epeak_err, NMC)
        temp_beta = sample_param(0.0, 0.0, 0.0, NMC)
        temp_redshift = sample_param(z, 0.0, 0.0, NMC)

        bandflag = False
        if fluxflag:
            bolo_erg_flnc = fluence * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                                 temp_epeak, temp_ergfluence, fluence,
                                                 bandflag, NMC)
        bolo_erg_flux = flux * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                          temp_epeak, temp_ergflux, flux,
                                          bandflag, NMC)  # * dur

        if fluxflag:
            flux_err = (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2.

            # E = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            fluence_err = (bolo_erg_flnc[2]-bolo_erg_flnc[1]) / 2.

            Flux_array_1801.append(float(bolo_erg_flux[0]))
            Flux_err_array_1801.append(float(flux_err))

            print(bolo_erg_flux[0], ' $\pm$ ', flux_err,
                  '\t', bolo_erg_flnc[0], ' $\pm$ ', fluence_err)

        else:
            d_l = cosmo.luminosity_distance(
                z).value * 3.086*pow(10, 24)  # Mpc to cm
            # Eiso = 4*np.pi*k*pow(d_l,2)*S / (1+z)
            # Liso = 4*np.pi*k*pow(d_l,2)*P

            Liso = 4*np.pi * bolo_erg_flux[0] * pow(d_l, 2)
            Liso_err = 4*np.pi * \
                (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2. * pow(d_l, 2)

            # Eiso = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            # Eiso_err = 4*np.pi * (bolo_erg_flnc[2]-bolo_erg_flnc[1]) /2. * pow(d_l,2)

            o_Liso = '%.3f' % (Liso/1E47)
            o_Liso_err = '%.5f' % (Liso_err/1E47)
            # o_Eiso = '%.3f' % (Eiso/1E45)
            # o_Eiso_err = '%.3f' % (Eiso_err/1E45)

            Liso_array_1801.append(float(o_Liso))
            Liso_err_array_1801.append(float(o_Liso_err))

            # , '\t', o_Eiso, ' $\pm$ ', o_Eiso_err)
            print(o_Liso, ' $\pm$ ', o_Liso_err)

else:
    for i in range(len(Ep)):
        epeak = Ep[i]
        epeak_err = Epe[i]
        alpha = 0.00000000001
        alpha_err = 0.0000000000000001
        flux = Flux[i]
        flux_err = Fluxe[i]
        # tstart = fa[6]
        # tstop = fa[7]
        dur = 8
        fluence = dur*flux
        fluence_err = dur*flux_err

        # temp_phtfluence = sample_param(fluence_phtflnc, fluence_phtflnc_eneg, fluence_phtflnc_epos, NMC)
        temp_ergfluence = sample_param(fluence, fluence_err, fluence_err, NMC)
        temp_ergflux = sample_param(flux, flux_err, flux_err, NMC)
        temp_alpha = sample_param(alpha, alpha_err, alpha_err, NMC)
        temp_epeak = sample_param(epeak, epeak_err, epeak_err, NMC)
        temp_beta = sample_param(0.0, 0.0, 0.0, NMC)
        temp_redshift = sample_param(z, 0.0, 0.0, NMC)

        bandflag = False
        if fluxflag:
            bolo_erg_flnc = fluence * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                                 temp_epeak, temp_ergfluence, fluence,
                                                 bandflag, NMC)
        bolo_erg_flux = flux * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                          temp_epeak, temp_ergflux, flux,
                                          bandflag, NMC)  # * dur

        if fluxflag:
            flux_err = (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2.

            # E = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            fluence_err = (bolo_erg_flnc[2]-bolo_erg_flnc[1]) / 2.

            Flux_array_1801.append(float(bolo_erg_flux[0]))
            Flux_err_array_1801.append(float(flux_err))

            print(bolo_erg_flux[0], ' $\pm$ ', flux_err,
                  '\t', bolo_erg_flnc[0], ' $\pm$ ', fluence_err)

        else:
            d_l = cosmo.luminosity_distance(
                z).value * 3.086*pow(10, 24)  # Mpc to cm
            # Eiso = 4*np.pi*k*pow(d_l,2)*S / (1+z)
            # Liso = 4*np.pi*k*pow(d_l,2)*P

            Liso = 4*np.pi * bolo_erg_flux[0] * pow(d_l, 2)
            Liso_err = 4*np.pi * \
                (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2. * pow(d_l, 2)

            # Eiso = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            # Eiso_err = 4*np.pi * (bolo_erg_flnc[2]-bolo_erg_flnc[1]) /2. * pow(d_l,2)

            o_Liso = '%.3f' % (Liso/1E47)
            o_Liso_err = '%.3f' % (Liso_err/1E47)
            # o_Eiso = '%.3f' % (Eiso/1E45)
            # o_Eiso_err = '%.3f' % (Eiso_err/1E45)

            Liso_array_1801.append(float(o_Liso))
            Liso_err_array_1801.append(float(o_Liso_err))

            # , '\t', o_Eiso, ' $\pm$ ', o_Eiso_err)
            print(o_Liso, ' $\pm$ ', o_Liso_err)

        # # comp_det = comp(alpha, Epeak, E_det)
        # # comp_bolo = comp(alpha, Epeak, E_bolo)

        # # Liso = Liso_from_P(flux, z, E_det, comp_det, E_bolo, comp_bolo)
        # # Liso_err = Liso_from_P(flux_err, z, E_det, comp_det, E_bolo, comp_bolo)

        # o_Liso = '%.3f' % (Liso/1E47)
        # o_Liso_err = '%.3f' % (Liso_err/1E47)

        # Eiso = Eiso_from_S(fluence, z, E_det, comp_det, E_bolo, comp_bolo)
        # Eiso_err = Eiso_from_S(fluence_err, z, E_det, comp_det, E_bolo, comp_bolo)

        # o_Eiso = '%.3f' % (Eiso/1E45)
        # o_Eiso_err = '%.3f' % (Eiso_err/1E45)

        # print(o_Liso, ' $\pm$ ', o_Liso_err, '\t', o_Eiso, ' $\pm$ ', o_Eiso_err)

print('\t\t')
fit_arrays = [[340,   60,  0.4, 0.4,  180, 30, -4.3, -3.9],
              [700,  300, -0.6, 0.3, 80, 14, -3.9, -3.4],
              [790,  130, -0.1, 0.2, 350, 40, -3.4, -2.9],
              [1100, 200, -0.5, 0.14, 490, 50, -2.9, -2.5],
              [2000, 200, -0.16, 0.08, 163, 9, -0.5, 3.0],
              [830,   50, 0.46, 0.13, 35.9, 1.3, 22.5, 65.8],
              [590,   70, 0.3, 0.2, 16.3, 1.1, 65.8, 93.4,],
              [430,   50, 0.8, 0.4, 9.3, 0.9, 93.4, 121.2],
              [250,   40, 0.9, 0.6, 3.1, 0.5, 121.2, 150.3]]  # ,              [998, 40, 0.05, 0.05, 33.02, 0.62, 0, 155]]

'''
print('\t\t')
fit_arrays = [[340,   60,  0.4, 0.4,  180, 30, -4.3, -3.9],
              [700,  300, -0.6, 0.3, 80, 14, -3.9, -3.4],
              [790,  130, -0.1, 0.2, 350, 40, -3.4, -2.9],
              [1100, 200, -0.5, 0.14, 490, 50, -2.9, -2.5],
              [1200, 100, -0.1, 0.1,  316, 17, -2.5, -0.5],
              [2000, 200, -0.16, 0.08, 163, 9, -0.5, 3.0],
              [900,  200, 0.1, 0.3, 70, 8, 3.0, 5.0],

              [1040,  80, 0.8, 0.2, 69, 3, 6.5, 22.5],
              [830,   50, 0.46, 0.13, 35.9, 1.3, 22.5, 65.8],
              [590,   70, 0.3, 0.2, 16.3, 1.1, 65.8, 93.4,],
              [430,   50, 0.8, 0.4, 9.3, 0.9, 93.4, 121.2],
              [250,   40, 0.9, 0.6, 3.1, 0.5, 121.2, 150.3]]  # ,              [998, 40, 0.05, 0.05, 33.02, 0.62, 0, 155]]
'''
print('GRB200415A')
z = 0.0008345173015289576

if BBflag:
    Ep2 = []
    Epe2 = []
    for fa in fit_arrays:
        epeak = fa[0]
        epeak_err = fa[1]
        alpha = fa[2]
        alpha_err = fa[3]
        flux = fa[4]*1E-6
        flux_err = fa[5]*1E-6
        tstart = fa[6]
        tstop = fa[7]
        dur = (tstop-tstart)/1000.
        fluence = dur*flux
        fluence_err = dur*flux_err

        Ep2.append(float(epeak))
        Epe2.append(float(epeak_err))

        comp_det = comp(alpha, epeak, E_det)
        comp_bolo = comp(alpha, epeak, E_bolo)

        # temp_phtfluence = sample_param(fluence_phtflnc, fluence_phtflnc_eneg, fluence_phtflnc_epos, NMC)
        temp_ergfluence = sample_param(fluence, fluence_err, fluence_err, NMC)
        temp_ergflux = sample_param(flux, flux_err, flux_err, NMC)
        temp_alpha = sample_param(alpha, alpha_err, alpha_err, NMC)
        temp_epeak = sample_param(epeak, epeak_err, epeak_err, NMC)
        temp_beta = sample_param(0.0, 0.0, 0.0, NMC)
        temp_redshift = sample_param(z, 0.0, 0.0, NMC)

        bandflag = False
        if fluxflag:
            bolo_erg_flnc = fluence * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                                 temp_epeak, temp_ergfluence, fluence,
                                                 bandflag, NMC)
        bolo_erg_flux = flux * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                          temp_epeak, temp_ergflux, flux,
                                          bandflag, NMC)  # * dur

        if fluxflag:
            flux_err = (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2.

            # E = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            fluence_err = (bolo_erg_flnc[2]-bolo_erg_flnc[1]) / 2.

            Flux_array_2004.append(float(bolo_erg_flux[0]))
            Flux_err_array_2004.append(float(flux_err))

            print(bolo_erg_flux[0], ' $\pm$ ', flux_err,
                  '\t', bolo_erg_flnc[0], ' $\pm$ ', fluence_err)
        else:

            d_l = cosmo.luminosity_distance(
                z).value * 3.086*pow(10, 24)  # Mpc to cm
            # Eiso = 4*np.pi*k*pow(d_l,2)*S / (1+z)
            # Liso = 4*np.pi*k*pow(d_l,2)*P

            Liso = 4*np.pi * bolo_erg_flux[0] * pow(d_l, 2)
            Liso_err = 4*np.pi * \
                (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2. * pow(d_l, 2)

            # Eiso = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            # Eiso_err = 4*np.pi * (bolo_erg_flnc[2]-bolo_erg_flnc[1]) /2. * pow(d_l,2)

            o_Liso = '%.3f' % (Liso/1E47)
            o_Liso_err = '%.3f' % (Liso_err/1E47)
            # o_Eiso = '%.3f' % (Eiso/1E45)
            # o_Eiso_err = '%.3f' % (Eiso_err/1E45)

            Liso_array_2004.append(float(o_Liso))
            Liso_err_array_2004.append(float(o_Liso_err))

            # , '\t', o_Eiso, ' $\pm$ ', o_Eiso_err)
            print(o_Liso, ' $\pm$ ', o_Liso_err)

else:
    for j in range(len(Ep2)):
        # Epeak = fa[0]
        # alpha = fa[1]
        # flux = fa[2]*1E-6
        # flux_err = fa[3]*1E-6
        # tstart = fa[4]
        # tstop = fa[5]
        # dur = (tstop-tstart)/1000.
        epeak = Ep2[j]
        epeak_err = Epe2[j]
        alpha = alpha2[j]
        alpha_err = alphae2[j]
        flux = Flux2[j]
        flux_err = Fluxe2[j]
        # tstart = fa[6]
        # tstop = fa[7]
        dur = 8
        fluence = dur*flux
        fluence_err = dur*flux_err

        comp_det = comp(alpha, epeak, E_det)
        comp_bolo = comp(alpha, epeak, E_bolo)

        # temp_phtfluence = sample_param(fluence_phtflnc, fluence_phtflnc_eneg, fluence_phtflnc_epos, NMC)
        temp_ergfluence = sample_param(fluence, fluence_err, fluence_err, NMC)
        temp_ergflux = sample_param(flux, flux_err, flux_err, NMC)
        temp_alpha = sample_param(alpha, alpha_err, alpha_err, NMC)
        temp_epeak = sample_param(epeak, epeak_err, epeak_err, NMC)
        temp_beta = sample_param(0.0, 0.0, 0.0, NMC)
        temp_redshift = sample_param(z, 0.0, 0.0, NMC)

        bandflag = False
        if fluxflag:
            bolo_erg_flnc = fluence * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                                 temp_epeak, temp_ergfluence, fluence,
                                                 bandflag, NMC)
        bolo_erg_flux = flux * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                          temp_epeak, temp_ergflux, flux,
                                          bandflag, NMC)  # * dur

        if fluxflag:
            flux_err = (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2.

            # E = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            fluence_err = (bolo_erg_flnc[2]-bolo_erg_flnc[1]) / 2.

            Flux_array_2004.append(float(bolo_erg_flux))
            Flux_err_array_2004.append(float(flux_err))

            print(bolo_erg_flux[0], ' $\pm$ ', flux_err,
                  '\t', bolo_erg_flnc[0], ' $\pm$ ', fluence_err)
        else:

            d_l = cosmo.luminosity_distance(
                z).value * 3.086*pow(10, 24)  # Mpc to cm
            # Eiso = 4*np.pi*k*pow(d_l,2)*S / (1+z)
            # Liso = 4*np.pi*k*pow(d_l,2)*P

            Liso = 4*np.pi * bolo_erg_flux[0] * pow(d_l, 2)
            Liso_err = 4*np.pi * \
                (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2. * pow(d_l, 2)

            # Eiso = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            # Eiso_err = 4*np.pi * (bolo_erg_flnc[2]-bolo_erg_flnc[1]) /2. * pow(d_l,2)

            o_Liso = '%.3f' % (Liso/1E47)
            o_Liso_err = '%.3f' % (Liso_err/1E47)
            # o_Eiso = '%.3f' % (Eiso/1E45)
            # o_Eiso_err = '%.3f' % (Eiso_err/1E45)

            Liso_array_2004.append(float(o_Liso))
            Liso_err_array_2004.append(float(o_Liso_err))

            # , '\t', o_Eiso, ' $\pm$ ', o_Eiso_err)
            print(o_Liso, ' $\pm$ ', o_Liso_err)

        # Liso = Liso_from_P(flux, z, E_det, comp_det, E_bolo, comp_bolo)
        # Liso_err = Liso_from_P(flux_err, z, E_det, comp_det, E_bolo, comp_bolo)

        # o_Liso = '%.2f' % (Liso/1E47)
        # o_Liso_err = '%.2f' % (Liso_err/1E47)

        # fluence = dur*flux
        # fluence_err = dur*flux_err
        # Eiso = Eiso_from_S(fluence, z, E_det, comp_det, E_bolo, comp_bolo)
        # Eiso_err = Eiso_from_S(fluence_err, z, E_det, comp_det, E_bolo, comp_bolo)

        # o_Eiso = '%.2f' % (Eiso/1E45)
        # o_Eiso_err = '%.2f' % (Eiso_err/1E45)

        # print(o_Liso, ' $\pm$ ', o_Liso_err, '\t', o_Eiso, ' $\pm$ ', o_Eiso_err)
        # # print(fluence)


print('\t\t')
fit_arrays = [[1104, 659, -0.4, 0.4, 8.9, 1.5, -16, -8],
              [227,  73,  -0.8, 0.3, 6.3, 1.2, -8, -2],
              [60,   11,   0.5, 1.2, 1.4, 0.3, -2, 4],
              [25,    6,  -0.7, 1.0, 0.32, 0.05, 4, 74]]  # , #              [139,  66,  -1.5, 0.2, 1.2, 0.2, 0, 90]]

print('GRB150101B')
z = 0.134

if BBflag:
    Ep3 = []
    Epe3 = []
    for fa in fit_arrays:
        epeak = fa[0]
        epeak_err = fa[1]
        alpha = fa[2]
        alpha_err = fa[3]
        flux = fa[4]*1E-6
        flux_err = fa[5]*1E-6
        tstart = fa[6]
        tstop = fa[7]
        dur = (tstop-tstart)/1000.
        fluence = dur*flux
        fluence_err = dur*flux_err

        Ep3.append(float(epeak))
        Epe3.append(float(epeak_err))

        # temp_phtfluence = sample_param(fluence_phtflnc, fluence_phtflnc_eneg, fluence_phtflnc_epos, NMC)
        temp_ergfluence = sample_param(fluence, fluence_err, fluence_err, NMC)
        temp_ergflux = sample_param(flux, flux_err, flux_err, NMC)
        temp_alpha = sample_param(alpha, alpha_err, alpha_err, NMC)
        temp_epeak = sample_param(epeak, epeak_err, epeak_err, NMC)
        temp_beta = sample_param(0.0, 0.0, 0.0, NMC)
        temp_redshift = sample_param(z, 0.0, 0.0, NMC)

        bandflag = False
        if fluxflag:
            bolo_erg_flnc = fluence * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                                 temp_epeak, temp_ergfluence, fluence,
                                                 bandflag, NMC)
        bolo_erg_flux = flux * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                          temp_epeak, temp_ergflux, flux,
                                          bandflag, NMC)  # * dur

        if fluxflag:
            flux_err = (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2.

            # E = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            fluence_err = (bolo_erg_flnc[2]-bolo_erg_flnc[1]) / 2.

            Flux_array_1501.append(float(bolo_erg_flux[0]))
            Flux_err_array_1501.append(float(flux_err))

            print(bolo_erg_flux[0], ' $\pm$ ', flux_err,
                  '\t', bolo_erg_flnc[0], ' $\pm$ ', fluence_err)

        else:
            d_l = cosmo.luminosity_distance(
                z).value * 3.086*pow(10, 24)  # Mpc to cm
            # Eiso = 4*np.pi*k*pow(d_l,2)*S / (1+z)
            # Liso = 4*np.pi*k*pow(d_l,2)*P

            Liso = 4*np.pi * bolo_erg_flux[0] * pow(d_l, 2)
            Liso_err = 4*np.pi * \
                (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2. * pow(d_l, 2)

            # Eiso = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            # Eiso_err = 4*np.pi * (bolo_erg_flnc[2]-bolo_erg_flnc[1]) /2. * pow(d_l,2)

            o_Liso = '%.3f' % (Liso/1E47)
            o_Liso_err = '%.3f' % (Liso_err/1E47)
            # o_Eiso = '%.3f' % (Eiso/1E45)
            # o_Eiso_err = '%.3f' % (Eiso_err/1E45)

            Liso_array_1501.append(float(o_Liso))
            Liso_err_array_1501.append(float(o_Liso_err))

            # , '\t', o_Eiso, ' $\pm$ ', o_Eiso_err)
            print(o_Liso, ' $\pm$ ', o_Liso_err)

else:
    for k in range(len(Ep3)):
        epeak = Ep3[k]
        epeak_err = Epe3[k]
        alpha = -0.0000000001
        alpha_err = 0.0000000000001
        flux = Flux3[k]
        flux_err = Fluxe3[k]
        # tstart = fa[6]
        # tstop = fa[7]
        dur = 8
        fluence = dur*flux
        fluence_err = dur*flux_err
        #     Epeak = fa[0]
        # alpha = fa[1]
        # flux = fa[2]*1E-6
        # flux_err = fa[3]*1E-6
        # tstart = fa[4]
        # tstop = fa[5]
        # dur = (tstop-tstart)/1000.

        # temp_phtfluence = sample_param(fluence_phtflnc, fluence_phtflnc_eneg, fluence_phtflnc_epos, NMC)
        temp_ergfluence = sample_param(fluence, fluence_err, fluence_err, NMC)
        temp_ergflux = sample_param(flux, flux_err, flux_err, NMC)
        temp_alpha = sample_param(alpha, alpha_err, alpha_err, NMC)
        temp_epeak = sample_param(epeak, epeak_err, epeak_err, NMC)
        temp_beta = sample_param(0.0, 0.0, 0.0, NMC)
        temp_redshift = sample_param(z, 0.0, 0.0, NMC)

        bandflag = False
        if fluxflag:
            bolo_erg_flnc = fluence * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                                 temp_epeak, temp_ergfluence, fluence,
                                                 bandflag, NMC)
        bolo_erg_flux = flux * get_scales(8, 10000, temp_redshift, temp_alpha, temp_beta,
                                          temp_epeak, temp_ergflux, flux,
                                          bandflag, NMC)  # * dur

        if fluxflag:
            flux_err = (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2.

            # E = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            fluence_err = (bolo_erg_flnc[2]-bolo_erg_flnc[1]) / 2.

            Flux_array_1501.append(float(bolo_erg_flux))
            Flux_err_array_1501.append(float(flux_err))

            print(bolo_erg_flux[0], ' $\pm$ ', flux_err,
                  '\t', bolo_erg_flnc[0], ' $\pm$ ', fluence_err)

        else:
            d_l = cosmo.luminosity_distance(
                z).value * 3.086*pow(10, 24)  # Mpc to cm
            # Eiso = 4*np.pi*k*pow(d_l,2)*S / (1+z)
            # Liso = 4*np.pi*k*pow(d_l,2)*P

            Liso = 4*np.pi * bolo_erg_flux[0] * pow(d_l, 2)
            Liso_err = 4*np.pi * \
                (bolo_erg_flux[2]-bolo_erg_flux[1]) / 2. * pow(d_l, 2)

            # Eiso = 4*np.pi * bolo_erg_flnc[0] * pow(d_l,2)
            # Eiso_err = 4*np.pi * (bolo_erg_flnc[2]-bolo_erg_flnc[1]) /2. * pow(d_l,2)

            o_Liso = '%.3f' % (Liso/1E47)
            o_Liso_err = '%.3f' % (Liso_err/1E47)
            # o_Eiso = '%.3f' % (Eiso/1E45)
            # o_Eiso_err = '%.3f' % (Eiso_err/1E45)

            Liso_array_1501.append(float(o_Liso))
            Liso_err_array_1501.append(float(o_Liso_err))

            # , '\t', o_Eiso, ' $\pm$ ', o_Eiso_err)
            print(o_Liso, ' $\pm$ ', o_Liso_err)

    # comp_det = comp(alpha, Epeak, E_det)
    # comp_bolo = comp(alpha, Epeak, E_bolo)

    # Liso = Liso_from_P(flux, z, E_det, comp_det, E_bolo, comp_bolo)
    # Liso_err = Liso_from_P(flux_err, z, E_det, comp_det, E_bolo, comp_bolo)

    # o_Liso = '%.0f' % (Liso/1E47)
    # o_Liso_err = '%.0f' % (Liso_err/1E47)

    # fluence = dur*flux
    # fluence_err = dur*flux_err
    # Eiso = Eiso_from_S(fluence, z, E_det, comp_det, E_bolo, comp_bolo)
    # Eiso_err = Eiso_from_S(fluence_err, z, E_det, comp_det, E_bolo, comp_bolo)

    # o_Eiso = '%.0f' % (Eiso/1E45)
    # o_Eiso_err = '%.0f' % (Eiso_err/1E45)

    # print(o_Liso, ' $\pm$ ', o_Liso_err, '\t', o_Eiso, ' $\pm$ ', o_Eiso_err)


colors = ['#648FFF', '#785EF0', '#DC267F', '#FE6100', '#FFB000']
# print(len(Ep), len(Flux_array_1801))
if fluxflag:
    plt.errorbar(Ep, Flux_array_1801, yerr=Flux_err_array_1801, xerr=Epe,
                 fmt='o', color=colors[1], ecolor=colors[1], elinewidth=3, capsize=0)
    plt.errorbar(Ep2, Flux_array_2004, yerr=Flux_err_array_2004, xerr=Epe2,
                 fmt='o', color=colors[3], ecolor=colors[3], elinewidth=3, capsize=0)
    plt.errorbar(Ep3, Flux_array_1501, yerr=Flux_err_array_1501, xerr=Epe3,
                 fmt='o', color=colors[4], ecolor=colors[4], elinewidth=3, capsize=0)
    newX = np.logspace(1.2, 3.5, num=1000, base=10)

    # ODR Attempt
    pl_model = Model(pl_2)
    data = RealData(Ep, Flux_array_1801, sx=Epe, sy=Flux_err_array_1801)
    odr = ODR(data, pl_model, beta0=[1.e-16, 4.], maxit=500)
    out = odr.run()
    data2 = RealData(Ep2, Flux_array_2004, sx=Epe2, sy=Flux_err_array_2004)
    odr2 = ODR(data2, pl_model, beta0=[1., 0.], maxit=500)
    out2 = odr2.run()
    data3 = RealData(Ep3, Flux_array_1501, sx=Epe3, sy=Flux_err_array_1501)
    odr3 = ODR(data3, pl_model, beta0=[0., 0.])
    out3 = odr3.run()

    plt.ylabel('${\cal F}$ \n(ergs $s^{-1}$$cm^2$)', fontsize=16)

else:
    plt.errorbar(Ep, Liso_array_1801, yerr=Liso_err_array_1801, xerr=Epe,
                 fmt='o', color=colors[1], ecolor=colors[1], elinewidth=3, capsize=0)
    plt.errorbar(Ep2, Liso_array_2004, yerr=Liso_err_array_2004, xerr=Epe2,
                 fmt='o', color=colors[3], ecolor=colors[3], elinewidth=3, capsize=0)
    plt.errorbar(Ep3, Liso_array_1501, yerr=Liso_err_array_1501, xerr=Epe3,
                 fmt='o', color=colors[4], ecolor=colors[4], elinewidth=3, capsize=0)
    newX = np.logspace(0.5, 3.5, num=1000, base=10)

    if ODRflag:
        # ODR Attempt
        pl_model = Model(pl_2)
        data = RealData(Ep, Liso_array_1801, sx=Epe, sy=Liso_err_array_1801)
        odr = ODR(data, pl_model, beta0=[1.e-5, 2.], maxit=500)
        out = odr.run()
        data2 = RealData(Ep2, Liso_array_2004, sx=Epe2, sy=Liso_err_array_2004)
        odr2 = ODR(data2, pl_model, beta0=[0.7, 2.], maxit=500)
        out2 = odr2.run()
        data3 = RealData(Ep3, Liso_array_1501, sx=Epe3, sy=Liso_err_array_1501)
        odr3 = ODR(data3, pl_model, beta0=[0., 1.])
        out3 = odr3.run()
        Liso_MGF = Liso_array_1801
        Liso_MGF_err = Liso_err_array_1801
        Ep_MGF = Ep
        Ep_MGF_err = Epe
        for item in Liso_array_2004:
            Liso_MGF.append(item)
        for item in Liso_err_array_2004:
            Liso_MGF_err.append(item)
        for item in Ep2:
            Ep_MGF.append(item)
        for item in Epe2:
            Ep_MGF_err.append(item)
        data4 = RealData(Ep_MGF, Liso_MGF, sx=Ep_MGF_err, sy=Liso_MGF_err)
        odr4 = ODR(data4, pl_model, beta0=[1.0e-5, 2.0], maxit=500)
        out4 = odr4.run()

        print('180128A \n')
        out.pprint()
        print('\n 200415A \n')
        out2.pprint()
        print('\n 150101B \n')
        out3.pprint()
        print('\n MGF \n')
        out4.pprint()

        fit_y = pl_2(out.beta, newX)
        fit_y2 = pl_2(out2.beta, newX)
        fit_y3 = pl_2(out3.beta, newX)
        fit_y4 = pl_2(out4.beta, newX)

        plt.plot(newX, fit_y,
                 color=colors[1], label=" ${\cal F}$ $\propto$ E$_{p}^{1.90 \pm 1.26}$")
        plt.plot(newX, fit_y2,
                 color=colors[3], label=" ${\cal F}$ $\propto$ E$_{p}^{2.04 \pm 0.37}$")
        plt.plot(newX, fit_y3,
                 color=colors[4], label=" ${\cal F}$ $\propto$ E$_{p}^{2.04 \pm 0.37}$")
        # plt.plot(newX, fit_y4,
        # color='black', label=" ${\cal F}$ $\propto$ E$_{p}^{2.04 \pm 0.37}$")
        # End ODR
    else:
        # Start curve_fit
        popt1, pcov1 = curve_fit(
            power_law, Ep, Liso_array_1801, sigma=Liso_err_array_1801)
        popt2, pcov2 = curve_fit(
            power_law, Ep2, Liso_array_2004, sigma=Liso_err_array_2004)
        popt3, pcov3 = curve_fit(
            power_law, Ep3, Liso_array_1501, sigma=Liso_err_array_1501)
        Liso_MGF = Liso_array_1801
        Liso_MGF_err = Liso_err_array_1801
        Ep_MGF = Ep
        Ep_MGF_err = Epe
        for item in Liso_array_2004:
            Liso_MGF.append(item)
        for item in Liso_err_array_2004:
            Liso_MGF_err.append(item)
        for item in Ep2:
            Ep_MGF.append(item)
        for item in Epe2:
            Ep_MGF_err.append(item)
        # , sigma=Flux_err_array_2004)
        popt4, pcov4 = curve_fit(
            power_law, Ep_MGF, Liso_MGF, sigma=Liso_MGF_err)

        perr1 = np.sqrt(np.diag(pcov1))
        perr2 = np.sqrt(np.diag(pcov2))
        perr3 = np.sqrt(np.diag(pcov3))
        perr4 = np.sqrt(np.diag(pcov4))

        print("\n180128A")
        print("\ta = popt1[0] = {0}\n\tb = popt1[1] = {1}".format(*popt1))
        print("\t", perr1)

        print("\n200415A")
        print("\ta = popt2[0] = {0}\n\tb = popt2[1] = {1}".format(*popt2))
        print("\t", perr2)

        print("\n150101B")
        print("\ta = popt3[0] = {0}\n\tb = popt3[1] = {1}".format(*popt3))
        print("\t", perr3)

        print("\nMGF")
        print("\ta = popt4[0] = {0}\n\tb = popt4[1] = {1}".format(*popt4))
        print("\t", perr4)

        plt.plot(newX, power_law(newX, *popt1),
                 color=colors[1])
        plt.plot(newX, power_law(newX, *popt2),
                 color=colors[3])
        plt.plot(newX, power_law(newX, *popt3),
                 color=colors[4])
        # plt.legend(loc='upper left', shadow=False, fontsize=14)
        # End curve_fit

    plt.ylabel('L$_{iso}$ \n(10$^{47}$ ergs $s^{-1}$)', fontsize=16)


plt.xlabel('E$_{p}$ (keV)', fontsize=16)
plt.yticks(fontsize=14)
plt.xticks(fontsize=14)
plt.yscale('log')
plt.xscale('log')
plt.tight_layout()
# plt.show()
if BBflag:
    if fluxflag:
        plt.text(650, 3.5e-8, '${\cal F}$ $\propto$ E$_{p}^{2.4 \pm 0.4}$',
                 fontweight='bold', fontsize=14, color=colors[1])
        plt.text(650, 1e-8, '${\cal F}$ $\propto$ E$_{p}^{2.2 \pm 0.2}$',
                 fontweight='bold', fontsize=14, color=colors[3])
        plt.text(650, 3e-9, '${\cal F}$ $\propto$ E$_{p}^{1.5 \pm 0.3}$',
                 fontweight='bold', fontsize=14, color=colors[4])
        plt.savefig("Document_figs/BB_Flux_Ep_ODR_v2.png",
                    bbox_inches='tight', dpi=500)
    else:
        plt.text(650, 3e-3, 'L${iso}$ $\propto$ E$_{p}^{3.2 \pm 0.2}$',
                 fontweight='bold', fontsize=14, color=colors[1])
        plt.text(650, 3e-4, 'L${iso}$ $\propto$ E$_{p}^{1.9 \pm 0.3}$',
                 fontweight='bold', fontsize=14, color=colors[3])
        plt.text(650, 3e-5, 'L${iso}$ $\propto$ E$_{p}^{0.9 \pm 0.2}$',
                 fontweight='bold', fontsize=14, color=colors[4])
        # plt.text(650, 3e-6, 'L${iso}$ $\propto$ E$_{p}^{2.9 \pm 0.6}$',
        # fontweight='bold', fontsize=14, color='black')
        plt.savefig("Document_figs/BB_Liso_Ep_cf_v6.png",
                    bbox_inches='tight', dpi=500)
else:
    if fluxflag:
        plt.text(650, 3.5e-8, '${\cal F}$ $\propto$ E$_{p}^{2.4 \pm 0.4}$',
                 fontweight='bold', fontsize=14, color=colors[1])
        plt.text(650, 1e-8, '${\cal F}$ $\propto$ E$_{p}^{2.2 \pm 0.2}$',
                 fontweight='bold', fontsize=14, color=colors[3])
        plt.text(650, 3e-9, '${\cal F}$ $\propto$ E$_{p}^{1.5 \pm 0.3}$',
                 fontweight='bold', fontsize=14, color=colors[4])
        plt.savefig("Document_figs/Flux_Ep_fixed_ODR_v2.png",
                    bbox_inches='tight', dpi=500)
    else:
        plt.text(325, 1e-3, 'L${iso}$ $\propto$ E$_{p}^{2.0 \pm 0.3}$',
                 fontweight='bold', fontsize=14, color=colors[1])
        plt.text(325, 1e-4, 'L${iso}$ $\propto$ E$_{p}^{2.2 \pm 0.2}$',
                 fontweight='bold', fontsize=14, color=colors[3])
        plt.text(325, 1e-5, 'L${iso}$ $\propto$ E$_{p}^{1.02 \pm 0.15}$',
                 fontweight='bold', fontsize=14, color=colors[4])
        # plt.text(650, 3e-5, 'L${iso}$ $\propto$ E$_{p}^{2.2 \pm 0.1}$',
        # fontweight='bold', fontsize=14, color='black')
        plt.savefig("Document_figs/Liso_Ep_fixed_ODR_v6.png",
                    bbox_inches='tight', dpi=500)
plt.show()
plt.close()
