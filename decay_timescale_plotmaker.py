#! /opt/anaconda3/envs/SGR16/bin/python
# import matplotlib
# matplotlib.use('TkAgg')
from astropy.io import fits
import numpy as np
from numpy import *
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy import stats
from numpy.polynomial.polynomial import polyfit
import matplotlib.gridspec as gridspec
from scipy.odr import *

# with open("x.py") as fp:
#     for i, line in enumerate(fp):
#         if "\xe2" in line:
#             print i, repr(line)

matplotlib.rcParams['pdf.fonttype'] = 42

# from sklearn.gaussian_process import GaussianProcess
colors = ['#648FFF', '#785EF0', '#DC267F', '#FE6100', '#FFB000']
# import pylab as p
# import pandas as pd

# hfont = {'fontname':'Helvetica'}


def exp_2(p, x):
    return p[0]*np.exp(-p[1]*x)


def pl_2(p, x):
    return p[0]*x**p[1]


def exponential(x, a, b):
    return a*np.exp(-b*x)


def power_law(x, a, b):
    return a*np.power(x/1000, b)

################# 180112815 #################


dirname = '/Users/orobert2/GRBs-BA/MGF_Candidates/bn180128215/'
filename = 'glg_scat_all1_180128_05z_v03.fit'
# filename='glg_scat_all0_180128_05z_584-616-8ms-Compt.fit'
times = [-0.016, -0.008, 0.0, 0.008, 0.016, 0.024]  # , 0.032]
f1 = filename
hdulist = fits.open(f1)
fit = hdulist['fit params'].data
t = []
te = []
for i in range(len(times)-1):
    # (fit['timebin'][:,0]+fit['timebin'][:,1])/2
    t.append(float((times[i]+times[i+1])/2))
# (-fit['timebin'][:, 0]+fit['timebin'][:, 1])/2
te = [0.004, 0.004, 0.004, 0.004, 0.004]  # , 0.004]
# [764.1, 331.3, 186.6, 153.7]  # fit['param1'][:,0]
Ep = [724.2, 834, 560.6, 440.1, 279.6]  # , 56.24]
# [148, 83.7, 112, 84]  # fit['param1'][:,1]
Epe = [178, 195, 207, 209, 194]  # , 41.3]
A = fit['param0'][:, 0]
Ae = fit['param0'][:, 1]
alpha = fit['param2'][:, 0]
alphae = fit['param2'][:, 1]
# [13., 3.1, 0.528, 0.462]  # fit['NRGFLUX'][:,0] #energy fluence
Flux = [28.7e-6, 37.7e-6, 9.57e-6, 6.36e-6, 2.15e-6]  # , 0.308e-6]
# [2.9, 0.85, 0.31, 0.24]  # fit['NRGFLUX'][:,1] #energy fluence
Fluxe = [8.0e-6, 10.0e-6, 4.1e-6, 3.4e-6, 1.6e-6]  # , 0.23e-6]
PhFlux1 = fit['PHTFLUX'][:, 0]  # energy fluence
PhFluxe1 = fit['PHTFLUX'][:, 1]  # energy fluence

################# below was used in first round of figures #################

# dirname='/Users/orobert2/GRBs-BA/MGF_Candidates/bn180128215/'
# filename='glg_scat_all0_180128_05z_584-616-8ms-COMPT.fit'
# # filename='glg_scat_all0_180128_05z_584-616-8ms-Compt.fit'
# f1=dirname+filename
# hdulist         = fits.open(f1)
# fit             = hdulist['fit params'].data
# t=(fit['timebin'][:,0]+fit['timebin'][:,1])/2
# te=(-fit['timebin'][:,0]+fit['timebin'][:,1])/2
# Ep=fit['param1'][:,0]
# Epe=fit['param1'][:,1]
# A=fit['param0'][:,0]
# Ae=fit['param0'][:,1]
# alpha=fit['param2'][:,0]
# alphae=fit['param2'][:,1]
# Flux=fit['NRGFLUX'][:,0] #energy fluence
# Fluxe=fit['NRGFLUX'][:,1] #energy fluence
# PhFlux1=fit['PHTFLUX'][:,0] #energy fluence
# PhFluxe1=fit['PHTFLUX'][:,1] #energy fluence

# dirname4='/Users/orobert2/GRBs-BA/MGF_Candidates/bn180128215/'
# filename4='glg_scat_all0_180128_05z_620-744-8ms-Compt.fit'
# # filename='glg_scat_all0_180128_05z_584-616-8ms-Compt.fit'
# f4=dirname4+filename4
# hdulist4         = fits.open(f4)
# fit4             = hdulist4['fit params'].data
# t4=(fit4['timebin'][:,0]+fit4['timebin'][:,1])/2
# te4=(-fit4['timebin'][:,0]+fit4['timebin'][:,1])/2
# Ep4=fit4['param1'][:,0]
# Epe4=fit4['param1'][:,1]
# A4=fit4['param0'][:,0]
# Ae4=fit4['param0'][:,1]
# alpha4=fit4['param2'][:,0]
# alphae4=fit4['param2'][:,1]
# Flux4=fit4['NRGFLUX'][:,0] #energy fluence
# Fluxe4=fit4['NRGFLUX'][:,1] #energy fluence
# PhFlux14=fit4['PHTFLUX'][:,0] #energy fluence
# PhFluxe14=fit4['PHTFLUX'][:,1] #energy fluence

################# 200415A #################

dirname2 = '/Users/orobert2/GRBs-BA/MGF_Candidates/bn180128215/'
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

dirname3 = '/Users/orobert2/GRBs-BA/MGF_Candidates/bn150101641/'
filename3 = 'glg_scat_all_bn150101641_v03.fit'
time3 = [-0.016, -0.008, 0.000, 0.008, 0.016,
         0.024, 0.032, 0.040, 0.048, 0.056, 0.064]
f3 = filename3
hdulist3 = fits.open(f3)
fit3 = hdulist3['fit params'].data
t3 = []
te3 = []
for i in range(len(time3)-1):
    # (fit['timebin'][:,0]+fit['timebin'][:,1])/2
    t3.append(float((time3[i]+time3[i+1])/2))
# t3 = (time3[0]+time3[10])/2  # (fit3['timebin'][:, 0]+fit3['timebin'][:, 1])/2
te3 = [0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004,
       0.004, 0.004]  # (-fit3['timebin'][:, 0]+fit3['timebin'][:, 1])/2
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

################# below was used in first round of figures #################
# dirname3='/Users/orobert2/GRBs-BA/MGF_Candidates/bn150101641/'
# filename3='glg_scat_all_bn150101641_v00_8ms_comp.fit'
# f3=dirname3+filename3
# hdulist3         = fits.open(f3)
# fit3             = hdulist3['fit params'].data
# t3=(fit3['timebin'][:,0]+fit3['timebin'][:,1])/2
# te3=(-fit3['timebin'][:,0]+fit3['timebin'][:,1])/2
# Ep3=fit3['param1'][:,0]
# Epe3=fit3['param1'][:,1]
# A3=fit3['param0'][:,0]
# Ae3=fit3['param0'][:,1]
# alpha3=fit3['param2'][:,0]
# alphae3=fit3['param2'][:,1]
# Flux3=fit3['NRGFLUX'][:,0] #energy fluence
# Fluxe3=fit3['NRGFLUX'][:,1] #energy fluence
# PhFlux13=fit3['PHTFLUX'][:,0] #energy fluence
# PhFluxe13=fit3['PHTFLUX'][:,1] #energy fluence

ms = []
mse = []
ms3 = []
mse3 = []

for i in range(len(t)):
    ms.append((t[i]*1000)+12)
    mse.append(te[i]*1000)

ms2 = (t2*1000+4)
mse2 = (te2*1000)

for j in range(len(t3)):
    ms3.append((t3[j]*1000)+12)
    mse3.append(te3[j]*1000)

'''
ms_scaled = ms/ms.max()
Flux_scaled = Flux/Flux.max()
'''


def exponential(x, a, b):
    return a*np.exp(-b*x)


def power_law(x, a, b):
    return a*np.power(x/1000, b)


f0 = plt.figure()
'''
popt0, pcov0 = curve_fit(exponential, ms, Flux, sigma=Fluxe)
popt1, pcov1 = curve_fit(exponential, ms2[0:19], Flux2[0:19], sigma=Fluxe2)
popt4, pcov4 = curve_fit(exponential, ms3, Flux3, sigma=Fluxe3)
#print(popt0, popt0)
#print(popt1, popt1)
#print(pcov2)
perr0 = np.sqrt(np.diag(pcov0))
perr1 = np.sqrt(np.diag(pcov1))
perr4 = np.sqrt(np.diag(pcov4))

# print "Exponential Fit: y = (a*(x**b))"
# print("\ta = popt[0] = {0}\n\tb = popt[1] = {1}".format(*popt))

# print "Exponential Fit: y = (a*(x**b))"
print('Flux vs. time \n')
print('180128A \n', "\ta = popt0[0] = {0}\n\tb = popt0[1] = {1}".format(*popt0))
print(perr0)
print('200415A \n', "\ta = popt1[0] = {0}\n\tb = popt1[1] = {1}".format(*popt1))
print(perr1)
print('150101B \n', "\ta = popt4[0] = {0}\n\tb = popt4[1] = {1}".format(*popt4))
print(perr4)

plt.plot(ms[0:6], exponential(ms[0:6], *popt0))
plt.plot(ms2[0:19], exponential(ms2[0:19], *popt1))
plt.plot(ms3, exponential(ms3, *popt4))
'''
newX = np.linspace(-25., 180., 1000)
# ODR Attempt
pl_model = Model(exp_2)
data01 = RealData(ms, Flux, sx=mse, sy=Fluxe)
odr01 = ODR(data01, pl_model, beta0=[0., -0.08], maxit=500)
out01 = odr01.run()
data02 = RealData(ms2, Flux2, sx=mse2, sy=Fluxe2)
odr02 = ODR(data02, pl_model, beta0=[0., 1.], maxit=500)
out02 = odr02.run()
data03 = RealData(ms3, Flux3, sx=mse3, sy=Fluxe3)
odr03 = ODR(data03, pl_model, beta0=[0., 1.], maxit=500)
out03 = odr03.run()

print('180128A \n')
out01.pprint()
print('\n 200415A \n')
out02.pprint()
print('\n 150101B \n')
out03.pprint()

fit_y01 = exp_2(out01.beta, newX)
fit_y02 = exp_2(out02.beta, newX)
fit_y03 = exp_2(out03.beta, newX)

plt.plot(newX, fit_y01,
         color=colors[1])  # , label=" ${\cal F}$ $\propto$ E$_{p}^{1.90 \pm 1.26}$")
plt.plot(newX, fit_y02,
         color=colors[3])  # , label=" ${\cal F}$ $\propto$ E$_{p}^{2.04 \pm 0.37}$")
# plt.plot(newX, fit_y03,
# color=colors[4], label=" ${\cal F}$ $\propto$ E$_{p}^{2.04 \pm 0.37}$")
# end ODR

xline1 = plt.errorbar(ms, Flux,
                      xerr=mse,
                      yerr=Fluxe,
                      fmt='o',
                      color=colors[1],
                      ecolor=colors[1], elinewidth=3, capsize=0, label="GRB 180128A")
# xline2 = plt.errorbar(ms4, Flux4,
#              xerr=mse4,
#              yerr=Fluxe4,
#              fmt='o',
#              color=colors[1],
#              ecolor=colors[1], elinewidth=3);
xline3 = plt.errorbar(ms2, Flux2,
                      xerr=mse2,
                      yerr=Fluxe2,
                      fmt='o',
                      color=colors[3],
                      ecolor=colors[3], elinewidth=3, capsize=0, label="GRB 200415A")
xline4 = plt.errorbar(ms3, Flux3,
                      xerr=mse3,
                      yerr=Fluxe3,
                      fmt='o',
                      color=colors[4],
                      ecolor=colors[4], elinewidth=3, capsize=0, label="GRB 150101B")
plt.legend(loc='lower right', shadow=False, fontsize=10)
plt.axis([-20, 180, 1e-8, 1e-3])
plt.text(50, 0.0002, "${\cal F}$ $\propto$ $e^{(-0.12 \pm 0.02)t}$",
         fontweight='bold', fontsize=14, color=colors[1])
plt.text(50, 0.0004, "${\cal F}$ $\propto$ $e^{(-0.0244 \pm 0.0011)t}$",
         fontweight='bold', fontsize=14, color=colors[3])
plt.yscale('log')
# plt.legend(loc='upper center', shadow=False, fontsize=10, ncol=3)
# plt.text(150, 1e-4, 'a',fontweight='bold',fontsize=18)
plt.xlabel('Time (ms)', fontsize=16)
plt.ylabel('${\cal F}$ \n(ergs $s^{-1}$$cm^2$)', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.tight_layout()
f0.savefig("Flux_v_time_ODR_v4.png", bbox_inches='tight', dpi=500)
plt.close()


f00 = plt.figure()

# plt.plot(ms[1:19], exponential(ms[1:19], *popt), 'b-')

'''
# popt, pcov = curve_fit(exponential, ms, Flux)
popt2, pcov2 = curve_fit(exponential, ms[0:6], Ep[0:6], sigma=Epe)
popt3, pcov3 = curve_fit(exponential, ms2[0:19], Ep2[0:19], sigma=Epe2)
popt5, pcov5 = curve_fit(exponential, ms3, Ep3, sigma=Epe3)

# newX = np.logspace(0, 3, base=10)
# plt.plot(ms, power_law(ms, *popt2), 'r-')
# plt.plot(ms[0:6], exponential(ms[0:6], *popt2))
# plt.plot(ms2[0:19], exponential(ms2[0:19], *popt3))

# print popt, pcov
# print(popt2, pcov2)
# print(popt3, pcov3)
# print(pcov2)
perr2 = np.sqrt(np.diag(pcov2))
perr3 = np.sqrt(np.diag(pcov3))
perr5 = np.sqrt(np.diag(pcov5))

print('Ep vs. time \n')
print('180128A \n', "\ta = popt2[0] = {0}\n\tb = popt2[1] = {1}".format(*popt2))
print(perr2)
print('200415A \n', "\ta = popt3[0] = {0}\n\tb = popt3[1] = {1}".format(*popt3))
print(perr3)
print('150101B \n', "\ta = popt5[0] = {0}\n\tb = popt5[1] = {1}".format(*popt5))
print(perr3)
'''

# ODR Attempt
pl_model = Model(exp_2)
data01 = RealData(ms, Ep, sx=mse, sy=Epe)
odr01 = ODR(data01, pl_model, beta0=[0., -0.002], maxit=500)
out01 = odr01.run()
data02 = RealData(ms2, Ep2, sx=mse2, sy=Epe2)
odr02 = ODR(data02, pl_model, beta0=[0., -0.02], maxit=500)
out02 = odr02.run()
data03 = RealData(ms3, Ep3, sx=mse3, sy=Epe3)
odr03 = ODR(data03, pl_model, beta0=[1000., -0.01], maxit=500)
out03 = odr03.run()

print('180128A \n')
out01.pprint()
print('\n 200415A \n')
out02.pprint()
print('\n 150101B \n')
out03.pprint()

fit_y01 = exp_2(out01.beta, newX)
fit_y02 = exp_2(out02.beta, newX)
fit_y03 = exp_2(out03.beta, newX)

plt.plot(newX, fit_y01,
         color=colors[1])  # , label=" ${\cal F}$ $\propto$ E$_{p}^{1.90 \pm 1.26}$")
plt.plot(newX, fit_y02,
         color=colors[3])  # , label=" ${\cal F}$ $\propto$ E$_{p}^{2.04 \pm 0.37}$")
# plt.plot(newX, fit_y03,
# color=colors[4], label=" ${\cal F}$ $\propto$ E$_{p}^{2.04 \pm 0.37}$")
# end ODR

# # print "Exponential Fit: y = (a*(x**b))"
# # print("\ta = popt[0] = {0}\n\tb = popt[1] = {1}".format(*popt))

# # print "Exponential Fit: y = (a*(x**b))"
# print("\ta = popt2[0] = {0}\n\tb = popt2[1] = {1}".format(*popt2))
# print("\ta = popt3[0] = {0}\n\tb = popt3[1] = {1}".format(*popt3))
plt.errorbar(36.0, 56.24,
             xerr=4.0,
             yerr=41.3,
             fmt='o',
             color=colors[1],
             ecolor=colors[1], elinewidth=3, capsize=0, label="GRB 180128A")
plt.errorbar(ms, Ep,
             xerr=mse,
             yerr=Epe,
             fmt='o',
             color=colors[1],
             elinewidth=3, capsize=0)
# plt.errorbar(ms4, Ep4,
#              xerr=mse4,
#              yerr=Epe4,
#              fmt='o',
#              color=colors[1],
#              ecolor=colors[1], elinewidth=3, capsize=0);
plt.errorbar(ms2, Ep2,
             xerr=mse2,
             yerr=Epe2,
             fmt='o',
             color=colors[3],
             ecolor=colors[3], elinewidth=3, capsize=0, label="GRB 200415A")
plt.errorbar(ms3, Ep3,
             xerr=mse3,
             yerr=Epe3,
             fmt='o',
             color=colors[4],
             ecolor=colors[4], elinewidth=3, capsize=0, label="GRB 150101B")
plt.axis([-20, 180, 10, 5000])
# plt.text(150, 1200, 'b',fontweight='bold',fontsize=18)
plt.text(25, 4E3, "E$_{p}$ (748 $\pm$ 79 keV)$\propto$ $e^{(-0.027 \pm 0.009)t}$",
         fontsize=14, color=colors[1])
plt.text(25, 2.5E3, "E$_{p}$ (1257 $\pm$ 59 keV)$\propto$ $e^{(-0.012 \pm 0.001)t}$",
         fontsize=14, color=colors[3])
plt.yscale('log')
plt.ylabel('E$_{p}$ \n(keV)', fontsize=16)
plt.xlabel('Time (ms)', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.ylim(3E0, 7E3)
plt.xlim(-10, 140)
plt.legend(loc='lower right', shadow=False, fontsize=10)
plt.tight_layout()
f00.savefig("Document_figs/Ep_v_time_v3.png", bbox_inches='tight', dpi=500)
plt.show(block=True)
# plt.close()

# f000 = plt.figure()
# plt.errorbar(ms, alpha,
#              xerr=mse,
#              yerr=alphae,
#              fmt='o',
#              color=colors[1],
#              ecolor=colors[1], elinewidth=3, capsize=0, label = "180128A");
# # plt.errorbar(ms4, alpha4,
# #              xerr=mse4,
# #              yerr=alphae4,
# #              fmt='o',
# #              color=colors[1],
# #              ecolor=colors[1], elinewidth=3, capsize=0);
# plt.errorbar(ms2, alpha2,
#              xerr=mse2,
#              yerr=alphae2,
#              fmt='o',
#              color=colors[3],
#              ecolor=colors[3], elinewidth=3, capsize=0, label = "200415A");
# plt.errorbar(ms3, alpha3,
#              xerr=mse3,
#              yerr=alphae3,
#              fmt='o',
#              color=colors[4],
#              ecolor=colors[4], elinewidth=3, capsize=0, label = "150101B");
# # plt.legend(loc='lower right', shadow=False, fontsize=10)
# plt.axhline(y=0,linewidth=2, color='k',alpha=0.3,linestyle='--')
# plt.axis([-20,180,-3,4])
# plt.text(-2, 2.2, 'c',fontweight='bold',fontsize=14)
# # # plt.yscale('log')
# # # plt.xscale('symlog')
# plt.ylabel(r'$ \alpha $',fontsize=14)
# plt.xlabel('Time (ms)', fontsize=14)
# f000.savefig("./alpha_single_Feb23.pdf", bbox_inches='tight')
# plt.close()


# test3=plt.subplot(311)
# plt.plot(ms[1:19], exponential(ms[1:19], *popt), 'b-')
# # , label="${\cal F}$ $\propto$ $e^{(-0.022 \pm 0.001)t}$")
# # plt.legend(loc='upper center', shadow=False, fontsize=10)
# plt.errorbar(xintg, xintb,
#              xerr=xinth,
#              yerr=xintb,
#              fmt='o',
#              color=colors[0],
#              ecolor='lightcoral', elinewidth=3, capsize=0);
# # plt.errorbar(x1intg, x1intb,
# #              xerr=x1inth,
# #              yerr=x1intd,
# #              fmt='o',
# #              color=colors[1],
# #              ecolor='bisque', elinewidth=3, capsize=0);
# # plt.errorbar(x2intg, x2intb,
# #              xerr=x2inth,
# #              yerr=x2intd,
# #              fmt='o',
# #              color=colors[2],
# #              ecolor='lightblue', elinewidth=3, capsize=0);
# plt.errorbar(x3intg, x3intb,
#              xerr=x3inth,
#              yerr=x3intd,
#              fmt='o',
#              color=colors[3],
#              ecolor='lightskyblue', elinewidth=3, capsize=0,zorder=-1,);
# plt.axis([-10,145,1e-6,1e-3])
# plt.yscale('log')
# # test3.text(135, 2e-4, 'a',fontweight='bold',fontsize=14)
# test3.axvline(x=-5,linewidth=2, color='k',alpha=0.3,linestyle='--')
# test3.axvline(x=5,linewidth=2, color='k',alpha=0.3,linestyle='--')
# # plt.title('Spectral Variation of 200415A ($\Delta$t = 8 ms)',fontsize=15)
# plt.ylabel('${\cal F}$ \n(ergs $s^{-1}$$cm^2$)',fontsize=14)
