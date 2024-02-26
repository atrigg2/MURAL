from scipy.optimize import curve_fit

from astropy.io import fits
from matplotlib import gridspec
#import func as ff
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from scipy import integrate
import matplotlib.pyplot as plt

def compt(x, a, alpha, Epeak):
    return a*pow((x/100), alpha)*(np.exp(-((2+alpha)*x)/Epeak))
grbname = '180128A'

gs = gridspec.GridSpec(3, 2)#, height_ratios=[1,1,1])
#CL_plotspektrum is with confidence retions.

ax=plt.subplot()
ergsinHz = 6.6261e-27
keV2erg=1.6022e-9
Emin0=8.0 #keV
#Emax0=np.array([1785, 5161.,8858., 13e3])
Emax0=1e5
Nspec0 = 1000
lEmin0=np.log10(Emin0)
lEmax0=np.log10(Emax0)
    
    
#n125b0 0.832 to 1.984 s
label=['(1) -12 to -10 ms','(2) -10 to -7 ms','(4) -3 to -1 ms','(6) 18 to 143 ms']
AA0     = [2.677, 0.402, 0.3887, 0.3511]
AA0e    = np.array([5.56, 0.121, 0.165, 0.773], dtype=np.float128)
Ep      = np.array([245.1, 561.7, 485.6, 118.4], dtype=np.float128)
Epe      = np.array([49.5, 137, 146, 28.8], dtype=np.float128)
index   = np.array([5.671, 0.7068, 0.732, 1.559], dtype=np.float128)
indexe  = np.array([4.89, 0.558, 0.784, 1.73], dtype=np.float128)
factor= np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float128)
AA=AA0*factor
AAe=AA0e*factor
npar=3
Epiv=100. #keV, pivot energy 
colors=['#DC267F', '#FE6100', '#648FFF', '#004D40','#785EF0']
#colors=['#a6611a','#dfc27d','#80cdc1','#018571']
#colors=['red','blue','brown','green']
C1=np.array([[1.000, -0.950,  0.898],\
             [-0.950,  1.000, -0.734],\
             [0.898, -0.734,  1.000]])
C2=np.array(
    [ [1.000, -0.828,  0.358],\
      [-0.828,  1.000, -0.767],\
      [0.358, -0.767,  1.000]])
C3=np.array(
    [ [1.000, -0.881,  0.417],\
      [-0.881,  1.000, -0.715],\
      [0.417, -0.715,  1.000]])
C4=np.array(
    [ [1.000, -0.835, 0.970],\
      [-0.835,  1.000, -0.691],\
      [0.970, -0.691,  1.000]])

covarNormed=np.array([C1,C2,C3,C4])
for kk in range(4):
    E0=np.logspace(lEmin0,lEmax0,num=Nspec0)
    Error_vector=np.array([AAe[kk],Epe[kk],indexe[kk]])#
    covar=np.zeros((npar,npar))
    for i in range(npar):
        for j in range(npar):
            covar[i,j]= Error_vector[i]*Error_vector[j] * covarNormed[kk,i,j]# unnorm covar     
        
    plimx1=10
    plimx2=4.e3
    plimy10=1e-8
    plimy20=1e-4
    w=np.zeros((Nspec0,3)) #derivated
    NN=compt(E0, AA[kk], index[kk], Ep[kk])
    u=E0/Epiv
    p=Ep/Epiv
    alpha2=index[kk]+2. #!
    w[:,0] = NN/AA[kk]
    w[:,1] = NN * (alpha2*u/p[kk]/p[kk]/Epiv)
    w[:,2] = NN * (np.log(E0/Epiv)-u/p[kk])
    term=np.zeros(Nspec0)
    for i in range(npar):
        for j in range(npar):
            term+= w[:,i]*w[:,j]*covar[i,j]                    
                        #self.z[i][ip]=self.w[i]*keVtoErg
    dN=np.sqrt(term)
    NeC0=compt(E0,AA[kk],index[kk], Ep[kk])
    NeC0_CL1 = NeC0 - dN
    NeC0_CL2 = NeC0 + dN
    plt.plot(E0,E0**2*NeC0*keV2erg ,linewidth=2,color=colors[kk],zorder=kk)
    plt.fill_between(E0,E0**2*(NeC0-dN)*keV2erg,E0**2*(NeC0+dN)*keV2erg ,label=label[kk],alpha=0.4,color=colors[kk], zorder=kk)
plt.ylabel(r'$\nu$F$_{\nu}$ (erg cm$^{-2}$ s$^{-1}$)',fontsize=12)
plt.xlabel(r'E (keV)',fontsize=12)
#plt.grid()
plt.tick_params(axis='both', which='major', labelsize=10)
    
ax.set_xscale("log", nonpositive='clip')
ax.set_yscale("log", nonpositive='clip')
plt.ylim(plimy10, plimy20)
plt.xlim(plimx1,plimx2)
#ax.tick_params(labelsize=16)
plt.legend(loc=2,fontsize=12,handlelength=2)
plt.tight_layout()
#gs1.tight_layout(fig)
plt.savefig("Document_figs/GRB"+grbname+"_nuFnu_v2.pdf", dpi=500)
plt.close()
