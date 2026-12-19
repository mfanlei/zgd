#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent check of the corrected lensing numbers:
- rebuild M(<r) with linear interpolation on a finer grid
- integrate alpha_geo and alpha_N by Gauss-Legendre quadrature
- compare to lensing_model.py results and key table values
"""
import os
import numpy as np
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss

G=6.67430e-11; c=2.99792458e8; Msun=1.98892e30; kpc=3.085677581e19
A0=(64.84/70.85)*c*c/4.4e26; Mtot=5e12; b=100.; Rmax=3000.; abc=20.; rc=150.; beta=.6
zmax=np.sqrt(Rmax**2-b**2)
nodes,wts=leggauss(240)
zgrid=zmax*nodes; wgrid=wts*zmax

def build_tab(Mbcg):
    # fine log grid and direct quad cumulative
    rg=np.logspace(np.log10(0.05),np.log10(Rmax),1500)
    f=lambda x: x*x*(1+x*x)**(-1.5*beta)
    tot=quad(f,0,Rmax/rc,limit=300)[0]
    Micm_arr=np.array([quad(f,0,min(x,Rmax/rc),limit=150)[0] for x in rg/rc])*(Mtot-Mbcg)/tot
    Mbcg_arr=Mbcg*(rg/abc/(1+rg/abc))**2
    return rg, Mbcg_arr+Micm_arr

def interp_tab(rg,Marr,r):
    return np.interp(r,rg,Marr)

def vals(Mbcg):
    rg,Marr=build_tab(Mbcg)
    r=np.sqrt(b*b+zgrid*zgrid)
    Mz=np.interp(r,rg,Marr)
    ag=2*b*kpc/c**2*np.sum(wgrid*np.sqrt(G*Mz*Msun*A0)/(b*b+zgrid*zgrid))/kpc
    an=2*G*b*kpc/c**2*np.sum(wgrid*Mz*Msun/(b*b+zgrid*zgrid)**1.5)/kpc**2
    return ag,an

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
from lensing_model import fill_ratio, alpha_geo, alpha_n_true, c_eff
print("ratio  relerr_aG  relerr_aN  fill_indep  fill_main  diff_fill  Ceff")
for r in [0.03,0.05,0.1,1.0,1.39,1.93,3.0]:
    Mb=Mtot*r/(1+r)
    ag,an=vals(Mb)
    # main model
    from lensing_model import build_mass_interp
    MI=build_mass_interp(Mb)
    agm=alpha_geo(b,MI); anm=alpha_n_true(b,MI)
    fi=ag/((1/.2-1)*an); fm=fill_ratio(r,.2)
    print(f"{r:5.2f} {abs(ag/agm-1):10.2e} {abs(an/anm-1):10.2e} {fi:10.4f} {fm:10.4f} {fi-fm:+10.4f} {c_eff(r):7.4f}")
# Check algebraic limit: if M is point mass inside b, alpha_N true should match 4GM/(c²b)
# Use Hernquist with tiny a so almost all mass is within b:
Mb=3e12; a_small=0.001
rg=np.logspace(np.log10(0.05),np.log10(Rmax),2000)
Marr=Mb*(rg/a_small/(1+rg/a_small))**2
r=np.sqrt(b*b+zgrid*zgrid); Mz=np.interp(r,rg,Marr)
an=2*G*b*kpc/c**2*np.sum(wgrid*Mz*Msun/(b*b+zgrid*zgrid)**1.5)/kpc**2
an_pt=4*G*Mb*Msun/(c*c*b*kpc)
print("point-mass limit check: alpha_N_true/4GM/c2b =", an/an_pt)
