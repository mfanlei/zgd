import numpy as np, os
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.linalg import cholesky, solve_triangular

base=os.path.dirname(os.path.abspath(__file__))
c=299792.458; rd=147.09
obs_map={'DV_over_rs':0,'DM_over_rs':1,'DH_over_rs':2}
zs=[]; vals=[]; typs=[]
for line in open(os.path.join(base,'desi_gaussian_bao_ALL_GCcomb_mean.txt')):
    if line.startswith('#') or not line.strip(): continue
    p=line.split(); zs.append(float(p[0])); vals.append(float(p[1])); typs.append(obs_map[p[2]])
zs=np.array(zs); vals=np.array(vals); typs=np.array(typs)
C=np.loadtxt(os.path.join(base,'desi_gaussian_bao_ALL_GCcomb_cov.txt'))
L=cholesky(C,lower=True)

def H(z,H0,alpha,beta,gamma,delta):
    zp1=1.0+np.asarray(z,float)
    return H0*(((zp1**beta+alpha*zp1**gamma)/(1.0+alpha))**delta)

def theory(p):
    H0,beta,gamma,delta=p; alpha=1000.0
    out=[]
    for z,typ in zip(zs,typs):
        h0=H(z,H0,alpha,beta,gamma,delta)
        if typ==0:
            dm=(c/rd)*quad(lambda zp:1.0/H(zp,H0,alpha,beta,gamma,delta),0,z,epsabs=1e-10,epsrel=1e-10,limit=200)[0]
            dh=c/(h0*rd)
            out.append((z*(dm**2)*dh)**(1/3))
        elif typ==1:
            out.append((c/rd)*quad(lambda zp:1.0/H(zp,H0,alpha,beta,gamma,delta),0,z,epsabs=1e-10,epsrel=1e-10,limit=200)[0])
        else:
            out.append(c/(h0*rd))
    return np.array(out)

def resid(p): return solve_triangular(L, theory(p)-vals, lower=True)

res=least_squares(resid,[64.84,22.26,13.23,0.065],bounds=([40,1,1,0.001],[100,100,100,1]),xtol=1e-12,ftol=1e-12,gtol=1e-12)
J=res.jac
cov=np.linalg.inv(J.T@J)
sig=np.sqrt(np.diag(cov))
print('best',res.x)
print('chi2',2*res.cost)
print('sigma',sig)
print('corr H0-other',cov[0,1:]/sig[0]/sig[1:])
