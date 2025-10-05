import numpy as np
from scipy.special import expi
from numpy.polynomial.chebyshev import Chebyshev
import math

def g_rayleigh(a):           # (自然単位)
    return np.exp(1/a) * (-expi(-1/a))

def g_rician(a, K=6.0, terms=5):
    coef = np.exp(-K)/(1+K)
    s = np.zeros_like(a)
    for n in range(terms):
        s += (K**n/math.factorial(n))*np.exp((1+K)/a)*(-expi(-(1+K)/a))
    return coef*s

# --- SNR グリッド（線形SNR） -------------------------------
SNR_lin = np.logspace(-2, 4, 4001)      # 0.01〜1e4 ≈ -20〜40 dB
g_ray   = g_rayleigh(SNR_lin)
g_ric   = g_rician(SNR_lin, K=6.0)

# --- Chebyshev 7 次でフィット ------------------------------
deg = 7
poly_ray = Chebyshev.fit(np.log10(SNR_lin), g_ray, deg)   # x = log10 γ
poly_ric = Chebyshev.fit(np.log10(SNR_lin), g_ric, deg)

#   ⇒ poly_ray.coef, poly_ric.coef を pickle / npz で保存
poly_ray.coef.tofile("poly_ray.npy")
poly_ric.coef.tofile("poly_ric.npy")