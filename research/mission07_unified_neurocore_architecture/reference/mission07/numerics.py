"""Optional scalar covariance example, not used by authoritative interval runtime."""
from math import isfinite

def joseph_scalar(p, q, r, a):
    if not all(isfinite(v) for v in (p,q,r,a)) or p<0 or q<0 or r<=0:
        raise ValueError("invalid covariance/noise")
    pred=a*a*p+q
    den=pred+r
    if not isfinite(pred) or not isfinite(den) or den<=0:raise ValueError("numerical invalid")
    k=pred/den
    result=(1-k)**2*pred+k*k*r
    if not isfinite(result) or result<0:raise ValueError("numerical invalid")
    return result,k
