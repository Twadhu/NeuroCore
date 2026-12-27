"""Bounded integer fast path. Units are specified integer ticks, not MCU validation."""
from dataclasses import dataclass
D=10000; U=1000; Y=12000; W=1; E0=2; E=1
OK=0; MISSING=1; CONTRADICTION=2; INVALID=3
@dataclass(frozen=True)
class Kernel:
    status:int
    lo:int
    hi:int
    residuals:tuple[tuple[int,int] | None,tuple[int,int] | None]

def validint(v,limit): return type(v) is int and -limit<=v<=limit

def step(lo:int,hi:int,u:int,y0:int|None,y1:int|None,y2:int|None,b1:int,b2:int)->Kernel:
    values=(y0,y1,y2)
    if not (validint(lo,D) and validint(hi,D) and lo<=hi and validint(u,U)
            and all(v is None or validint(v,Y) for v in values)
            and validint(b1,D) and validint(b2,D)):
        return Kernel(INVALID,-D,D,(None,None))
    p=max(-D,(3*lo)//4+u-W); q=min(D,-((-3*hi)//4)+u+W)
    if p>q: return Kernel(CONTRADICTION,-D,D,(None,None))
    if y0 is not None:
        p=max(p,y0-E0);q=min(q,y0+E0)
        if p>q:return Kernel(CONTRADICTION,-D,D,(None,None))
    residuals=tuple(None if v is None else (v-q-b-E,v-p-b+E) for v,b in ((y1,b1),(y2,b2)))
    return Kernel(OK if all(v is not None for v in values) else MISSING,p,q,residuals)
