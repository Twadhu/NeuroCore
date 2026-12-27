"""Unified single-writer physical runtime. No physical actuator API.

Fixture HMAC grants demonstrate scoped authorization, not production identity
or a security boundary in one Python process. External policy remains owner.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
from copy import deepcopy
import hashlib, hmac, json, re
from typing import Protocol
from .kernel import step, validint, OK, MISSING, CONTRADICTION, INVALID, D,U,Y

VERSION=1; MAX_MACHINES=8; MAX_CONTEXTS=4; MAX_HYP=4; RING=8; MAX_TEMP=128; MAX_CHECKPOINT=262144
HEALTH=7; FAULT=9; MAX_MISSING=2; SHADOW_LIMIT=2; SHADOW_STEP=1; MAX_COUNTER=2**63-1
ZERO="0"*64
CATALOG=(("CHANNEL_A_BIAS",(9,60),(-HEALTH,HEALTH)),
         ("CHANNEL_A_GAIN_LIKE",(12,80),(-HEALTH,HEALTH)),
         ("CHANNEL_B_BIAS",(-HEALTH,HEALTH),(9,60)))

def canon(value):return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
def digest(value):return hashlib.sha256(canon(value)).hexdigest()
def pair(x,limit=D): return isinstance(x,(list,tuple)) and len(x)==2 and all(validint(v,limit) for v in x)
def idok(v):return isinstance(v,str) and bool(re.fullmatch(r"[A-Za-z0-9_.-]{1,32}",v))
def hashok(v):return isinstance(v,str) and bool(re.fullmatch("[0-9a-f]{64}",v))
def intersects(a,b):return a[0]<=b[1] and b[0]<=a[1]
def in_healthy(a):return -HEALTH<=a[0] and a[1]<=HEALTH
def out_fault(a):return a[0]>=FAULT or a[1]<=-FAULT

@dataclass(frozen=True)
class Config:
    hypothesis_capacity:int=MAX_HYP
    def __post_init__(self):
        if type(self.hypothesis_capacity) is not int or not 1<=self.hypothesis_capacity<=MAX_HYP:raise ValueError("hypothesis_capacity")
    @property
    def model_hash(self):return digest({"version":VERSION,"kernel":[3,4,D,U,Y,1,2,1],"health":HEALTH,"fault":FAULT,"missing":MAX_MISSING,"recovery_frames":3,"investigation_screen":5000,"catalog":CATALOG,"shadow":[SHADOW_LIMIT,SHADOW_STEP],"capacity":[MAX_MACHINES,MAX_CONTEXTS,self.hypothesis_capacity,RING,MAX_TEMP]})

@dataclass(frozen=True)
class Observation:
    machine:str;context:str;tick:int;u:int;y0:int|None;y1:int|None;y2:int|None
    interlock_ok:bool=False  # external read-only fixture signal; not self-derived from diagnosis
    def __post_init__(self):
        if not idok(self.machine) or not idok(self.context) or type(self.tick) is not int or not 0<=self.tick<=MAX_COUNTER:raise ValueError("identity/tick")
        if type(self.interlock_ok) is not bool:raise ValueError("interlock type")
        if not validint(self.u,U) or any(x is not None and not validint(x,Y) for x in (self.y0,self.y1,self.y2)):raise ValueError("input bounds/type")
    @property
    def complete(self):return None not in (self.y0,self.y1,self.y2)

@dataclass(frozen=True)
class FrameEvidence:
    machine:str; context:str; tick:int; epoch:int; revision:int
    model_hash:str; anchor_hash:str; frame_hash:str
    observation:tuple[int,int|None,int|None,int|None]
    physical:tuple[int,int]; kernel_status:int; complete:bool; physical_valid:bool
    residuals:tuple[tuple[int,int]|None,tuple[int,int]|None]
    candidate_count:int; candidates:tuple[str,...]; capacity_exhausted:bool
    occurrence:str; attribution:str; reason:str
    fault_latched:bool; recovery_pending:bool; healthy_streak:int
    shadow_revision:int; interlock_ok:bool; raw_screen_ok:bool; temporal_review:bool=False
    temporal_status:str="NOT_RUN"
    open_world_possible:bool=True
    control_authority:str="NONE"

@dataclass(frozen=True)
class TemporalReply:
    state:bytes
    review_required:bool=False
    code:str="OK"

class TemporalAdapter(Protocol):
    adapter_id:str
    def update(self,evidence:FrameEvidence,previous:bytes)->TemporalReply:...

class MockTemporal:
    """Interface fixture only, not Mission 06: one bounded saturating counter."""
    adapter_id="mock-review-v1"
    def update(self,evidence,previous):
        n=previous[0] if previous else 0
        n=min(255,n+1) if evidence.occurrence=="FAULT" else 0
        return TemporalReply(bytes([n]),False,"MOCK_ONLY")

class BadTemporal:
    adapter_id="bad-fixture-v1"
    def update(self,evidence,previous):return TemporalReply(b"x"*(MAX_TEMP+1))

@dataclass
class ContextMemory:
    anchor:tuple[int,int]
    shadow:tuple[int,int]
    revision:int=0
    previous:tuple[int,int]|None=None

@dataclass
class Machine:
    physical:tuple[int,int]
    contexts:dict[str,ContextMemory]
    tick:int=-1
    epoch:int=0
    revision:int=0
    missing:int=0
    invalid_reason:str=""
    fault_latched:bool=False
    fault_count:int=0
    last_fault_hash:str=ZERO
    recovery_pending:bool=False
    healthy_streak:int=0
    streak_context:str=""
    temporal_state:str=""
    last:FrameEvidence|None=None
    chain:str=ZERO
    receipts:list[str]=field(default_factory=list)
    auth_seq:int=0

@dataclass(frozen=True)
class Grant:
    machine:str; action:str; context:str; expected_state:str; auth_seq:int
    payload:dict; proof_ref:str; signature:str
    def signed(self):
        d=asdict(self);d.pop("signature");return d

class FixtureAuthority:
    """Test issuer/verifier. No automatic issuance from a model's 'healthy' label."""
    def __init__(self,key:bytes):
        if len(key)<16:raise ValueError("fixture key too short")
        self.key=key
    def issue(self,machine,action,context,expected_state,auth_seq,payload,proof_ref):
        if not idok(proof_ref):raise ValueError("external proof reference")
        g=Grant(machine,action,context,expected_state,auth_seq,deepcopy(payload),proof_ref,"")
        return Grant(**g.signed(),signature=hmac.new(self.key,canon(g.signed()),hashlib.sha256).hexdigest())
    def verify(self,g):
        return isinstance(g,Grant) and hashok(g.signature) and hmac.compare_digest(g.signature,hmac.new(self.key,canon(g.signed()),hashlib.sha256).hexdigest())

@dataclass(frozen=True)
class ActionResult:
    accepted:bool; reason:str; control_authority:str="NONE"

@dataclass(frozen=True)
class InvestigationRequest:
    machine:str;context:str;expected_state:str;kind:str;reason:str
    control_authority:str="NONE"

def evidence_dict(e):
    return None if e is None else asdict(e)
def machine_dict(m):return asdict(m)
def machine_digest(m):return digest(machine_dict(m))

def increment(v):
    if not 0<=v<MAX_COUNTER:raise OverflowError("counter exhausted")
    return v+1

class Runtime:
    def __init__(self,commissioning:dict,config:Config=Config(),temporal:TemporalAdapter|None=None,verifier=None):
        # initialization only: caller supplies independently commissioned fixture facts.
        self.config=config;self.temporal=temporal or MockTemporal()
        if not idok(self.temporal.adapter_id):raise ValueError("adapter id")
        self.verifier=verifier
        if not 1<=len(commissioning)<=MAX_MACHINES:raise ValueError("machine capacity")
        self._machines={}
        for name,record in commissioning.items():
            x=record["x"]; cs=record["anchors"]
            if not idok(name) or not pair(x) or x[0]>x[1] or not 1<=len(cs)<=MAX_CONTEXTS:raise ValueError("initial state/capacity")
            if not all(idok(k) and pair(v) for k,v in cs.items()):raise ValueError("anchor")
            self._machines[name]=Machine(tuple(x),{k:ContextMemory(tuple(v),tuple(v)) for k,v in cs.items()})
    def snapshot(self,machine):
        return deepcopy(machine_dict(self._machines[machine]))
    def state_digest(self,machine):return machine_digest(self._machines[machine])
    def _record(self,m,event):
        m.revision=increment(m.revision)
        m.chain=digest({"prev":m.chain,"revision":m.revision,"event":event})
        m.receipts=(m.receipts+[m.chain])[-RING:]
    def process(self,o:Observation)->FrameEvidence:
        if not isinstance(o,Observation):raise ValueError("observation type")
        old=self._machines[o.machine]
        if o.tick!=old.tick+1:raise ValueError("explicit contiguous ticks required")
        m=deepcopy(old);m.tick=o.tick
        ctx=m.contexts.get(o.context);anchor=ctx.anchor if ctx else (0,0)
        # One numerical update only, regardless of number of consumers.
        k=step(*m.physical,o.u,o.y0,o.y1,o.y2,*anchor)
        if not m.invalid_reason:
            if k.status in (CONTRADICTION,INVALID):m.invalid_reason="CONTRADICTION"
            m.missing=0 if o.y0 is not None else min(MAX_MISSING+1,m.missing+1)
            if m.missing>MAX_MISSING and not m.invalid_reason:m.invalid_reason="STALE_REFERENCE"
        m.physical=(k.lo,k.hi)
        if m.invalid_reason:m.physical=(-D,D)
        complete=o.complete and k.status==OK and ctx is not None and not m.invalid_reason
        occurrence="INSUFFICIENT";attribution="NONE";reason="MISSING_OR_UNKNOWN_CONTEXT"
        count=0;candidates=();overflow=False
        if m.invalid_reason:
            occurrence="CONTRADICTORY" if m.invalid_reason=="CONTRADICTION" else "INSUFFICIENT"
            reason=m.invalid_reason
        elif complete:
            r=k.residuals
            if any(out_fault(v) for v in r):
                occurrence="FAULT";reason="ANCHOR_DEVIATION"
                compat=tuple(name for name,x,y in CATALOG if intersects(r[0],x) and intersects(r[1],y))
                count=len(compat);overflow=count>self.config.hypothesis_capacity
                attribution="CAPACITY_EXHAUSTED" if overflow else "CANDIDATE_SET" if count else "UNKNOWN_DEVIATION"
                candidates=() if overflow else compat
            elif all(in_healthy(v) for v in r):
                # Shadow consistency may veto only, never define healthy.
                sr=tuple((v[0]+a-b,v[1]+a-b) for v,a,b in zip(r,ctx.anchor,ctx.shadow))
                if all(in_healthy(v) for v in sr):
                    occurrence="HEALTHY";reason="BOTH_REFERENCES_COMPATIBLE"
                else:reason="SHADOW_DISAGREEMENT"
            else:reason="AMBIGUOUS_MARGIN"
        if occurrence in ("FAULT","CONTRADICTORY"):
            m.fault_latched=True;m.fault_count=increment(m.fault_count)
            # A new deviation after recommissioning invalidates the recovery attempt.
            m.recovery_pending=False
            m.last_fault_hash=digest({"prior":m.last_fault_hash,"frame":asdict(o),"epoch":m.epoch,"occurrence":occurrence})
        # Evidence records during recovery do not clear fault history.
        streak = min(3,m.healthy_streak+1) if occurrence=="HEALTHY" and m.streak_context==o.context else (1 if occurrence=="HEALTHY" else 0)
        m.healthy_streak=streak;m.streak_context=o.context
        if occurrence=="HEALTHY" and (m.fault_latched or m.recovery_pending):
            occurrence="UNVERIFIED_RECOVERY";reason="EXTERNAL_RECOVERY_REQUIRED"
        ev=FrameEvidence(o.machine,o.context,o.tick,m.epoch,m.revision+1,self.config.model_hash,digest(anchor) if ctx else ZERO,
                         digest(asdict(o)),(o.u,o.y0,o.y1,o.y2),m.physical,k.status,bool(complete),not bool(m.invalid_reason),
                         k.residuals if ctx and not m.invalid_reason else (None,None),
                         count,candidates,overflow,occurrence,attribution,reason,m.fault_latched,m.recovery_pending,
                         streak,ctx.revision if ctx else -1,o.interlock_ok,
                         o.complete and all(abs(v)<=5000 for v in (o.y0,o.y1,o.y2)))
        # Immutable evidence, bounded byte state, no mutable runtime exposed.
        try:
            reply=self.temporal.update(ev,bytes.fromhex(m.temporal_state))
            if not isinstance(reply,TemporalReply) or type(reply.state) is not bytes or len(reply.state)>MAX_TEMP or type(reply.review_required) is not bool or not idok(reply.code):
                raise ValueError("temporal result contract")
            review=reply.review_required;status=reply.code;m.temporal_state=reply.state.hex()
        except Exception:
            review=True;status="ADAPTER_INVALID"
        # Advisory restrictive join: never upgrade or erase prior deviation.
        data=asdict(ev);data.update(temporal_review=review,temporal_status=status)
        if review:
            if ev.occurrence=="HEALTHY":data.update(occurrence="INSUFFICIENT",reason="TEMPORAL_REVIEW")
            if ev.attribution=="CANDIDATE_SET":data.update(attribution="REVIEW_REQUIRED",candidates=())
            m.healthy_streak=0;data["healthy_streak"]=0
        ev=FrameEvidence(**data)
        m.last=ev;self._record(m,{"observation":asdict(o),"evidence":asdict(ev),"temporal_state":m.temporal_state})
        self._machines[o.machine]=m
        return ev
    def process_many(self,observations):
        return tuple(self.process(o) for o in observations)
    def propose(self,machine,kind="EXTERNAL_REFERENCE"):
        m=self._machines[machine]
        return InvestigationRequest(machine,m.last.context if m.last else "NONE",machine_digest(m),kind,
                  m.last.reason if m.last else "NO_EVIDENCE")
    def _valid_grant(self,g,m):
        try:
            # Canonical serialized size caps untrusted input before HMAC. Caller must enforce transport size.
            return (isinstance(g,Grant) and idok(g.proof_ref) and idok(g.context) and idok(g.machine)
                    and type(g.auth_seq) is int and g.auth_seq==m.auth_seq+1 and g.expected_state==machine_digest(m)
                    and len(canon(g.signed()))<=4096 and self.verifier is not None and bool(self.verifier(g)))
        except Exception:return False
    def apply(self,g:Grant)->ActionResult:
        if not isinstance(g,Grant) or not isinstance(g.machine,str) or g.machine not in self._machines:return ActionResult(False,"UNAUTHORIZED")
        old=self._machines[g.machine]
        if not self._valid_grant(g,old):return ActionResult(False,"UNAUTHORIZED_OR_STALE")
        m=deepcopy(old);ctx=m.contexts.get(g.context);ev=m.last
        payload=g.payload
        if not isinstance(payload,dict):return ActionResult(False,"BAD_PAYLOAD")
        if g.action=="LEARN":
            p=payload.get("shadow")
            if (not ctx or not ev or ev.context!=g.context or ev.occurrence!="HEALTHY" or not ev.complete
                or ev.revision!=m.revision or ev.temporal_review or m.fault_latched or m.recovery_pending or m.invalid_reason or ctx.revision!=ev.shadow_revision
                or not pair(p)):
                return ActionResult(False,"LEARNING_GATE")
            if any(abs(v-a)>SHADOW_LIMIT or abs(v-b)>SHADOW_STEP for v,a,b in zip(p,ctx.anchor,ctx.shadow)):
                return ActionResult(False,"SHADOW_BOUND")
            # Externally attested offset must be compatible with current measurements.
            if any(not(r[0]<=v-a<=r[1]) for v,a,r in zip(p,ctx.anchor,ev.residuals)):
                return ActionResult(False,"SHADOW_NOT_SUPPORTED")
            ctx.previous=ctx.shadow;ctx.shadow=tuple(p);ctx.revision=increment(ctx.revision)
        elif g.action=="ROLLBACK_SHADOW":
            if not ctx or ctx.previous is None:return ActionResult(False,"NO_ROLLBACK")
            ctx.shadow=ctx.previous;ctx.previous=None;ctx.revision=increment(ctx.revision)
            # Never roll back physical state, counters, fault ledger or anchor.
        elif g.action=="RECOMMISSION":
            x=payload.get("x");cs=payload.get("anchors")
            if (g.context!="ALL" or not pair(x) or x[0]>x[1] or not isinstance(cs,dict)
                or set(cs)!=set(m.contexts) or any(not pair(v) for v in cs.values())):
                return ActionResult(False,"FULL_MACHINE_COMMISSION_REQUIRED")
            m.contexts={k:ContextMemory(tuple(v),tuple(v)) for k,v in cs.items()}
            m.physical=tuple(x);m.epoch=increment(m.epoch);m.invalid_reason="";m.missing=0
            m.recovery_pending=True;m.healthy_streak=0;m.streak_context="";m.temporal_state="";m.last=None
        elif g.action=="VERIFY_RECOVERY":
            if (not m.recovery_pending or not ev or ev.context!=g.context or ev.occurrence!="UNVERIFIED_RECOVERY"
                or ev.revision!=m.revision or m.healthy_streak<3 or ev.temporal_review or not ev.complete or m.invalid_reason):
                return ActionResult(False,"RECOVERY_EVIDENCE_REQUIRED")
            m.recovery_pending=False;m.fault_latched=False;m.last=None
        elif g.action=="INVESTIGATE":
            # Advisory, passive/supervised simulation only. No active physical proposal is authorized.
            if (payload.get("kind")!="EXTERNAL_REFERENCE" or not ev or ev.context!=g.context or not ev.complete
                or ev.revision!=m.revision or not ev.interlock_ok or not ev.raw_screen_ok or not ev.physical_valid or ev.temporal_review
                or m.recovery_pending or max(abs(v) for v in m.physical)>D//2):
                return ActionResult(False,"INVESTIGATION_SCREEN_DENIED")
        else:return ActionResult(False,"UNKNOWN_ACTION")
        m.auth_seq=g.auth_seq
        self._record(m,{"authorized":g.signed(),"signature":g.signature})
        self._machines[g.machine]=m
        return ActionResult(True,"ADVISORY_ONLY" if g.action=="INVESTIGATE" else "STATE_COMMITTED")
    def checkpoint(self):
        data=canon({"schema":VERSION,"model":self.config.model_hash,"adapter":self.temporal.adapter_id,
                      "machines":{k:machine_dict(v) for k,v in self._machines.items()}})
        if len(data)>MAX_CHECKPOINT:raise ValueError("checkpoint capacity")
        return data
    @classmethod
    def restore(cls,data:bytes,expected_sha256:str,config:Config=Config(),temporal=None,verifier=None,watermarks=None):
        """Offline replay or trusted latest-checkpoint restore. Watermarks from external durable owner."""
        if type(data) is not bytes or len(data)>MAX_CHECKPOINT or not hashok(expected_sha256) or hashlib.sha256(data).hexdigest()!=expected_sha256:
            raise ValueError("checkpoint digest/size")
        x=json.loads(data);temp=temporal or MockTemporal()
        if x["schema"]!=VERSION or x["model"]!=config.model_hash or x["adapter"]!=temp.adapter_id:raise ValueError("checkpoint incompatible")
        ms=x["machines"]
        if not isinstance(ms,dict) or not 1<=len(ms)<=MAX_MACHINES:raise ValueError("checkpoint machines")
        # Trusted digest must be supplied from outside the checkpoint. Structural checks supplement it.
        seed={}
        for name,d in ms.items():
            seed[name]={"x":d["physical"],"anchors":{k:v["anchor"] for k,v in d["contexts"].items()}}
        out=cls(seed,config,temp,verifier)
        if watermarks is not None and set(watermarks)!=set(ms):raise ValueError("watermark keys")
        for name,d in ms.items():
            if watermarks is not None and (d["revision"],d["chain"])!=tuple(watermarks[name]):raise ValueError("checkpoint rollback or fork")
            for key in ("epoch","revision","missing","fault_count","healthy_streak","auth_seq"):
                if type(d[key]) is not int or not 0<=d[key]<=MAX_COUNTER:raise ValueError("counter")
            if type(d["tick"]) is not int or not -1<=d["tick"]<=MAX_COUNTER or d["missing"]>MAX_MISSING+1 or d["healthy_streak"]>3:raise ValueError("tick/count")
            if not all(type(d[k]) is bool for k in ("fault_latched","recovery_pending")):raise ValueError("flags")
            if d["invalid_reason"] not in ("","CONTRADICTION","STALE_REFERENCE") or not hashok(d["chain"]) or not hashok(d["last_fault_hash"]):raise ValueError("state")
            if len(d["receipts"])>RING or not all(hashok(v) for v in d["receipts"]) or (d["receipts"] and d["receipts"][-1]!=d["chain"]):raise ValueError("receipts")
            if len(bytes.fromhex(d["temporal_state"]))>MAX_TEMP:raise ValueError("temporal bytes")
            cs={}
            for c,v in d["contexts"].items():
                if not pair(v["shadow"]) or any(abs(a-b)>SHADOW_LIMIT for a,b in zip(v["anchor"],v["shadow"])) or type(v["revision"]) is not int or not 0<=v["revision"]<=MAX_COUNTER:raise ValueError("shadow")
                if v["previous"] is not None and (not pair(v["previous"]) or any(abs(a-b)>SHADOW_LIMIT for a,b in zip(v["anchor"],v["previous"]))):raise ValueError("previous")
                cs[c]=ContextMemory(tuple(v["anchor"]),tuple(v["shadow"]),v["revision"],None if v["previous"] is None else tuple(v["previous"]))
            d["contexts"]=cs;d["physical"]=tuple(d["physical"])
            if d["last"] is not None:
                a=d["last"];a["observation"]=tuple(a["observation"]);a["physical"]=tuple(a["physical"]);a["residuals"]=tuple(None if r is None else tuple(r) for r in a["residuals"]);a["candidates"]=tuple(a["candidates"])
                d["last"]=FrameEvidence(**a)
                if d["last"].machine!=name or d["last"].control_authority!="NONE" or d["last"].model_hash!=config.model_hash or d["last"].tick!=d["tick"] or len(d["last"].candidates)>config.hypothesis_capacity:raise ValueError("evidence")
            out._machines[name]=Machine(**d)
        if out.checkpoint()!=data:raise ValueError("noncanonical state")
        return out
