"""Run from archive root: python -m examples.demo"""
import json,hashlib
from dataclasses import asdict
from mission07.runtime import Runtime,Observation,FixtureAuthority
def main():
    auth=FixtureAuthority(b"example-fixture-key-not-real!")
    r=Runtime({"demo":{"x":(-2,2),"anchors":{"low":(0,0),"high":(2,-2)}}},verifier=auth.verify)
    def frame(t,a,b,c="low"):
        e=r.process(Observation("demo",c,t,0,0,a,b,True))
        print(json.dumps({"tick":t,"occurrence":e.occurrence,"attribution":e.attribution,"candidates":e.candidates,"latch":e.fault_latched,"authority":e.control_authority}))
    def grant(action,context,payload):
        s=r.snapshot("demo")
        g=auth.issue("demo",action,context,r.state_digest("demo"),s["auth_seq"]+1,payload,"external_fixture")
        print(action,asdict(r.apply(g)))
    frame(0,0,0);frame(1,25,0);frame(2,25,25);frame(3,2,-2,"high")
    grant("LEARN","high",{"shadow":[3,-2]})
    grant("RECOMMISSION","ALL",{"x":[-2,2],"anchors":{"low":[0,0],"high":[2,-2]}})
    for t in range(4,7):frame(t,0,0)
    grant("VERIFY_RECOVERY","low",{});frame(7,0,0)
    cp=r.checkpoint();s=r.snapshot("demo")
    replay=Runtime.restore(cp,hashlib.sha256(cp).hexdigest(),verifier=auth.verify,watermarks={"demo":(s["revision"],s["chain"])})
    assert replay.checkpoint()==cp
    print("checkpoint replay identical",hashlib.sha256(cp).hexdigest())
if __name__=="__main__":main()
