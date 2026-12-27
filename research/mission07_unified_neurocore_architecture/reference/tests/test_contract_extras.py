import unittest,random,hashlib
from fractions import Fraction
from mission07.kernel import step, OK, MISSING
from mission07.runtime import *
from test_runtime import rt,obs,grant,restore
class Extra(unittest.TestCase):
    def test_interval_containment(self):
        rng=random.Random(701)
        for _ in range(1000):
            x=rng.randrange(-200,201)*4
            lo=x-rng.randrange(0,8);hi=x+rng.randrange(0,8)
            u=rng.randrange(-100,101); f=rng.randrange(-40,41)
            nxt=Fraction(3*x,4)+u+rng.randint(-1,1)
            y0=int(nxt)+rng.randint(-2,2);y1=int(nxt)+f+rng.randint(-1,1)
            k=step(lo,hi,u,y0,y1,None,0,0)
            self.assertEqual(k.status,MISSING);self.assertTrue(k.lo<=nxt<=k.hi)
            self.assertTrue(k.residuals[0][0]<=f<=k.residuals[0][1])
    def test_full_capacity(self):
        com={f"m{i}":{"x":(-2,2),"anchors":{f"c{j}":(j,-j) for j in range(4)}} for i in range(8)}
        r=Runtime(com)
        for t in range(12):
            for m in com:
                j=t%4;r.process(Observation(m,f"c{j}",t,0,0,j,-j))
        b=r.checkpoint();self.assertLess(len(b),MAX_CHECKPOINT)
        self.assertEqual(Runtime.restore(b,hashlib.sha256(b).hexdigest()).checkpoint(),b)
    def test_expired_frame_after_grant(self):
        r=rt();r.process(obs(0))
        self.assertTrue(r.apply(grant(r,"INVESTIGATE",p={"kind":"EXTERNAL_REFERENCE"})).accepted)
        self.assertFalse(r.apply(grant(r,"LEARN",p={"shadow":[1,0]})).accepted)
    def test_temporal_raw_frame_is_immutable(self):
        class Raw:
            adapter_id="raw-test-v1"
            def update(self,e,p):
                if e.observation!=(0,0,25,0):return TemporalReply(b"",True,"BAD_RAW")
                return TemporalReply(b"a",False,"RAW_OK")
        r=rt(temporal=Raw());self.assertEqual(r.process(obs(0,a=25)).temporal_status,"RAW_OK")
