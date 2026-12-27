import unittest,hashlib,json,random
from dataclasses import FrozenInstanceError
from mission07.runtime import *
from mission07.numerics import joseph_scalar
from mission07.kernel import step

AUTH=FixtureAuthority(b"test-only-key-not-production!")
COM={"A":{"x":(-2,2),"anchors":{"low":(0,0),"high":(2,-2)}},"B":{"x":(-2,2),"anchors":{"low":(0,0),"high":(2,-2)}}}

def rt(**kwargs):return Runtime(COM,verifier=AUTH.verify,**kwargs)
def obs(t,m="A",c="low",a=0,b=0,ref=0,u=0,interlock=True):
    bias=(2,-2) if c=="high" else (0,0)
    return Observation(m,c,t,u,ref,None if a is None else a+bias[0],None if b is None else b+bias[1],interlock)
def grant(r,op,c="low",p=None,m="A"):
    d=r.snapshot(m)
    return AUTH.issue(m,op,c,r.state_digest(m),d["auth_seq"]+1,p or {},"fixture_external")
def restore(r,**kwargs):
    cp=r.checkpoint();return Runtime.restore(cp,hashlib.sha256(cp).hexdigest(),config=r.config,temporal=r.temporal,verifier=AUTH.verify,**kwargs)
class Review:
    adapter_id="review-v1"
    def update(self,e,p):return TemporalReply(b"r",True,"NEEDS_REVIEW")
class Incompatible:
    adapter_id="incompatible-v1"
    def update(self,e,p):return TemporalReply(b"")
class Tests(unittest.TestCase):
    def test_healthy(self):
        r=rt();e=r.process(obs(0));self.assertEqual(e.occurrence,"HEALTHY");self.assertEqual(e.control_authority,"NONE");self.assertTrue(e.open_world_possible)
    def test_state_isolation(self):
        r=rt();before=r.state_digest("B");r.process(obs(0,a=30));self.assertEqual(r.state_digest("B"),before)
        self.assertFalse(r.snapshot("B")["fault_latched"])
    def test_context_isolation_and_continuity(self):
        r=rt();r.process(obs(0));before=r.snapshot("A")["contexts"]["high"]
        self.assertTrue(r.apply(grant(r,"LEARN",p={"shadow":[1,0]})).accepted)
        self.assertEqual(r.snapshot("A")["contexts"]["high"],before)
        e=r.process(obs(1,c="high"));self.assertEqual(e.tick,1);self.assertEqual(e.occurrence,"HEALTHY")
        self.assertEqual(r.snapshot("A")["contexts"]["low"]["shadow"],(1,0))
    def test_missing_unknown_context(self):
        r=rt();e=r.process(obs(0,c="novel"));self.assertEqual(e.occurrence,"INSUFFICIENT");self.assertNotIn("novel",r.snapshot("A")["contexts"])
    def test_no_automatic_learning(self):
        r=rt();before=r.snapshot("A")["contexts"];r.process(obs(0,a=1));self.assertEqual(r.snapshot("A")["contexts"],before)
    def test_learning_requires_external_authorization_and_scope(self):
        r=rt();r.process(obs(0));g=grant(r,"LEARN",p={"shadow":[1,0]})
        self.assertFalse(r.apply(Grant(**g.signed(),signature="0"*64)).accepted)
        self.assertTrue(r.apply(g).accepted)
        self.assertFalse(r.apply(g).accepted)  # replay
        self.assertFalse(r.apply(grant(r,"LEARN",p={"shadow":[2,0]})).accepted)  # same frame revision
        r.process(obs(1));self.assertFalse(r.apply(grant(r,"LEARN",c="high",p={"shadow":[3,-2]})).accepted)
    def test_shadow_bounds(self):
        r=rt();r.process(obs(0));self.assertFalse(r.apply(grant(r,"LEARN",p={"shadow":[3,0]})).accepted)
        self.assertTrue(r.apply(grant(r,"LEARN",p={"shadow":[1,0]})).accepted)
        r.process(obs(1));self.assertTrue(r.apply(grant(r,"LEARN",p={"shadow":[2,0]})).accepted)
        r.process(obs(2));self.assertFalse(r.apply(grant(r,"LEARN",p={"shadow":[3,0]})).accepted)
        self.assertEqual(r.snapshot("A")["contexts"]["low"]["anchor"],(0,0))
    def test_repeated_fault_no_absorption(self):
        r=rt()
        for t in range(100):
            e=r.process(obs(t,a=25));self.assertEqual(e.occurrence,"FAULT")
            self.assertFalse(r.apply(grant(r,"LEARN",p={"shadow":[1,0]})).accepted)
        m=r.snapshot("A");self.assertEqual(m["contexts"]["low"]["shadow"],(0,0));self.assertEqual(m["fault_count"],100);self.assertEqual(len(m["receipts"]),RING)
    def test_persistence_across_context_and_disappearance(self):
        r=rt();r.process(obs(0,a=25));h=r.snapshot("A")["last_fault_hash"]
        self.assertEqual(r.process(obs(1,c="high")).occurrence,"UNVERIFIED_RECOVERY")
        self.assertEqual(r.snapshot("A")["last_fault_hash"],h)
        self.assertFalse(r.apply(grant(r,"VERIFY_RECOVERY",c="high")).accepted)
    def test_known_and_unknown(self):
        r=rt();e=r.process(obs(0,a=25));self.assertEqual(e.attribution,"CANDIDATE_SET");self.assertEqual(len(e.candidates),2)
        e=r.process(obs(1,a=25,b=25));self.assertEqual(e.attribution,"UNKNOWN_DEVIATION");self.assertEqual(e.occurrence,"FAULT")
    def test_hypothesis_capacity(self):
        r=rt(config=Config(1));e=r.process(obs(0,a=25));self.assertTrue(e.capacity_exhausted);self.assertEqual(e.candidates,());self.assertEqual(e.candidate_count,2);self.assertEqual(e.occurrence,"FAULT")
    def test_missing_stale(self):
        r=rt()
        for i in range(3):self.assertEqual(r.process(obs(i,ref=None)).occurrence,"INSUFFICIENT")
        self.assertFalse(r.process(obs(3)).physical_valid)
        self.assertFalse(r.apply(grant(r,"LEARN",p={"shadow":[1,0]})).accepted)
    def test_contradiction(self):
        r=rt();e=r.process(obs(0,ref=200));self.assertEqual(e.occurrence,"CONTRADICTORY");self.assertFalse(e.physical_valid)
        self.assertEqual(r.process(obs(1)).occurrence,"CONTRADICTORY")
    def test_bad_temporal_fails_closed(self):
        r=rt(temporal=BadTemporal());e=r.process(obs(0));self.assertEqual(e.occurrence,"INSUFFICIENT");self.assertTrue(e.temporal_review)
        e=r.process(obs(1,a=25));self.assertEqual(e.occurrence,"FAULT");self.assertEqual(e.candidates,());self.assertTrue(e.fault_latched)
    def test_temporal_veto_only(self):
        r=rt(temporal=Review());e=r.process(obs(0,a=25));self.assertEqual(e.occurrence,"FAULT");self.assertEqual(e.attribution,"REVIEW_REQUIRED")
        self.assertFalse(r.apply(grant(r,"INVESTIGATE",p={"kind":"EXTERNAL_REFERENCE"})).accepted)
    def test_evidence_readonly(self):
        r=rt();e=r.process(obs(0))
        with self.assertRaises(FrozenInstanceError):e.occurrence="FAULT"
        s=r.snapshot("A");s["contexts"]["low"]["anchor"]=(100,100)
        self.assertEqual(r.snapshot("A")["contexts"]["low"]["anchor"],(0,0))
    def test_maintenance_and_recovery(self):
        r=rt();r.process(obs(0,a=25));h=r.snapshot("A")["last_fault_hash"]
        self.assertFalse(r.apply(grant(r,"RECOMMISSION",c="ALL",p={"x":[-2,2],"anchors":{"low":[0,0]}})).accepted)
        g=grant(r,"RECOMMISSION",c="ALL",p={"x":[-2,2],"anchors":{"low":[0,0],"high":[2,-2]}})
        self.assertTrue(r.apply(g).accepted);self.assertEqual(r.snapshot("A")["epoch"],1)
        for i in range(1,4):
            self.assertEqual(r.process(obs(i)).occurrence,"UNVERIFIED_RECOVERY")
            if i<3:self.assertFalse(r.apply(grant(r,"VERIFY_RECOVERY")).accepted)
        self.assertTrue(r.apply(grant(r,"VERIFY_RECOVERY")).accepted)
        self.assertEqual(r.process(obs(4)).occurrence,"HEALTHY");self.assertEqual(r.snapshot("A")["last_fault_hash"],h)
    def test_new_fault_invalidates_recovery(self):
        r=rt();r.process(obs(0,a=25))
        self.assertTrue(r.apply(grant(r,"RECOMMISSION",c="ALL",p={"x":[-2,2],"anchors":{"low":[0,0],"high":[2,-2]}})).accepted)
        r.process(obs(1,a=25))
        for i in range(2,5):r.process(obs(i))
        self.assertFalse(r.apply(grant(r,"VERIFY_RECOVERY")).accepted)
    def test_rollback_shadow_preserves_evidence(self):
        r=rt();r.process(obs(0));r.apply(grant(r,"LEARN",p={"shadow":[1,0]}));r.process(obs(1,a=25))
        before=r.snapshot("A");self.assertTrue(r.apply(grant(r,"ROLLBACK_SHADOW")).accepted)
        after=r.snapshot("A");self.assertEqual(after["contexts"]["low"]["shadow"],(0,0))
        for k in ("fault_count","fault_latched","last_fault_hash","physical","tick","epoch"):self.assertEqual(before[k],after[k])
    def test_investigation_reject_and_allow_advisory(self):
        r=rt();r.process(obs(0,a=25,interlock=False))
        self.assertFalse(r.apply(grant(r,"INVESTIGATE",p={"kind":"EXTERNAL_REFERENCE"})).accepted)
        self.assertFalse(r.apply(grant(r,"INVESTIGATE",p={"kind":"ACTIVE_PULSE"})).accepted)
        r.process(obs(1,a=25));request=r.propose("A")
        self.assertEqual(request.control_authority,"NONE")
        g=grant(r,"INVESTIGATE",p={"kind":request.kind})
        a=r.apply(g);self.assertTrue(a.accepted);self.assertEqual(a.control_authority,"NONE");self.assertFalse(r.apply(g).accepted)
    def test_raw_screen_independent(self):
        r=rt();e=r.process(obs(0,a=6000));self.assertEqual(e.occurrence,"FAULT");self.assertFalse(e.raw_screen_ok)
        self.assertFalse(r.apply(grant(r,"INVESTIGATE",p={"kind":"EXTERNAL_REFERENCE"})).accepted)
    def test_reject_stale_and_gap(self):
        r=rt();r.process(obs(0));before=r.checkpoint()
        with self.assertRaises(ValueError):r.process(obs(2))
        with self.assertRaises(ValueError):r.process(obs(0))
        self.assertEqual(before,r.checkpoint())
    def test_numerical_invalid(self):
        for bad in (float("nan"),float("inf"),True,12001):
            with self.assertRaises(ValueError):Observation("A","low",0,0,0,bad,0,True)
        self.assertEqual(step(10,-10,0,0,0,0,0,0).status,3)
        for v in ((-1,0,1,1),(1,0,0,1),(1e308,0,1,1e308),(float("nan"),0,1,1)):
            with self.assertRaises(ValueError):joseph_scalar(*v)
        p=1.
        for _ in range(1000):p,k=joseph_scalar(p,.001,.1,.75);self.assertGreaterEqual(p,0);self.assertLessEqual(k,1)
    def test_machine_capacity(self):
        with self.assertRaises(ValueError):Runtime({str(i):COM["A"] for i in range(9)})
        with self.assertRaises(ValueError):Runtime({"M":{"x":[0,0],"anchors":{str(i):[0,0] for i in range(5)}}})
    def test_checkpoint_and_external_watermark(self):
        r=rt();r.process(obs(0));c=r.checkpoint();sha=hashlib.sha256(c).hexdigest()
        self.assertEqual(restore(r).checkpoint(),c)
        with self.assertRaises(ValueError):Runtime.restore(c,"0"*64)
        with self.assertRaises(ValueError):Runtime.restore(c,sha,config=Config(1))
        with self.assertRaises(ValueError):Runtime.restore(c,sha,temporal=Incompatible())
        r.process(obs(1));wm={k:(r.snapshot(k)["revision"],r.snapshot(k)["chain"]) for k in COM}
        with self.assertRaises(ValueError):Runtime.restore(c,sha,watermarks=wm)
        self.assertEqual(restore(r,watermarks=wm).checkpoint(),r.checkpoint())
    def test_chunk_equivalence_and_replay(self):
        rng=random.Random(70307);trace=[]
        for i in range(80):
            for m in COM:trace.append(obs(i,m=m,c="high" if i%2 else "low",a=rng.choice([0,0,25]),b=0,ref=None if i%11==0 else 0))
        a=rt();full=a.process_many(trace);b=rt();got=[]
        for i in range(0,len(trace),7):
            got.extend(b.process_many(trace[i:i+7]));b=restore(b)
        self.assertEqual(tuple(got),full);self.assertEqual(a.checkpoint(),b.checkpoint())
    def test_authorized_event_replay(self):
        a=rt();b=rt()
        for i in range(7):
            self.assertEqual(a.process(obs(i)),b.process(obs(i)))
            if i==0:
                g=grant(a,"LEARN",p={"shadow":[1,0]});self.assertEqual(a.apply(g),b.apply(g))
            if i==2:
                b=restore(b)
                g=grant(a,"ROLLBACK_SHADOW");self.assertEqual(a.apply(g),b.apply(g))
        self.assertEqual(a.checkpoint(),b.checkpoint())

if __name__=="__main__":unittest.main()
