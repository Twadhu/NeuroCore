"""Preregistered small architecture trials. No motor/Fault law benchmarks."""
import argparse, ctypes as ct, hashlib, io, json, os, platform, random, statistics, subprocess, sys, tempfile, time, tracemalloc, unittest
from pathlib import Path
from collections import Counter
from mission07.kernel import step
from mission07.runtime import Runtime,Observation,FixtureAuthority,Config,MAX_CHECKPOINT
ROOT=Path(__file__).resolve().parent
PR=json.loads((ROOT/'preregistered.json').read_text())
def run(cmd,**kw):return subprocess.run(cmd,check=True,text=True,capture_output=True,**kw).stdout
def canonical(k):
    return k.status,k.lo,k.hi,k.residuals
def timed(fn,n=5):
    times=[];ret=None
    for _ in range(n):
        t=time.perf_counter();ret=fn();times.append(time.perf_counter()-t)
    return {"seconds":times,"median_seconds":statistics.median(times)},ret
class CResult(ct.Structure):
    _fields_=[(x,ct.c_int32) for x in ('status','lo','hi','mask','r1lo','r1hi','r2lo','r2hi')]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='mission07_results.json');args=parser.parse_args()
    assert hashlib.sha256((ROOT/'preregistered.json').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION_LOCK.sha256').read_text().split()[0]
    testlog=io.StringIO();suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    res=unittest.TextTestRunner(stream=testlog,verbosity=2).run(suite)
    results={'scope':PR['scope'],'preregistration_sha256':(ROOT/'PREREGISTRATION_LOCK.sha256').read_text().split()[0],
             'host':{'platform':platform.platform(),'python':sys.version,'compiler':run(['gcc','--version']).splitlines()[0],
                      'cpu':next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else platform.processor()},
             'unit_tests':{'run':res.testsRun,'failures':len(res.failures),'errors':len(res.errors),'skipped':len(res.skipped),'log':testlog.getvalue()}}
    assert res.wasSuccessful(),testlog.getvalue()
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp); c=ROOT/'c';flags=['gcc','-std=c99','-O2','-Wall','-Wextra','-Werror','-pedantic'];so=tmp/'m7.so';bench=tmp/'bench';obj=tmp/'m7.o'
        run(flags+['-shared','-fPIC',str(c/'m7_kernel.c'),'-o',str(so)])
        run(flags+[str(c/'m7_kernel.c'),str(c/'bench.c'),'-o',str(bench)])
        run(flags+['-c',str(c/'m7_kernel.c'),'-o',str(obj)])
        lib=ct.CDLL(str(so));f=lib.m7_step;f.argtypes=[ct.c_int32]*9;f.restype=CResult
        rng=random.Random(PR['heldout_integer_parity_seed']);counts=Counter();mismatches=[];cases=PR['integer_parity_cases']
        for i in range(cases):
            lo=rng.randint(-10000,10000);hi=min(10000,lo+rng.randint(0,300));u=rng.randint(-1000,1000);b1,b2=[rng.randint(-100,100) for _ in range(2)];mask=rng.randrange(8)
            if i%3==0:y0=(3*lo)//4+u+rng.randint(-1,2)
            else:y0=rng.randint(-12000,12000)
            y1,y2=y0+b1+rng.randint(-90,90),y0+b2+rng.randint(-90,90)
            if i%11==0:lo=2147483647
            if i%13==0:y1=-2147483648;mask|=2
            vals=tuple(v if mask&(1<<j) else None for j,v in enumerate((y0,y1,y2)))
            p=step(lo,hi,u,*vals,b1,b2);q=f(lo,hi,u,mask,y0,y1,y2,b1,b2);counts[p.status]+=1
            cr=(q.status,q.lo,q.hi,(None if not q.mask&2 else (q.r1lo,q.r1hi),None if not q.mask&4 else (q.r2lo,q.r2hi)))
            if canonical(p)!=cr:mismatches.append({'case':i,'inputs':[lo,hi,u,mask,y0,y1,y2,b1,b2],'py':canonical(p),'c':cr})
        # Independent host benchmark; no conversion of host time into hardware timing.
        n=200000;cbench=[json.loads(run([str(bench),str(n)])) for _ in range(PR['host_timing_repeats'])]
        def pythonbench():
            s=0
            for i in range(n):
                u=i%41-20;y=u+i%5-2;k=step(-8,8,u,None if i%17==0 else y,y+(15 if i%13==0 else 0),y,0,0)
                s+=k.status+k.lo+k.hi+sum(sum(r) for r in k.residuals if r is not None)
            return s
        ptime,pcheck=timed(pythonbench)
        ub=tmp/'ubsan';run(flags+['-fsanitize=undefined','-fno-sanitize-recover=all',str(c/'m7_kernel.c'),str(c/'bench.c'),'-o',str(ub)])
        ubres=json.loads(run([str(ub),str(n)]))
        results['integer_parity']={'cases':cases,'seed':PR['heldout_integer_parity_seed'],'statuses':dict(counts),'mismatch_count':len(mismatches),'mismatches':mismatches[:20]}
        results['host_kernel']={'frames_per_repeat':n,'c_cpu_seconds':[x['cpu_seconds'] for x in cbench],'c_median_cpu_seconds':statistics.median(x['cpu_seconds'] for x in cbench),'python_wall':ptime,'checksum_python':pcheck,'checksums_c':[x['checksum'] for x in cbench],'ubsan_benchmark':ubres,'object_size_tool':run(['size',str(obj)]),'result_struct_bytes':ct.sizeof(CResult),'timing_note':'C process CPU time vs Python elapsed wall time; not a matched acceleration factor or WCET. UBSan only on benchmark workload.'}
    rng=random.Random(PR['ablation_seed']);N=PR['ablation_frames']
    # Matched readers consume identical authoritative output; replicated alternative repeats exact same work.
    workload=[(-8,8,rng.randrange(-5,6),0,rng.randrange(-20,21),0,0,0) for _ in range(N)]
    def shared():
        return tuple((k,k,k) for k in (canonical(step(*v)) for v in workload))
    def replicated():
        return tuple(tuple(canonical(step(*v)) for _ in range(3)) for v in workload)
    st,s=timed(shared);mt,m=timed(replicated)
    results['shared_state_ablation']={'frames':N,'readers':3,'shared_kernel_calls':N,'replicated_kernel_calls':3*N,'identical_outputs':s==m,'shared':st,'replicated':mt,'scope':'Matched numerical subpath only; identical initial interval supplied. Not a whole-system speedup.'}
    auth=FixtureAuthority(b'fixture-only-mission07-key!!')
    com={'A':{'x':(-2,2),'anchors':{'low':(0,0),'high':(2,-2)}}}
    r=Runtime(com,verifier=auth.verify);ungated=0;naive_faults=0;naive_first_hidden=None;protected_faults=0;denied=0
    for i in range(100):
        e=r.process(Observation('A','low',i,0,0,25,0))
        protected_faults+=e.occurrence=='FAULT'
        g=auth.issue('A','LEARN','low',r.state_digest('A'),r.snapshot('A')['auth_seq']+1,{'shadow':[1,0]},'fixture')
        denied+=not r.apply(g).accepted
        if abs(25-ungated)>=9:naive_faults+=1
        elif naive_first_hidden is None:naive_first_hidden=i
        ungated+=max(-1,min(1,25-ungated))
    results['protected_memory_ablation']={'frames':100,'protected_fault_frames':protected_faults,'denied_learning':denied,'anchor_final':r.snapshot('A')['contexts']['low']['anchor'],'shadow_final':r.snapshot('A')['contexts']['low']['shadow'],'naive_comparator_fault_frames':naive_faults,'naive_comparator_final_offset':ungated,'naive_first_hidden_frame_zero_based':naive_first_hidden,'scope':'Demonstration of the failure mode of an unrestricted point-reference update, not a matched diagnostic accuracy comparison.'}
    trace=[Observation('A','low' if i%2==0 else 'high',i,0,0,(0 if i%2==0 else 2)+(25 if i%11==0 else 0),0 if i%2==0 else -2) for i in range(N)]
    def stream():
        r=Runtime(com)
        for o in trace:r.process(o)
        return r.checkpoint()
    fullt,cp=timed(stream)
    tracemalloc.start();cp2=stream();current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    maxcom={f'm{i}':{'x':(-2,2),'anchors':{f'c{j}':(j,-j) for j in range(4)}} for i in range(8)}
    bounded=Runtime(maxcom)
    for t in range(12):
        for m in maxcom:
            j=t%4;bounded.process(Observation(m,f'c{j}',t,0,0,j,-j))
    results['runtime_host']={'frames':N,'wall':fullt,'checkpoint_bytes_single':len(cp),'repeat_deterministic':cp==cp2,'python_tracemalloc_peak_bytes':peak,'tracemalloc_current_bytes':current,'filled_capacity_checkpoint_bytes':len(bounded.checkpoint()),'checkpoint_limit_bytes':MAX_CHECKPOINT,'receipt_slots_per_machine':8,'note':'tracemalloc excludes interpreter/native allocations; not static C memory.'}
    checks={'tests':res.wasSuccessful(),'parity':not mismatches,'checksum':all(x['checksum']==pcheck for x in cbench) and ubres['checksum']==pcheck,'shared_equal':results['shared_state_ablation']['identical_outputs'],'protected':protected_faults==100 and denied==100,'bounded_checkpoint':len(bounded.checkpoint())<=MAX_CHECKPOINT,'replay':cp==cp2}
    results['acceptance']={'checks':checks,'passed':all(checks.values()),'not_tested':['real motors','physical investigations','Mission 06 temporal laws','MCU/FPGA/ASIC','general fault identifiability','production authorization']}
    Path(args.output).write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'checks':checks,'tests':results['unit_tests']['run'],'parity':results['integer_parity'],'shared':results['shared_state_ablation'],'protected':results['protected_memory_ablation'],'runtime':results['runtime_host'],'host_kernel':results['host_kernel']},indent=2))
    if not all(checks.values()):raise SystemExit(1)
if __name__=='__main__':main()
