#!/usr/bin/env python3
"""R15 diagnostic: full fast / full mailbox / fixed partial / full fast.
No ROI scoring; divergence between different execution regimes is evidence.
"""
import argparse
from array import array
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

spec=importlib.util.spec_from_file_location('r14',Path(__file__).with_name('r14-campaign.py'))
r14=importlib.util.module_from_spec(spec);spec.loader.exec_module(r14)
r6=r14.r6; residency=r14.r15


def workload(sig):
    return {pp:[(s['input_sha256'],s['tokens']) for s in samples] for pp,samples in sig.items()}


def raw_rows(path,nv,rows):
    with path.open('rb') as f:
        for _ in range(rows):
            b=f.read(4*nv)
            r6.require(len(b)==4*nv,'truncated logits')
            yield b
        r6.require(not f.read(1),'oversized logits')


def repeat_rows(path,nv,tg,reps,expected_sha=None):
    stamp=r14.stat_identity([path]); digest=hashlib.sha256(); hashes=[]
    for b in raw_rows(path,nv,(tg+1)*reps):
        digest.update(b); hashes.append(hashlib.sha256(b).hexdigest())
    r6.require(r14.stat_identity([path])==stamp and (expected_sha is None or digest.hexdigest()==expected_sha), 'raw evidence changed during repeat verification')
    r6.require(all(hashes[i:i+tg+1]==hashes[:tg+1] for i in range(0,len(hashes),tg+1)), 'within-arm FP32 repeat divergence')


def differences(a,b,nv,tg,reps,expected_sha=None):
    rows=(tg+1)*reps; out=[]; da=hashlib.sha256(); db=hashlib.sha256()
    for i,(x,y) in enumerate(zip(raw_rows(a,nv,rows),raw_rows(b,nv,rows),strict=True)):
        da.update(x);db.update(y)
        if x==y:
            out.append(dict(rep=i//(tg+1),step=i%(tg+1),different_bits=0,max_abs=0.0));continue
        u=array('f');v=array('f');u.frombytes(x);v.frombytes(y)
        if sys.byteorder!='little':u.byteswap();v.byteswap()
        r6.require(all(map(math.isfinite,u)) and all(map(math.isfinite,v)), 'nonfinite logits')
        xu=array('I');yu=array('I');xu.frombytes(x);yu.frombytes(y)
        r6.require(xu.itemsize==4 and len(xu)==nv,'unsupported representation')
        out.append(dict(rep=i//(tg+1),step=i%(tg+1),different_bits=sum(a!=b for a,b in zip(xu,yu)),max_abs=max(abs(a-b) for a,b in zip(u,v))))
    r6.require(expected_sha is None or (da.hexdigest(),db.hexdigest())==expected_sha, 'raw evidence changed during comparison')
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--bin',type=Path,default=r6.DEFAULT_BIN)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--ctx',type=int,default=8192);p.add_argument('--pp',type=int,default=512)
    p.add_argument('--tg',type=int,default=32);p.add_argument('--reps',type=int,default=2)
    p.add_argument('--threads',type=int,choices=(4,6,8,16),default=6);p.add_argument('--chunk',type=int,choices=(128,256,512,1024),default=512)
    p.add_argument('--iq-tile',type=int,choices=(0,32,64),default=0)
    p.add_argument('--partial-mb',type=int,help='explicit pool budget MiB, below full residency; no implicit fallback')
    p.add_argument('--pool-mb',type=int,choices=(512,1024,2048),default=2048)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--allocation-only',action='store_true',help='full residency with 2048 / selected cap / 2048; diagnostic quality, not scored')
    modes.add_argument('--full-only',action='store_true',help='probe a single cap even if the 2048 MiB reference cannot load')
    p.add_argument('--timeout',type=int,default=7200);p.add_argument('--min-ram-mb',type=int,default=1024)
    a=p.parse_args();r6.require(a.pp >= 32, 'R15 requires batched prefill (pp >= fixed short threshold 32)');r6.require((a.full_only and a.partial_mb is None) or (a.allocation_only and a.pool_mb!=2048 and a.partial_mb is None) or (not a.full_only and not a.allocation_only and a.partial_mb is not None and a.partial_mb>0),'select partial budget or a nondefault allocation-only cap')
    s=r6.settings_ok(dict(ctx=a.ctx,pp=[a.pp],tg=a.tg,reps=a.reps,timeout=a.timeout,min_ram_mb=a.min_ram_mb,kv='q8'))
    k=r6.knobs_ok({**r6.BASE,'threads':a.threads,'chunk':a.chunk});session=r6.Session(a.model,a.bin,s,a.out);runs=[];artifacts=[]
    try:
        paths=[*r6.model_files(a.model),session.binary,a.corpus];stamp=r14.stat_identity(paths)
        ident=r6.identity(a.model,a.bin);corpus=r6.file_id(a.corpus)
        r6.require(r14.stat_identity(paths)==stamp,'inputs changed during initial identity')
        identity_path=session.out/'identity.json'
        r6.atomic_json(identity_path,dict(environment=ident,corpus=corpus,settings=s,knobs=k,iq_tile=a.iq_tile,pool_mb=a.pool_mb,partial_mb=a.partial_mb))
        artifacts.append(r14.evidence_bytes(identity_path)[1])
        def inputs_ok():
            r6.require(r14.stat_identity(paths)==stamp and r6.file_id(a.corpus)==corpus,'inputs changed')
        arms=(('full',a.pool_mb),) if a.full_only else (('full',2048),('full',a.pool_mb),('full',2048)) if a.allocation_only else tuple((mode,a.pool_mb) for mode in ('full','mailbox','partial','full'))
        for i,(mode,cap) in enumerate(arms,1):
            stem=f'{i}-{mode}';log=session.out/(stem+'.log');result=session.out/(stem+'.json');dump=session.out/(stem+'.bin')
            flags=dict(STRATA_PS5_R13_MEM_TRACE='1',STRATA_PS5_R15_RESIDENCY=mode,STRATA_PS5_R15_POOL_MB=str(cap),STRATA_PS5_R11_IQ32='1',STRATA_PS5_R12_IQ_INT_TILE=str(a.iq_tile),STRATA_PS5_R13_LUT='off',STRATA_PS5_R14_DENSE_TILE='0',STRATA_PS5_R14_DENSE_TYPE='both',STRATA_PS5_R14_TRACE='1')
            if mode=='partial':flags['STRATA_EXPERT_MB']=str(a.partial_mb)
            env=r6.child_env(k);env.update(flags)
            cmd=[str(session.binary),'bench',*r6.engine_args(a.model,k,s),'--pp',str(a.pp),'--tg',str(a.tg),'--reps',str(a.reps),'--prompt-file',str(a.corpus.resolve()),'--fixed-decode','--fixed-logits',str(dump),'--json-out',str(result)]
            request_path=session.out/(stem+'-request.json')
            r6.atomic_json(request_path,dict(cmd=cmd,flags=flags));artifacts.append(r14.evidence_bytes(request_path)[1]);print(stem,flush=True)
            inputs_ok();mem=residency.run_child(r6,cmd,env,log,a.timeout,a.min_ram_mb);inputs_ok()
            raw,proof=r14.evidence_bytes(log);artifacts.append(proof);text=raw.decode(errors='replace');ev=r6.evidence(text,k);r14.check_marks(text,0,'both',a.iq_tile)
            res=residency.validate(text,mode,pool_mb=cap,partial_mb=a.partial_mb if mode=='partial' else None,expected_work=residency.fixed_work(s))
            raw,proof=r14.evidence_bytes(result);artifacts.append(proof)
            _,sig,nv,rows=r14.fixed_record(json.loads(raw),k,s,a.model,'fixed_logits')
            dump_stamp=r14.stat_identity([dump])
            r14.match(sig,sig);sha=r14.check_raw(dump,sig,nv,rows);repeat_rows(dump,nv,a.tg,a.reps,sha)
            artifacts.append((dump,dump_stamp,sha))
            checked=dict(stem=stem,residency=res,evidence=ev,memory=mem,vocab=nv,signatures=sig,sha256=sha)
            checked_path=session.out/(stem+'-checked.json')
            r6.atomic_json(checked_path,checked);artifacts.append(r14.evidence_bytes(checked_path)[1]);runs.append((checked,dump))
            if i>1:
                ref=runs[0][0];r6.require(nv==ref['vocab'] and workload(sig)==workload(ref['signatures']), 'different prompt or continuation')
                residency.require(res['topology_sha256']==ref['residency']['topology_sha256'] and res['counters']['top_k']==ref['residency']['counters']['top_k'], 'model expert topology changed')
            if mode=='mailbox':r6.require(res['placement_sha256']==runs[0][0]['residency']['placement_sha256'],'mailbox control changed placement')
        for checked,dump in runs:
            r6.require(r6.digest(dump)==checked['sha256'],'raw evidence changed after validation')
        first,last=runs[0][0],runs[-1][0]
        residency.same(first['residency'],last['residency']);r6.require(first['sha256']==last['sha256'],'full controls not repeatable')
        comparisons={}
        for run,dump in runs[1:-1]:
            baseline=runs[0][1];before=r14.stat_identity([baseline,dump])
            r6.require(r6.digest(baseline)==first['sha256'] and r6.digest(dump)==run['sha256'],'raw evidence changed')
            rows=differences(baseline,dump,run['vocab'],a.tg,a.reps,(first['sha256'],run['sha256']))
            r6.require(r14.stat_identity([baseline,dump])==before,'raw evidence changed during comparison')
            comparisons[run['stem']]=dict(bitwise_identical=first['sha256']==run['sha256'],rows=rows,
                first_different_step=next((r['step'] for r in rows if r['different_bits']),None),
                argmax_changes=[dict(rep=i,steps=[j for j,(x,y) in enumerate(zip([sa['top5'][0][0],*sa['predictions']],[sb['top5'][0][0],*sb['predictions']])) if x!=y]) for i,(sa,sb) in enumerate(zip(first['signatures'][a.pp],run['signatures'][a.pp]))])
        if a.allocation_only:
            candidate=runs[1][0]
            r6.require(candidate['residency']['resident']==first['residency']['resident'] and candidate['residency']['placement_sha256']!=first['residency']['placement_sha256'],'pool geometry did not change or lost experts')
            r6.require(candidate['sha256']==first['sha256'],'pool geometry changed FP32 outputs')
        inputs_ok();r6.require(r6.identity(a.model,a.bin)==ident,'environment changed');inputs_ok()
        r14.verify_evidence(artifacts)
        r6.atomic_json(session.out/'summary.json',dict(validated=True,scored=False,allocation_only=a.allocation_only,full_only=a.full_only,cross_geometry_validated=a.allocation_only,production_promotion=False,comparisons=comparisons,runs=[x for x,_ in runs],artifact_sha256={path.name:sha for path,_,sha in artifacts}))
        return 0
    except (r6.Reject,ValueError,KeyError,TypeError,OSError,IndexError,OverflowError,subprocess.SubprocessError) as exc:
        r6.atomic_json(session.out/'summary.json',dict(validated=False,scored=False,error=str(exc),status=residency.status(exc),runs=[x for x,_ in runs]));print(f'REJECT: {exc}',file=sys.stderr);return 1


if __name__=='__main__':sys.exit(main())
