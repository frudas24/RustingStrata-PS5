#!/usr/bin/env python3
"""Adversarial offline checks for R15; no simulated results claimed as GPU runs."""
import copy
import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('causal',HERE/'r15-causal.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
r=c.residency


SLOT = 200 << 20
PARTIAL_MB = 600

def evidence(mode='full'):
    full=mode!='partial'
    p=dict(mode=mode,resident=4 if full else 3,total=4,fast=mode=='full',pools=[[SLOT,SLOT*(4 if full else 3),4 if full else 3]],layers=[dict(pool=0,slots=[0,1]),dict(pool=0,slots=[2,3 if full else -1])])
    e=dict(placement=copy.deepcopy(p),hits=16 if full else 14,misses=0 if full else 2,swaps=0,mailbox_writes=0 if mode=='full' else 2,mailbox_reads=0 if mode=='full' else 8,staged_prefill_experts=0 if full else 3,cpu_prefill_experts=0,cpu_decode_pairs=0 if full else 2,worker_resumes=0,prefill_pairs=256,decode_tokens=4,top_k=2)
    return p,e


def plan(mode='full',cap=2048):
    return dict(mode=mode,budget_bytes=(PARTIAL_MB<<20) if mode=='partial' else 4*SLOT,
                full_bytes=4*SLOT,pool_cap_bytes=cap<<20,pools=[[SLOT,2],[SLOT,2]] if cap==512 else [[SLOT,4]])

def log(p,e,allocation=None):
    return 'r15_alloc_plan,'+json.dumps(allocation if allocation is not None else plan(p['mode']))+'\nr15_residency_start,'+json.dumps(p)+'\nr15_residency_end,'+json.dumps(e)+'\n'

def validate(text,mode,**kw):
    return r.validate(text,mode,partial_mb=PARTIAL_MB if mode=='partial' else None,**kw)


class Residency(unittest.TestCase):
    def test_three_regimes(self):
        results={m:validate(log(*evidence(m)),m) for m in ('full','mailbox','partial')}
        self.assertEqual(results['full']['placement_sha256'],results['mailbox']['placement_sha256'])
        self.assertNotEqual(results['full']['placement_sha256'],results['partial']['placement_sha256'])
        with self.assertRaises(ValueError):r.same(results['full'],results['mailbox'])
        with self.assertRaises(ValueError):r.same(results['full'],results['partial'])

    def test_mutations(self):
        mutations=[lambda p:p.update(resident=True),lambda p:p.update(total=5),lambda p:p.update(fast=False),lambda p:p.update(mode='mailbox'),lambda p:p['pools'][0].__setitem__(1,511),lambda p:p['pools'][0].__setitem__(0,0),lambda p:p['layers'][1]['slots'].__setitem__(0,1),lambda p:p['layers'][1]['slots'].__setitem__(0,-2),lambda p:p['layers'][1].update(pool=1),lambda p:p['layers'][1]['slots'].__setitem__(0,4),lambda p:p['layers'][1]['slots'].__setitem__(0,True),lambda p:p['layers'].pop()]
        for edit in mutations:
            p,e=evidence();edit(p);e['placement']=copy.deepcopy(p)
            with self.assertRaises(ValueError):r.validate(log(p,e),'full')
        for k in ('swaps','misses','mailbox_reads','mailbox_writes','staged_prefill_experts','cpu_prefill_experts','cpu_decode_pairs','worker_resumes'):
            p,e=evidence();e[k]=1
            with self.assertRaises(ValueError):r.validate(log(p,e),'full')
        for mode in ('partial','mailbox'):
            for key in ('mailbox_reads','mailbox_writes')+ (('misses','staged_prefill_experts','cpu_decode_pairs') if mode=='partial' else ()):
                p,e=evidence(mode);e[key]=0
                with self.assertRaises(ValueError):validate(log(p,e),mode)

    def test_plan_mutations(self):
        p,e=evidence()
        for field,value in [('pool_cap_bytes',512<<20),('budget_bytes',1),('full_bytes',4*SLOT+1),('mode','mailbox'),('pools',[[SLOT,3]]),('pools',[[SLOT+1,4]])]:
            bad=plan();bad[field]=value
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):r.validate(log(p,e,bad),'full')
        with self.assertRaises(ValueError):r.validate(log(p,e),'full',pool_mb=512)
        p,e=evidence('partial')
        with self.assertRaises(ValueError):r.validate(log(p,e),'partial',partial_mb=PARTIAL_MB+1)
        p,e=evidence();p['pools']=[[SLOT,2*SLOT,2],[SLOT,2*SLOT,2]];p['layers'][1]=dict(pool=1,slots=[0,1]);e['placement']=copy.deepcopy(p)
        self.assertEqual(r.validate(log(p,e,plan(cap=512)),'full',pool_mb=512)['topology_sha256'],r.topology_hash(evidence()[0]))
        # The same layout under cap=2048 must be rejected: it should have coalesced.
        bad=plan();bad['pools']=[[SLOT,2],[SLOT,2]]
        with self.assertRaisesRegex(ValueError,'grouping'):r.validate(log(p,e,bad),'full')

    def test_empty_partial_pool_and_rounded_slots(self):
        # Two different whole-layer slot sizes: a small budget can round one pool to zero slots.
        # A positive total resident count is still required; no fake resident in the empty pool.
        p=dict(mode='partial',resident=1,total=4,fast=False,pools=[[1<<20,0,0],[2<<20,2<<20,1]],layers=[dict(pool=0,slots=[-1,-1]),dict(pool=1,slots=[0,-1])])
        # With the runtime's proportional formula and equal pool counts, unequal rounded counts
        # would be impossible; reject this seemingly plausible placement.
        e=evidence('partial')[1];e['placement']=copy.deepcopy(p)
        alloc=dict(mode='partial',budget_bytes=3<<20,full_bytes=6<<20,pool_cap_bytes=2048<<20,pools=[[1<<20,2],[2<<20,2]])
        with self.assertRaises(ValueError):r.validate(log(p,e,alloc),'partial',partial_mb=3)
        # Different pool sizes (two layers in pool 1) do permit zero versus one slot.
        p['total']=6;p['pools'][1]=[2<<20,2<<20,1];p['layers'].append(dict(pool=1,slots=[-1,-1]));e['placement']=copy.deepcopy(p)
        alloc.update(full_bytes=10<<20,pools=[[1<<20,2],[2<<20,4]])
        e.update(hits=22,prefill_pairs=384)
        self.assertEqual(r.validate(log(p,e,alloc),'partial',partial_mb=3)['resident'],1)

    def test_exact_work_coverage(self):
        p,e=evidence('mailbox')
        r.validate(log(p,e),'mailbox',expected_work=(64,4))
        for changes in (dict(hits=12), dict(decode_tokens=3,hits=12), dict(prefill_pairs=252),
                        dict(mailbox_reads=7),dict(top_k=1,hits=8,prefill_pairs=128)):
            bad={**e,**changes}
            # A different but internally consistent top-k is checked across arms, not by the per-arm workload.
            if changes.get('top_k')==1:
                other=r.validate(log(p,bad),'mailbox',expected_work=(64,4))
                with self.assertRaises(ValueError):r.same(r.validate(log(p,e),'mailbox'),other)
            else:
                with self.assertRaises(ValueError):r.validate(log(p,bad),'mailbox',expected_work=(64,4))
        self.assertEqual(r.fixed_work(dict(pp=[16,32,512],tg=3,reps=2)),(1088,50))
        with self.assertRaisesRegex(ValueError,'retirement'):
            r.validate('Vulkan buffer retirement failed;','full')

    def test_raw_rechecks_bound_to_verified_digest(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b';x=struct.pack('<3f',1,2,0.);y=struct.pack('<3f',1,2,-0.)
            a.write_bytes(x*4);b.write_bytes(x*4);sha=hashlib.sha256(x*4).hexdigest()
            c.repeat_rows(a,3,1,2,sha)
            c.differences(a,b,3,1,2,(sha,sha))
            b.write_bytes(y*4)
            with self.assertRaisesRegex(c.r6.Reject,'raw evidence changed'):c.repeat_rows(b,3,1,2,sha)
            with self.assertRaisesRegex(c.r6.Reject,'raw evidence changed'):c.differences(a,b,3,1,2,(sha,sha))

    def test_duplicate_residency_json_keys(self):
        p,e=evidence();good=log(p,e)
        for a,b in [('"resident": 4','"resident": 3, "resident": 4'),
                    ('"pool": 0','"pool": 1, "pool": 0'),
                    ('"hits": 16','"hits": 1, "hits": 16')]:
            bad=good.replace(a,b,1)
            self.assertNotEqual(bad,good)
            with self.assertRaisesRegex(ValueError,'duplicate JSON key'):r.validate(bad,'full')

    def test_strict_raw_repetition_and_final_evidence(self):
        import math
        lse=math.log(sum(math.exp(x) for x in range(5)))
        sample=dict(top5=[[i,4-i-lse] for i in range(5)],predictions=[0])
        sig={32:[sample,sample]};x=struct.pack('<5f',4,3,2,1,0.);y=struct.pack('<5f',4,3,2,1,-0.)
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b';a.write_bytes(x*2+y*2);b.write_bytes(a.read_bytes())
            # Legacy whole-arm equality can accept identical but unstable repetitions.
            self.assertEqual(c.r14.check_raw(a,sig,5,4),c.r14.check_raw(b,sig,5,4))
            with self.assertRaisesRegex(c.r6.Reject,'within-arm FP32 repeat divergence'):
                c.r14.check_raw(a,sig,5,4,repeat_identical=True)
            a.write_bytes(x*4);raw,proof=c.r14.evidence_bytes(a)
            self.assertEqual(c.r14.check_raw(a,sig,5,4,repeat_identical=True),proof[2]);self.assertEqual(raw,x*4)
            c.r14.verify_evidence([proof]);a.write_bytes(y*4)
            with self.assertRaisesRegex(c.r6.Reject,'evidence changed after validation'):c.r14.verify_evidence([proof])

    def test_placement_drift(self):
        p,e=evidence();e['placement']['layers'][0]['slots'].reverse()
        with self.assertRaisesRegex(ValueError,'placement changed'):r.validate(log(p,e),'full')
        e['placement']=copy.deepcopy(p);a=r.validate(log(p,e),'full')
        p['layers'][0]['slots'].reverse();e['placement']=copy.deepcopy(p);b=r.validate(log(p,e),'full')
        with self.assertRaises(ValueError):r.same(a,b)

    def test_missing_duplicate_and_retirement(self):
        p,e=evidence();good=log(p,e)
        for bad in ('',good+good,good.splitlines()[0],good+'Vulkan buffer retirement failed;'):
            with self.assertRaises(ValueError):r.validate(bad,'full')

    def test_fp32_comparator(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b';x=struct.pack('<3f',1,2,0.);y=struct.pack('<3f',1,2,-0.);z=struct.pack('<3f',1,4,0.)
            a.write_bytes(x*4);b.write_bytes((y+z)*2)
            c.repeat_rows(a,3,1,2);c.repeat_rows(b,3,1,2)
            rows=c.differences(a,b,3,1,2)
            self.assertEqual([(x['different_bits'],x['max_abs']) for x in rows],[(1,0.0),(1,2.0)]*2)
            b.write_bytes(y+z+x+x)
            with self.assertRaises(c.r6.Reject):c.repeat_rows(b,3,1,2)
            b.write_bytes(x*3)
            with self.assertRaises(c.r6.Reject):c.differences(a,b,3,1,2)

    def test_workload_separates_predictions(self):
        a={512:[dict(input_sha256='a',tokens=[1,2],predictions=[3,4])]}
        b=copy.deepcopy(a);b[512][0]['predictions'][0]=5
        self.assertEqual(c.workload(a),c.workload(b));b[512][0]['tokens'][0]=9
        self.assertNotEqual(c.workload(a),c.workload(b))

    def test_causal_mock(self):
        # Exercise the real CLI orchestration and gate. Model and results are synthetic.
        r6=c.r6; r14=c.r14
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); model=root/'model.gguf';binary=root/'bin';corpus=root/'corpus';out=root/'out'
            for path in (model,binary,corpus):path.write_bytes(b'x')
            def run(cmd,env,path,*_):
                mode=env['STRATA_PS5_R15_RESIDENCY'];iq=int(env['STRATA_PS5_R12_IQ_INT_TILE']);p,e=evidence(mode)
                e.update(decode_tokens=2,hits=8-e['misses'],mailbox_reads=0 if mode=='full' else 4)
                if env['STRATA_PS5_R15_POOL_MB']=='512' and mode=='full':
                    p['pools']=[[SLOT,2*SLOT,2],[SLOT,2*SLOT,2]];p['layers'][1]=dict(pool=1,slots=[0,1]);e['placement']=copy.deepcopy(p)
                marks=r14.dense_marks(0,'both')|r14.r13.expected(iq,'off')
                path.write_text(log(p,e,plan(mode,int(env['STRATA_PS5_R15_POOL_MB'])))+''.join(f'PS5 R6 exercised: {m}\n' for m in marks))
                raw=[4.,3.,2.,1.,0.];base=struct.pack('<5f',*raw);changed=struct.pack('<5f',3.,4.,2.,1.,0.) if mode=='partial' else base
                Path(cmd[cmd.index('--fixed-logits')+1]).write_bytes((base+changed)*2)
                import math
                lse=math.log(sum(math.exp(x) for x in raw));sample=dict(top5=[[i,4-i-lse] for i in range(5)],tokens=[1],predictions=[1 if mode=='partial' else 0],stopped=False)
                stat=dict(min=100,mean=100,max=100)
                rec=dict(schema='strata.bench.v1',backend='vulkan',device=[0],model=dict(path=str(model)),ctx=8192,chunk=512,kv='q8',kv_k='q8',kv_v='q8',drafts=dict(made=0,accepted=0),mtp=0,tg=1,reps=2,r14_decode='fixed_logits',r14_vocab=5,r14_logit_rows=4,results=[dict(pp=32,prefill_tok_s=stat,decode_tok_s=stat)],r6=dict(threads=6,short=32,rows=[dict(pp=32,input_ids=[1,2]*16,continuation_ids=[1],samples=[sample,sample])]))
                Path(cmd[cmd.index('--json-out')+1]).write_text(json.dumps(rec));return {}
            argv=['r15','--model',str(model),'--bin',str(binary),'--corpus',str(corpus),'--out',str(out),'--pp','32','--tg','1','--partial-mb',str(PARTIAL_MB)]
            with patch.object(sys,'argv',argv),patch.object(r6,'identity',return_value={'test':True}),patch.object(r6,'evidence',return_value={}),patch.object(r6,'run_child',side_effect=run):
                self.assertEqual(c.main(),0)
            result=json.loads((out/'summary.json').read_text());self.assertTrue(result['validated']);self.assertFalse(result['scored'])
            self.assertEqual(result['artifact_sha256']['1-full.bin'],c.r6.digest(out/'1-full.bin'))
            self.assertTrue(result['comparisons']['2-mailbox']['bitwise_identical']);self.assertEqual(result['comparisons']['3-partial']['first_different_step'],1)
            self.assertEqual(result['comparisons']['3-partial']['argmax_changes'][0]['steps'],[1])
            # Mutate an already validated JSON on the final identity call. The
            # campaign must not certify evidence different from the inspected bytes.
            mutated=root/'mutated';args=argv.copy();args[args.index('--out')+1]=str(mutated)
            calls=0
            def mutate_identity(*_):
                nonlocal calls
                calls+=1
                if calls==2:
                    path=mutated/'1-full.json';path.write_bytes(path.read_bytes()+b' ')
                return {'test':True}
            with patch.object(sys,'argv',args),patch.object(r6,'identity',side_effect=mutate_identity),patch.object(r6,'evidence',return_value={}),patch.object(r6,'run_child',side_effect=run):
                self.assertEqual(c.main(),1)
            self.assertIn('evidence changed after validation',json.loads((mutated/'summary.json').read_text())['error'])
            for mode in ('--allocation-only','--full-only'):
                dest=root/mode[2:];newargv=argv[:-2].copy();newargv[newargv.index('--out')+1]=str(dest)
                newargv.extend([mode,'--pool-mb','512'])
                with patch.object(sys,'argv',newargv),patch.object(r6,'identity',return_value={'test':True}),patch.object(r6,'evidence',return_value={}),patch.object(r6,'run_child',side_effect=run):
                    self.assertEqual(c.main(),0)
                result=json.loads((dest/'summary.json').read_text());self.assertTrue(result['validated']);self.assertEqual(result['cross_geometry_validated'],mode=='--allocation-only')
                self.assertEqual(len(result['runs']),3 if mode=='--allocation-only' else 1)

    def test_strict_r14_campaign_and_cross_reference(self):
        r6=c.r6; r14=c.r14
        spec=importlib.util.spec_from_file_location('r14_fixture',HERE/'check-r14.py')
        fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);model=root/'model';binary=root/'engine'
            model.write_bytes(b'model');binary.write_bytes(b'engine')
            def child(cmd,env,path,*_):
                tile=int(env['STRATA_PS5_R14_DENSE_TILE']);iq=int(env['STRATA_PS5_R12_IQ_INT_TILE'])
                self.assertEqual(env['STRATA_PS5_R15_RESIDENCY'],'full')
                self.assertEqual(env['STRATA_PS5_R15_POOL_MB'],'512')
                p,e=evidence();p['pools']=[[SLOT,2*SLOT,2],[SLOT,2*SLOT,2]];p['layers'][1]=dict(pool=1,slots=[0,1]);e['placement']=copy.deepcopy(p)
                e['prefill_pairs']=65024*2*4
                path.write_text('PS5 profile: GTT true, mapped upload true\nPS5 fresh weights: mapped 1 bytes, staged 1 bytes\n'+log(p,e,plan(cap=512))+fixture.text(r14.dense_marks(tile,'both')|r14.r13.expected(iq,'off')))
                rec=fixture.record();rec['model']['path']=str(model)
                rate=115 if tile else 100;rec['results'][0]['prefill_tok_s']=dict(min=rate,mean=rate,max=rate)
                if '--fixed-logits' in cmd:
                    rec.update(r14_decode='fixed_logits',r14_logit_rows=6)
                    Path(cmd[cmd.index('--fixed-logits')+1]).write_bytes(struct.pack('<5f',4.,3.,2.,1.,0.)*6)
                Path(cmd[cmd.index('--json-out')+1]).write_text(json.dumps(rec));return {}
            argv=['r14','--model',str(model),'--bin',str(binary),'--tile','64','--ctx','65536','--pp','65024','--tg','2','--reps','2','--require-full-residency','--r15-pool-mb','512']
            with patch.object(r6,'identity',return_value={'mock':True}),patch.object(r6,'run_child',side_effect=child):
                with patch.object(sys,'argv',argv+['--mode','bench','--out',str(root/'bench')]):self.assertEqual(r14.main(),0)
                with patch.object(sys,'argv',argv+['--mode','quality','--bench-reference',str(root/'bench'),'--out',str(root/'quality')]):self.assertEqual(r14.main(),0)
                summary=json.loads((root/'quality'/'summary.json').read_text());self.assertTrue(summary['greedy_cross_validated'])
                self.assertEqual(summary['artifact_sha256']['prose-1-tile0-iq64.bin'],r6.digest(root/'quality'/'prose-1-tile0-iq64.bin'))
                def unstable_child(cmd,env,path,*args):
                    result=child(cmd,env,path,*args)
                    if '--fixed-logits' in cmd:
                        dump=Path(cmd[cmd.index('--fixed-logits')+1]);raw=dump.read_bytes()
                        dump.write_bytes(raw[:-4]+struct.pack('<f',-0.))
                    return result
                with patch.object(r6,'run_child',side_effect=unstable_child):
                    with patch.object(sys,'argv',argv+['--mode','quality','--out',str(root/'unstable')]):self.assertEqual(r14.main(),1)
                self.assertIn('within-arm FP32 repeat divergence',json.loads((root/'unstable'/'summary.json').read_text())['error'])
                path=root/'bench'/'prose-4-tile0-iq64.log';txt=path.read_text();path.write_text(txt.replace('"pool_cap_bytes": 536870912','"pool_cap_bytes": 2147483648'))
                with patch.object(sys,'argv',argv+['--mode','quality','--bench-reference',str(root/'bench'),'--out',str(root/'bad')]):self.assertEqual(r14.main(),1)
                self.assertIn('bench reference evidence hash differs',json.loads((root/'bad'/'summary.json').read_text())['error'])
                # A consistent rehash is not a signature or proof of provenance;
                # the semantic residency gate must still reject the wrong cap.
                summary_path=root/'bench'/'summary.json';ref=json.loads(summary_path.read_text())
                ref['artifact_sha256'][path.name]=r6.digest(path);summary_path.write_text(json.dumps(ref))
                with patch.object(sys,'argv',argv+['--mode','quality','--bench-reference',str(root/'bench'),'--out',str(root/'bad-cap')]):self.assertEqual(r14.main(),1)
                self.assertIn('pool cap',json.loads((root/'bad-cap'/'summary.json').read_text())['error'])

    def test_failure_classification(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'log';path.write_text('[01:02:03] error: loading the model onto the GPU failed: R15 RESIDENCY_UNAVAILABLE: no smaller-pool fallback')
            for failure in ('timeout','child exited -11; see log','available RAM fell below 1024 MiB'):
                with patch.object(c.r6,'run_child',side_effect=c.r6.Reject(failure)):
                    with self.assertRaisesRegex(c.r6.Reject, failure):r.run_child(c.r6,[],{},path,1,128)
            with patch.object(c.r6,'run_child',side_effect=c.r6.Reject('child exited 1; see log')):
                with self.assertRaises(r.ResidencyUnavailable):r.run_child(c.r6,[],{},path,1,128)
                path.write_text(path.read_text()+'\nVulkan buffer retirement failed;')
                with self.assertRaisesRegex(c.r6.Reject,'retirement'):r.run_child(c.r6,[],{},path,1,128)



if __name__=='__main__':unittest.main(verbosity=2)
