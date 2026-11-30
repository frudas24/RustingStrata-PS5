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


def evidence(mode='full'):
    full=mode!='partial'
    p=dict(mode=mode,resident=4 if full else 3,total=4,fast=mode=='full',pools=[[128,512 if full else 384,4 if full else 3]],layers=[dict(pool=0,slots=[0,1]),dict(pool=0,slots=[2,3 if full else -1])])
    e=dict(placement=copy.deepcopy(p),hits=16,misses=0 if full else 2,swaps=0,mailbox_writes=0 if mode=='full' else 2,mailbox_reads=0 if mode=='full' else 8,staged_prefill_experts=0 if full else 3,cpu_prefill_experts=0)
    return p,e


def log(p,e):return 'r15_residency_start,'+json.dumps(p)+'\nr15_residency_end,'+json.dumps(e)+'\n'


class Residency(unittest.TestCase):
    def test_three_regimes(self):
        results={m:r.validate(log(*evidence(m)),m) for m in ('full','mailbox','partial')}
        self.assertEqual(results['full']['placement_sha256'],results['mailbox']['placement_sha256'])
        self.assertNotEqual(results['full']['placement_sha256'],results['partial']['placement_sha256'])
        with self.assertRaises(ValueError):r.same(results['full'],results['mailbox'])
        with self.assertRaises(ValueError):r.same(results['full'],results['partial'])

    def test_mutations(self):
        mutations=[lambda p:p.update(resident=True),lambda p:p.update(total=5),lambda p:p.update(fast=False),lambda p:p.update(mode='mailbox'),lambda p:p['pools'][0].__setitem__(1,511),lambda p:p['pools'][0].__setitem__(0,0),lambda p:p['layers'][1]['slots'].__setitem__(0,1),lambda p:p['layers'][1]['slots'].__setitem__(0,-2),lambda p:p['layers'][1].update(pool=1),lambda p:p['layers'][1]['slots'].__setitem__(0,4),lambda p:p['layers'][1]['slots'].__setitem__(0,True),lambda p:p['layers'].pop()]
        for edit in mutations:
            p,e=evidence();edit(p);e['placement']=copy.deepcopy(p)
            with self.assertRaises(ValueError):r.validate(log(p,e),'full')
        for k in ('swaps','misses','mailbox_reads','mailbox_writes','staged_prefill_experts','cpu_prefill_experts'):
            p,e=evidence();e[k]=1
            with self.assertRaises(ValueError):r.validate(log(p,e),'full')
        for mode in ('partial','mailbox'):
            for key in ('mailbox_reads','mailbox_writes')+ (('misses','staged_prefill_experts') if mode=='partial' else ()):
                p,e=evidence(mode);e[key]=0
                with self.assertRaises(ValueError):r.validate(log(p,e),mode)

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
                if env['STRATA_PS5_R15_POOL_MB']=='512' and mode=='full':
                    p['pools']=[[128,256,2],[128,256,2]];p['layers'][1]=dict(pool=1,slots=[0,1]);e['placement']=copy.deepcopy(p)
                marks=r14.dense_marks(0,'both')|r14.r13.expected(iq,'off')
                path.write_text(log(p,e)+''.join(f'PS5 R6 exercised: {m}\n' for m in marks))
                raw=[4.,3.,2.,1.,0.];base=struct.pack('<5f',*raw);changed=struct.pack('<5f',3.,4.,2.,1.,0.) if mode=='partial' else base
                Path(cmd[cmd.index('--fixed-logits')+1]).write_bytes((base+changed)*2)
                import math
                lse=math.log(sum(math.exp(x) for x in raw));sample=dict(top5=[[i,4-i-lse] for i in range(5)],tokens=[1],predictions=[1 if mode=='partial' else 0],stopped=False)
                stat=dict(min=100,mean=100,max=100)
                rec=dict(schema='strata.bench.v1',backend='vulkan',device=[0],model=dict(path=str(model)),ctx=8192,chunk=512,kv='q8',kv_k='q8',kv_v='q8',drafts=dict(made=0,accepted=0),mtp=0,tg=1,reps=2,r14_decode='fixed_logits',r14_vocab=5,r14_logit_rows=4,results=[dict(pp=2,prefill_tok_s=stat,decode_tok_s=stat)],r6=dict(threads=6,short=32,rows=[dict(pp=2,input_ids=[1,2],continuation_ids=[1],samples=[sample,sample])]))
                Path(cmd[cmd.index('--json-out')+1]).write_text(json.dumps(rec));return {}
            argv=['r15','--model',str(model),'--bin',str(binary),'--corpus',str(corpus),'--out',str(out),'--pp','2','--tg','1','--partial-mb','1']
            with patch.object(sys,'argv',argv),patch.object(r6,'identity',return_value={'test':True}),patch.object(r6,'evidence',return_value={}),patch.object(r6,'run_child',side_effect=run):
                self.assertEqual(c.main(),0)
            result=json.loads((out/'summary.json').read_text());self.assertTrue(result['validated']);self.assertFalse(result['scored'])
            self.assertTrue(result['comparisons']['2-mailbox']['bitwise_identical']);self.assertEqual(result['comparisons']['3-partial']['first_different_step'],1)
            self.assertEqual(result['comparisons']['3-partial']['argmax_changes'][0]['steps'],[1])
            for mode in ('--allocation-only','--full-only'):
                dest=root/mode[2:];newargv=argv[:-2].copy();newargv[newargv.index('--out')+1]=str(dest)
                newargv.extend([mode,'--pool-mb','512'])
                with patch.object(sys,'argv',newargv),patch.object(r6,'identity',return_value={'test':True}),patch.object(r6,'evidence',return_value={}),patch.object(r6,'run_child',side_effect=run):
                    self.assertEqual(c.main(),0)
                result=json.loads((dest/'summary.json').read_text());self.assertTrue(result['validated']);self.assertEqual(result['cross_geometry_validated'],mode=='--allocation-only')
                self.assertEqual(len(result['runs']),3 if mode=='--allocation-only' else 1)

    def test_failure_classification(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'log';path.write_text('Error: R15 RESIDENCY_UNAVAILABLE: no smaller-pool fallback')
            with patch.object(c.r6,'run_child',side_effect=c.r6.Reject('child failed')):
                with self.assertRaises(r.ResidencyUnavailable):r.run_child(c.r6,[],{},path,1,128)
                path.write_text(path.read_text()+'\nVulkan buffer retirement failed;')
                with self.assertRaisesRegex(c.r6.Reject,'retirement'):r.run_child(c.r6,[],{},path,1,128)



if __name__=='__main__':unittest.main(verbosity=2)
