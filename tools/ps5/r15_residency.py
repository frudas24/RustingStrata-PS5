"""R15 residency evidence. No device addresses, no inference or performance claims."""
import hashlib
import json
import re


class ResidencyMismatch(ValueError): pass
class ResidencyUnavailable(ValueError): pass


def require(ok, msg):
    if not ok:
        raise ResidencyMismatch('R15 RESIDENCY_MISMATCH: ' + msg)


def integer(v):
    return type(v) is int and v >= 0


def snapshot(p, mode):
    require(isinstance(p, dict) and p.get('mode') == mode, 'wrong regime')
    require(mode in ('full', 'mailbox', 'partial'), 'unknown regime')
    resident, total = p['resident'], p['total']
    require(integer(resident) and integer(total) and 0 < resident <= total, 'invalid counts')
    require((resident == total) == (mode != 'partial'), 'residency does not match mode')
    require(p['fast'] is (mode == 'full'), 'wrong fast path')
    pools, layers = p['pools'], p['layers']
    require(isinstance(pools, list) and pools and isinstance(layers, list) and layers, 'missing placement')
    for row in pools:
        require(isinstance(row, list) and len(row) == 3 and all(map(integer, row)), 'invalid pool')
        require(row[0] > 0 and row[1] == row[0]*row[2], 'pool capacity differs from occupancy')
    seen = [set() for _ in pools]; count = 0; widths = set(); layer_slots = [0 for _ in pools]
    for layer in layers:
        if layer is None: continue
        require(isinstance(layer, dict), 'invalid layer record')
        pid, slots = layer['pool'], layer['slots']
        require(integer(pid) and pid < len(pools) and isinstance(slots, list) and slots, 'invalid layer')
        count += len(slots); widths.add(len(slots)); layer_slots[pid] += len(slots)
        for slot in slots:
            require(type(slot) is int and -1 <= slot < pools[pid][2], 'slot outside pool')
            if slot >= 0:
                require(slot not in seen[pid], 'aliased slot')
                seen[pid].add(slot)
    require(len(widths) == 1 and all(layer_slots), 'inconsistent expert width or unused pool')
    require(count == total and sum(map(len,seen)) == resident and all(len(x)==p[2] for x,p in zip(seen,pools)), 'placement/count disagreement')
    return p


def placement_hash(p):
    fields = {k:p[k] for k in ('resident','total','pools','layers')}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def topology_hash(p):
    # Independent of residency/segmentation: logical layers, experts and bytes per expert.
    fields = [None if l is None else [len(l['slots']), p['pools'][l['pool']][0]] for l in p['layers']]
    return hashlib.sha256(json.dumps(fields, separators=(',', ':')).encode()).hexdigest()


def validate_plan(plan, placement, mode, pool_mb, partial_mb):
    require(isinstance(plan, dict) and plan.get('mode') == mode, 'wrong allocation plan mode')
    cap, budget, total = (plan.get(k) for k in ('pool_cap_bytes','budget_bytes','full_bytes'))
    require(all(integer(v) and v > 0 for v in (cap,budget,total)), 'invalid allocation plan byte counts')
    require(cap == pool_mb * (1 << 20), 'requested pool cap differs from allocation plan')
    if mode == 'partial':
        require(integer(partial_mb) and partial_mb > 0 and budget == partial_mb * (1 << 20) and budget < total,
                'requested partial budget differs from allocation plan')
    else:
        require(partial_mb is None and budget >= total, 'full budget insufficient')
    specs = plan.get('pools')
    pools = placement['pools']
    require(isinstance(specs, list) and len(specs) == len(pools), 'allocation plan pool count differs')
    layer_counts = [0 for _ in pools]
    rebuilt = []
    for layer in placement['layers']:
        if layer is None: continue
        pid, n = layer['pool'], len(layer['slots'])
        size = pools[pid][0]
        wanted = next((i for i,(b,k) in enumerate(rebuilt) if b == size and (k+n)*b <= cap), len(rebuilt))
        require(pid == wanted, 'pool grouping differs from first-fit whole-layer contract')
        if wanted == len(rebuilt): rebuilt.append([size, 0])
        rebuilt[wanted][1] += n
        layer_counts[pid] += n
    require(rebuilt == specs, 'pool plan differs from reconstructed geometry')
    full_bytes = 0
    for spec, actual, count in zip(specs, pools, layer_counts, strict=True):
        require(isinstance(spec,list) and len(spec)==2 and all(integer(v) and v>0 for v in spec), 'invalid planned pool')
        size, slots = spec
        require(size == actual[0] and slots == count and size*slots <= cap, 'planned pool geometry differs')
        full_bytes += size * slots
        allocated = slots if mode != 'partial' else budget * slots // total
        require(actual[2] == allocated and actual[1] == size*allocated, 'allocated slots differ from plan')
    require(total == full_bytes and sum(layer_counts) == placement['total'], 'allocation totals differ')
    require(sum(p[1] for p in pools) <= budget, 'allocation exceeds budget')
    return dict(pool_cap_bytes=cap, budget_bytes=budget, full_bytes=total, pools=specs)


def fixed_work(s):
    # Short prompts execute through decode, not batched prefill (R6 short=32).
    return (sum(n for n in s['pp'] if n >= 32)*s['reps'],
            (sum(n for n in s['pp'] if n < 32)+len(s['pp'])*s['tg'])*s['reps'])


def validate(text, mode, *, pool_mb=2048, partial_mb=None, require_decode=True, expected_work=None):
    if 'Vulkan buffer retirement failed;' in text:
        raise ValueError('resource retirement failed; discard process')
    def read(prefix):
        rows = [x[len(prefix):] for x in text.splitlines() if x.startswith(prefix)]
        require(len(rows) == 1, 'missing/duplicate ' + prefix)
        def unique(pairs):
            result = {}
            for key, value in pairs:
                require(key not in result, 'duplicate JSON key: ' + key)
                result[key] = value
            return result
        return json.loads(rows[0], object_pairs_hook=unique)
    p = snapshot(read('r15_residency_start,'), mode)
    plan = validate_plan(read('r15_alloc_plan,'), p, mode, pool_mb, partial_mb)
    end = read('r15_residency_end,')
    require(snapshot(end['placement'], mode) == p, 'placement changed during execution')
    keys = ('hits','misses','swaps','mailbox_writes','mailbox_reads','staged_prefill_experts','cpu_prefill_experts','cpu_decode_pairs','worker_resumes','prefill_pairs','decode_tokens','top_k')
    require(all(integer(end.get(k)) for k in keys), 'invalid counters')
    layers = sum(l is not None for l in p['layers'])
    width = next(len(l['slots']) for l in p['layers'] if l is not None)
    require(0 < end['top_k'] <= width, 'invalid top-k')
    per_token = layers * end['top_k']
    require(end['hits'] + end['misses'] == end['decode_tokens'] * per_token, 'decode expert pair coverage mismatch')
    require(end['prefill_pairs'] % per_token == 0 and end['staged_prefill_experts'] <= end['prefill_pairs'], 'prefill expert pair coverage mismatch')
    if expected_work is not None:
        pp, tg = expected_work
        require(end['prefill_pairs'] == pp * per_token and end['decode_tokens'] == tg, 'fixed workload routing coverage mismatch')
    if mode != 'full' and expected_work is not None:
        # Host reads count completed forwards, unlike graph recording writes.
        # Causal runs use batched prefill and one token per decode forward.
        require(end['mailbox_reads'] == end['decode_tokens'] * layers, 'mailbox read coverage mismatch')
    require(end['swaps'] == 0 and end['cpu_prefill_experts'] == 0, 'placement drift or CPU prefill')
    if mode != 'partial':
        require(end['misses'] == 0 and end['staged_prefill_experts'] == 0 and end['cpu_decode_pairs'] == 0 and end['worker_resumes'] == 0, 'resident run had misses, CPU work or worker stalls')
    if mode == 'full':
        require(end['mailbox_writes'] == end['mailbox_reads'] == 0, 'fast path used mailbox')
    elif require_decode:
        require(end['mailbox_writes'] > 0 and end['mailbox_reads'] > 0, 'mailbox not exercised')
    if mode == 'partial':
        require(end['cpu_decode_pairs'] == end['misses'], 'worker computations differ from routed misses')
    if mode == 'partial' and require_decode:
        require(end['misses'] > 0 and end['staged_prefill_experts'] > 0, 'partial route not exercised')
    if require_decode:
        require(end['hits'] + end['misses'] > 0, 'no routing work')
    return dict(mode=mode, placement_sha256=placement_hash(p), topology_sha256=topology_hash(p), plan=plan, resident=p['resident'], total=p['total'],
                counters={k:end[k] for k in keys})


def same(a,b):
    require(a['placement_sha256']==b['placement_sha256'] and a['mode']==b['mode'] and a['plan']['pool_cap_bytes']==b['plan']['pool_cap_bytes'] and a['counters']['top_k']==b['counters']['top_k'], 'arms used different placements, cap or regimes')


def run_child(r6, cmd, env, log, timeout, min_ram):
    """Preserve the actual child failure, including device retirement failures."""
    try:
        return r6.run_child(cmd, env, log, timeout, min_ram)
    except r6.Reject as e:
        if log.is_file():
            text=log.read_text(errors='replace')
            r6.check_retirement(text)
            # A timeout/RAM guard is never converted into a capacity diagnosis.
            if str(e).startswith('child exited 1;') and any(re.match(r'^(?:\[\d{2}:\d{2}:\d{2}\] error: |Error: ).*R15 RESIDENCY_UNAVAILABLE:', line) for line in text.splitlines()):
                raise ResidencyUnavailable('R15 RESIDENCY_UNAVAILABLE: see '+str(log)) from e
        raise


def status(exc):
    if isinstance(exc, ResidencyUnavailable): return 'INCONCLUSIVE: RESIDENCY_UNAVAILABLE'
    if isinstance(exc, ResidencyMismatch): return 'INCONCLUSIVE: RESIDENCY_MISMATCH'
    return 'FAIL_OR_INCONCLUSIVE'
