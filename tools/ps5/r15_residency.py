"""R15 residency evidence. No device addresses, no inference or performance claims."""
import hashlib
import json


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
    seen = [set() for _ in pools]; count = 0
    for layer in layers:
        if layer is None: continue
        pid, slots = layer['pool'], layer['slots']
        require(integer(pid) and pid < len(pools) and isinstance(slots, list) and slots, 'invalid layer')
        count += len(slots)
        for slot in slots:
            require(type(slot) is int and -1 <= slot < pools[pid][2], 'slot outside pool')
            if slot >= 0:
                require(slot not in seen[pid], 'aliased slot')
                seen[pid].add(slot)
    require(count == total and sum(map(len,seen)) == resident and all(len(x)==p[2] for x,p in zip(seen,pools)), 'placement/count disagreement')
    return p


def placement_hash(p):
    fields = {k:p[k] for k in ('resident','total','pools','layers')}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate(text, mode, *, require_decode=True):
    def read(prefix):
        rows = [x[len(prefix):] for x in text.splitlines() if x.startswith(prefix)]
        require(len(rows) == 1, 'missing/duplicate ' + prefix)
        return json.loads(rows[0])
    p = snapshot(read('r15_residency_start,'), mode)
    end = read('r15_residency_end,')
    require(snapshot(end['placement'], mode) == p, 'placement changed during execution')
    keys = ('hits','misses','swaps','mailbox_writes','mailbox_reads','staged_prefill_experts','cpu_prefill_experts')
    require(all(integer(end.get(k)) for k in keys), 'invalid counters')
    require(end['swaps'] == 0 and end['cpu_prefill_experts'] == 0, 'placement drift or CPU prefill')
    if mode != 'partial':
        require(end['misses'] == 0 and end['staged_prefill_experts'] == 0, 'resident run had misses')
    if mode == 'full':
        require(end['mailbox_writes'] == end['mailbox_reads'] == 0, 'fast path used mailbox')
    elif require_decode:
        require(end['mailbox_writes'] > 0 and end['mailbox_reads'] > 0, 'mailbox not exercised')
    if mode == 'partial' and require_decode:
        require(end['misses'] > 0 and end['staged_prefill_experts'] > 0, 'partial route not exercised')
    if require_decode:
        require(end['hits'] + end['misses'] > 0, 'no routing work')
    require('Vulkan buffer retirement failed;' not in text, 'resource retirement failed')
    return dict(mode=mode, placement_sha256=placement_hash(p), resident=p['resident'], total=p['total'],
                counters={k:end[k] for k in keys})


def same(a,b):
    require(a['placement_sha256']==b['placement_sha256'] and a['mode']==b['mode'], 'arms used different placements or regimes')


def run_child(r6, cmd, env, log, timeout, min_ram):
    """Preserve the actual child failure, including device retirement failures."""
    try:
        return r6.run_child(cmd, env, log, timeout, min_ram)
    except r6.Reject as e:
        if log.is_file():
            text=log.read_text(errors='replace')
            r6.check_retirement(text)
            if 'R15 RESIDENCY_UNAVAILABLE:' in text:
                raise ResidencyUnavailable('R15 RESIDENCY_UNAVAILABLE: see '+str(log)) from e
        raise


def status(exc):
    if isinstance(exc, ResidencyUnavailable): return 'INCONCLUSIVE: RESIDENCY_UNAVAILABLE'
    if isinstance(exc, ResidencyMismatch): return 'INCONCLUSIVE: RESIDENCY_MISMATCH'
    return 'FAIL_OR_INCONCLUSIVE'
