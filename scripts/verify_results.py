"""Read-only verification of the supplied study tables. Requires Python 3.10+."""
from pathlib import Path
from statistics import fmean, geometric_mean
from itertools import product
from collections import Counter
import math
import csv
import hashlib

root = Path(__file__).resolve().parents[1] / 'results'
checks = Counter()

def require(test, message):
    if not test:
        raise ValueError(message)

def close(x, y, label):
    require(math.isclose(float(x), float(y), abs_tol=1e-9, rel_tol=0),
            f'{label}: {x} disagrees with {y}')
    checks[label] += 1

def read(name):
    with (root / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def index(name, fields):
    rows = read(name)
    keyed = {tuple(row[x] for x in fields.split()): row for row in rows}
    require(len(keyed) == len(rows), 'Duplicate keys in ' + name)
    return keyed

def score(positives, negatives, tp, tn):
    errors = positives + negatives - tp - tn
    return 100 * (tp / (2*tp + errors) + tn / (2*tn + errors))

def test_manifest():
    manifest = (root/'SHA256SUMS.txt').read_text(encoding='utf-8')
    listed = set()
    for line in manifest.splitlines():
        digest, rel = line.split('  ', 1)
        require(rel not in listed, 'Duplicate manifest entry: ' + rel)
        listed.add(rel)
        path = (root/rel).resolve()
        require(root in path.parents and path.is_file(), 'Invalid path ' + rel)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'Checksum ' + rel)
        checks['files'] += 1
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*.csv')}
    require(listed == actual and len(actual) == 18, 'Expected the 18 frozen CSVs')

test_manifest()
models = ['efficientnet_v2_s','resnet50','densenet121','regnet_y_8gf','fastvit_sa24']
seeds = ['1009','2027','4099','12289','16381']
cohorts = {'A_test': (57,68), 'B416': (248,168)}
pixels = ['224','448']
views = ['Raw','DD','Exp']
panels = {a: [a] for a in models}
panels['fixed_five'] = models
panels['extension_four'] = [m for m in models if m != 'resnet50']
run_key = 'split architecture seed resolution region'
runs = index('tables/runs',run_key)
require(set(runs) == set(product(cohorts,models,seeds,pixels,views)), 'Test grid')
counts = index('verification/confusion_totals',run_key)
require(set(counts) == set(runs),'Confusion grid')
for (d,m,s,z,v), r in runs.items():
    pos, neg = cohorts[d]
    tp = round(pos * float(r['loaded_recall_pct']) / 100)
    tn = round(neg * float(r['empty_recall_pct']) / 100)
    require(0 <= tp <= pos and 0 <= tn <= neg, 'Recall outside range')
    close(100*tp/pos, r['loaded_recall_pct'], 'recalls')
    close(100*tn/neg, r['empty_recall_pct'], 'recalls')
    close(score(pos,neg,tp,tn), r['macro_f1_pct'], 'per-fit Macro-F1')
    row = counts[d,m,s,z,v]
    for field, n in zip(['loaded_correct','loaded_missed','empty_correct','empty_missed'],
                        [tp,pos-tp,tn,neg-tn]):
        close(row[field],n,'confusion counts')
    require(0 <= float(r['auroc']) <= 1, 'AUROC range')

metrics = index('tables/metrics','split scope condition')
conditions = [v+z for z,v in product(pixels,views)]
require(set(metrics)==set(product(cohorts,panels,conditions)),'Condition grid')
for (d,g,c), r in metrics.items():
    for measure in ['macro_f1_pct','loaded_recall_pct','empty_recall_pct','auroc']:
        average = fmean(fmean(float(runs[d,m,s,c[-3:],c[:-3]][measure])
                              for s in seeds) for m in panels[g])
        close(average,r[measure],'model and panel averages')

def value(d,g,c):
    return float(metrics[d,g,c]['macro_f1_pct'])

def delta(d,g,q):
    if q == 'change_in_Exp_minus_Raw':
        return delta(d,g,'Exp448-Raw448') - delta(d,g,'Exp224-Raw224')
    if '-' in q:
        a,b = q.split('-')
        return value(d,g,a) - value(d,g,b)
    return value(d,g,q)

intervals = index('tables/intervals','split scope draw_unit quantity')
require(len(intervals)==392,'Interval count')
for (d,g,unit,q),r in intervals.items():
    x = delta(d,g,q)
    close(x,r['estimate'],'interval centers')
    require(float(r['low95']) <= x <= float(r['high95']), 'Interval order')
    require(unit in ['image','cluster'], 'Unknown resampling method')

for r in read('verification/architecture_sensitivity'):
    d,q = r['split'],r['contrast']
    values = [fmean(delta(d,m,q) for m in models if m!=exclude) for exclude in models]
    close(min(values),r['min_omit_one_pp'],'leave-one ranges')
    close(max(values),r['max_omit_one_pp'],'leave-one ranges')

sweep = read('tables/validation_sweep')
for stage in ['selection','retrospective']:
    curve = [(float(r['alpha']),float(r['geometric_pct'])) for r in sweep if r['roster']==stage]
    require(len(curve)==20 and len(set(a for a,b in curve))==20,'Validation grid')
    ranked = sorted(curve,key=lambda v: (-v[1],v[0]))
    require([v[0] for v in ranked[:2]] == [0.50,0.55], 'Validation rank')
validation = index('tables/validation_selected_25','model seed')
require(set(validation)==set(product(models,seeds)), 'Validation 0.50 grid')
means = [100*fmean(float(validation[m,s]['macro_f1_fraction']) for s in seeds)
         for m in models]
close(geometric_mean(means),ranked[0][1],'validation 0.50')
require(len(read('tables/detector_screen'))==5,'Detector count')
flow = read('tables/cohorts')
require(sum(int(r['n']) for r in flow)==1250,'Population')
for r in flow:
    close(int(r['empty'])+int(r['loaded']),r['n'],'cohort totals')

diag = index('tables/diagnostics_224','split subset')
def effect(d,b):
    return float(diag[d,b]['estimate_pp'])
for d in cohorts:
    groups = ['substantially_covered','clearly_truncated']
    close(effect(d,groups[1])-effect(d,groups[0]),
          effect(d,'truncated_minus_covered'),'coverage interaction')
    close(sum(int(diag[d,b]['n']) for b in groups),125 if d=='A_test' else 407,'coverage counts')
    close(sum(int(diag[d,b]['n']) for b in ['identical','nonidentical']),
          sum(cohorts[d]),'matching inputs')
close(effect('B416','adequate')-delta('B416','fixed_five','Exp224-DD224'),
      effect('B416','adequate_minus_all'),'localization sensitivity')
for r in read('tables/transitions_224'):
    rates = [float(r[k+'_pct']) for k in ['rescue','harm','both_correct','both_wrong']]
    close(sum(rates),100,'transition partition')
    close(rates[0]-rates[1],r['net_rescue_pp'],'net rescue')

mask = index('tables/masking_per_seed','split scope seed control')
comparisons = index('tables/masking_comparisons','split scope control draw_unit')
require(len(comparisons)==48,'Mask summary grid')
for (d,g,c,unit),r in comparisons.items():
    avg = fmean(fmean(float(mask[d,m,s,c]['control_pct']) for s in seeds)
                for m in panels[g])
    close(avg,r['control_pct'],'mask scores')
    close(value(d,g,'Exp224')-avg, r['exp_minus_control_pp'],'mask contrasts')
for d in cohorts:
    for px in pixels:
        for comparator in ('DD', 'Raw'):
            a, b = 'Exp'+px, comparator+px
            row = next(x for x in read('tables/class_tradeoffs') if
                       (x['split'], x['px'], x['comparison']) == (d, px, 'Exp-'+comparator))
            for field, label in [('macro_f1_pct','macro_f1_pp'), ('loaded_recall_pct','loaded_recall_pp'),
                                 ('empty_recall_pct','empty_recall_pp'), ('auroc','auroc_change')]:
                change = float(metrics[d,'fixed_five',a][field])-float(metrics[d,'fixed_five',b][field])
                close(change, row[label], 'class trade-offs')
for x in intervals.values():
    require(float(x['low95']) <= float(x['high95']), 'Invalid bounds')
print('PASS. Verified aggregate results for 150 fits on both test cohorts.')
for d in cohorts:
    print(d, 'Exp-DD at 224 and 448, Exp-Raw at 224 and 448, change in Exp-Raw (pp)')
    print(' '.join(f'{delta(d,"fixed_five",q):+.2f}' for q in [
        'Exp224-DD224','Exp448-DD448','Exp224-Raw224','Exp448-Raw448',
        'change_in_Exp_minus_Raw']))
print('Checks by type',dict(checks))
print('The package excludes raw predictions and bootstrap draws. Interval endpoints are archived.')
