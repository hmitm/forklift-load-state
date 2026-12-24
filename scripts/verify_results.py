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
    require(listed == actual and len(actual) == 29, 'Expected the 29 frozen CSVs')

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


def verify_coverage():
    """Check the published aggregates without requiring image-level predictions."""
    expected = {'coverage': 98, 'composition': 105, 'resolution': 13, 'recall': 132}
    frame_sizes = {'A115': 115, 'B376': 376, 'B369': 369, 'B376_eligible': 368,
                   'B369_eligible': 361, 'A_image': 125, 'B_image': 407}
    profiles = index('tables/subgroup_profiles_224', 'cohort coverage')
    old = index('tables/transitions_224', 'cohort coverage stratum')
    names = {'C': 'substantially_covered', 'T': 'clearly_truncated'}
    by_id, cells, common = {}, {}, {}

    for table, expected_size in expected.items():
        rows = read('coverage/' + table)
        require(len(rows) == expected_size, 'Coverage row count ' + table)
        for r in rows:
            uid, plan, size, tag, label, stat, target = (
                r[k] for k in ('id', 'plan', 'resolution', 'group', 'label', 'stat', 'target'))
            cell = plan, size, tag, label, stat, target
            require(r['table'] == table and uid.startswith(plan + '.') and uid not in by_id
                    and cell not in cells, 'Duplicate or misplaced coverage endpoint')
            require(int(r['frame_units']) == frame_sizes[plan] and
                    0 < int(r['support']) <= min(int(r['n']), frame_sizes[plan]), 'Unit support')
            require(r['valid'] == r['attempted'] == '10000' and r['invalid'] == '0'
                    and r['qc'] == 'OK', 'Invalid draws')
            x, lo, hi, sd = (float(r[k]) for k in ('point', 'low95', 'high95', 'bootstrap_sd'))
            require(all(map(math.isfinite, (x, lo, hi, sd))) and sd >= 0 and lo <= hi,
                    'Coverage statistic or interval')
            close(hi - lo, r['width'], 'coverage interval widths')
            by_id[uid] = cells[cell] = r
            population = 'A_test' if plan.startswith('A') else 'B407'
            require(r['cohort'] == population, 'Coverage population')
            group_names = list(names.values()) if tag == 'T-C' else [names[tag]]
            field = 'n' if label == 'all' else label
            n = sum(int(profiles[population, g][field]) for g in group_names)
            close(n, r['n'], 'coverage support totals')
            center = (population,) + cell[1:]
            close(common.setdefault(center, x), x, 'same observed coverage estimates')
            if target == 'natural' and size == '224' and stat in ('D', 'I'):
                legacy = diag['A_test' if population == 'A_test' else 'B416',
                              names.get(tag, 'truncated_minus_covered')]
                close(x, legacy['estimate_pp'], 'published coverage points')
                if plan.endswith('_image'):
                    close(lo, legacy['lower_pp'], 'legacy image limits')
                    close(hi, legacy['upper_pp'], 'legacy image limits')
            if target == 'class' and size == '224' and stat in ('rescue', 'harm', 'recall_gain'):
                col = {'rescue': 'rescue_pct', 'harm': 'harm_pct', 'recall_gain': 'net_rescue_pp'}
                close(x, old[population, names[tag], label][col[stat]], 'legacy class changes')

    for key, r in cells.items():
        plan, size, tag, label, stat, target = key
        if r['formula']:
            left, minus, right = r['formula'].split()
            require(minus == '-' and by_id[left]['plan'] == by_id[right]['plan'] == plan,
                    'Invalid within-plan contrast')
            close(float(by_id[left]['point']) - float(by_id[right]['point']), r['point'],
                  'coverage contrast identities')
        if stat == 'recall_gain':
            before, after = [float(cells[plan, size, tag, label, metric, target]['point'])
                             for metric in ('DD_recall', 'Exp_recall')]
            close(after - before, r['point'], 'coverage recall balance')
        if stat in ('I', 'recall_interaction'):
            metric = 'D' if stat == 'I' else 'recall_gain'
            c, t = [float(cells[plan, size, g, label, metric, target]['point']) for g in 'CT']
            close(t-c, r['point'], 'T minus C')
        if stat == 'J':
            a, b = [float(cells[plan, z, 'T-C', 'all', 'I', target]['point']) for z in pixels]
            close(b-a, r['point'], 'paired resolution change')

    refs = index('coverage/sensitivity', 'id comparison_id')
    require(len(refs) == 63, 'Missing sensitivity comparisons')
    for (uid, baseline), r in refs.items():
        source, ref = by_id[uid], by_id[baseline]
        require(all(r[k] == val for k, val in source.items()), 'Sensitivity source mismatch')
        require(r['comparison_plan'] == ref['plan'] != source['plan'] and
                all(source[f] == ref[f] for f in ('cohort', 'stat', 'group', 'resolution', 'target')),
                'Mismatched sensitivity comparator')
        for k in ('low95', 'high95', 'width'):
            close(r['comparison_' + k], ref[k], 'sensitivity references')
        close(float(r['width']) - float(ref['width']), r['width_change'], 'sensitivity widths')
    print('PASS. Checked 348 coverage endpoints and 63 derived sensitivity comparisons.')


verify_coverage()


def verify_crossed():
    """Rebuild scores and paired differences from the public per-fit rows."""
    grid = index('crossed/runs', 'split architecture seed resolution train_view test_view')
    matrices = index('crossed/matrices', 'split resolution scope train_view test_view')
    effects = index('crossed/contrasts', 'split resolution scope contrast')
    extra = index('crossed/posthoc', 'split resolution scope contrast')
    changes = index('crossed/transitions', 'split resolution scope true_class direction')
    subsets = index('crossed/subsets', 'split resolution scope subset')
    groups = {**{m: [m] for m in models}, 'fixed_five': models}
    regions = dict(zip(('raw', 'dd', 'exp050'), views))
    fields = ('macro_f1_pct', 'loaded_recall_pct', 'empty_recall_pct', 'auroc')
    require(set(grid) == set(product(cohorts, models, seeds, pixels, regions, regions)),
            'Incomplete training by inference grid')
    for (d, m, s, z, train, test), row in grid.items():
        pos, neg = cohorts[d]
        tp = round(float(row[fields[1]]) * pos / 100)
        tn = round(float(row[fields[2]]) * neg / 100)
        require(0 <= tp <= pos and 0 <= tn <= neg and 0 <= float(row['auroc']) <= 1,
                'Invalid crossed score')
        close(score(pos, neg, tp, tn), row[fields[0]], 'crossed Macro-F1')
        close(100 * tp / pos, row[fields[1]], 'crossed recall')
        close(100 * tn / neg, row[fields[2]], 'crossed recall')
        if train == test:
            for field in fields:
                close(row[field], runs[d, m, s, z, regions[train]][field], 'matched scores')

    def verify_difference(row, xs):
        close(fmean(xs), row['estimate_pp'], 'crossed contrasts')
        require(float(row['low95']) <= float(row['high95']), 'Inverted interval')
        for name, count in [('positive', sum(x > 0 for x in xs)),
                            ('negative', sum(x < 0 for x in xs)), ('tied', xs.count(0))]:
            close(count, row[name], 'paired directions')

    for d, g in product(cohorts, groups):
        fits = list(product(groups[g], seeds))
        interactions = {}
        for z in pixels:
            values = {}
            for a, b in product(regions, regions):
                rows = [grid[d, m, s, z, a, b] for m, s in fits]
                cell = matrices.pop((d, z, g, a, b))
                for field in fields:
                    close(fmean(float(r[field]) for r in rows), cell[field], 'matrix means')
                    prefix = '' if field == fields[0] else field + '_'
                    require(float(cell[prefix+'low95']) <= float(cell[prefix+'high95']),
                            'Invalid matrix interval')
                if a == b:
                    reference = intervals[d, g, 'cluster', regions[a]+z]
                    for limit in ('low95', 'high95'):
                        close(cell[limit], reference[limit], 'matched interval endpoints')
                values[(a[0]+b[0]).upper()] = [float(r[fields[0]]) for r in rows]
            for key in ('DE-DD', 'EE-DE', 'EE-ED', 'ED-DD', 'ER-RR', 'EE-ER',
                        'RE-RR', 'EE-DD', 'EE-RR', 'RE-RD'):
                a, b = key.split('-')
                values[key] = [x-y for x, y in zip(values[a], values[b])]
                collection = extra if key == 'RE-RD' else effects
                row = collection.pop((d, z, g, key))
                verify_difference(row, values[key])
                if key in ('EE-DD', 'EE-RR'):
                    comp = 'DD' if key == 'EE-DD' else 'Raw'
                    reference = intervals[d, g, 'cluster', f'Exp{z}-{comp}{z}']
                    for limit in ('low95', 'high95'):
                        close(row[limit], reference[limit], 'matched interval endpoints')
            interactions[z] = [x-y for x, y in zip(values['EE-ED'], values['DE-DD'])]
            verify_difference(effects.pop((d, z, g, 'interaction')), interactions[z])
            for label, n in zip(('loaded', 'empty'), cohorts[d]):
                corrected, introduced = [changes.pop((d, z, g, label, direction))
                                         for direction in ('corrected', 'introduced')]
                for row in (corrected, introduced):
                    close(n * len(fits), row['opportunities'], 'class decisions')
                    require(0 <= int(row['affected_images']) <= min(n, int(row['flips']))
                            and int(row['flips']) <= int(row['affected_images']) * len(fits),
                            'Invalid number of affected images')
                field = label + '_recall_pct'
                net = sum(round(n * float(grid[d,m,s,z,'dd','exp050'][field]) / 100)
                          - round(n * float(grid[d,m,s,z,'dd','dd'][field]) / 100) for m,s in fits)
                close(net, int(corrected['flips']) - int(introduced['flips']), 'net changes')
            parts = [subsets.pop((d, z, g, key)) for key in ('identical', 'nonidentical')]
            for field, n in zip(('loaded', 'empty'), cohorts[d]):
                close(sum(int(r[field]) for r in parts), n, 'subset counts')
            for row in parts:
                close(int(row['loaded']) + int(row['empty']), row['n'], 'subset totals')
                for code in ('RE', 'ER', 'EE'):
                    close(float(row[code+'_macro_f1_pct']) - float(row['RR_macro_f1_pct']),
                          row[code+'-RR'], 'subset differences')
            close(parts[0]['n'], 58 if d == 'A_test' else 174, 'identical inputs')
            for train in ('R', 'E'):
                for field in fields[:3]:
                    close(parts[0][train+'R_'+field], parts[0][train+'E_'+field], 'same inputs')
        if g == 'fixed_five':
            verify_difference(extra.pop((d, '448-224', g, 'interaction_change')),
                              [x-y for x, y in zip(interactions['448'], interactions['224'])])
    require(not any((matrices, effects, extra, changes, subsets)), 'Unexpected crossed rows')
    print('PASS. Verified 900 crossed scores, including all 300 matched scores.')


verify_crossed()
print('PASS. Verified aggregate results for 150 fits on both test cohorts.')
for d in cohorts:
    print(d, 'Exp-DD at 224 and 448, Exp-Raw at 224 and 448, change in Exp-Raw (pp)')
    print(' '.join(f'{delta(d,"fixed_five",q):+.2f}' for q in [
        'Exp224-DD224','Exp448-DD448','Exp224-Raw224','Exp448-Raw448',
        'change_in_Exp_minus_Raw']))
print('Checks by type',dict(checks))
print('The package excludes raw predictions and bootstrap draws. Interval endpoints are archived.')
