# -*- coding: utf-8 -*-
"""Cross-check every number of the financial and look-alike pages, and the H1/H3 rows of the tests table,
written into docs/paper/latex/main_long.tex against
docs/paper/canonical_numbers.json (canonical v2.0.0, section v1_1). Each check rebuilds the exact
LaTeX snippet from the canonical leaves and asserts that it occurs in the .tex. Read-only."""
import csv
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
TEX = (REPO / 'docs/paper/latex/main_long.tex').read_text(encoding='utf-8')
C = json.loads((REPO / 'docs/paper/canonical_numbers.json').read_text(encoding='utf-8'))
V = C['v1_1']
A = V['analysis']['clean_jpeg']
G = V['analysis']['registered']
CF = V['confirmatory']
PQV = json.loads((REPO / 'docs/v1_1/campaign_a/analysis/perquery_verification.json').read_text(encoding='utf-8'))

D1, D2, TC = 'vidore_v3_finance_en', 'realmmrag_finslides', 'template_collapse_v1_1'
GME, CMVB, DSE, OPS = ('Alibaba-NLP/gme-Qwen2-VL-2B-Instruct', 'ModernVBERT/colmodernvbert',
                       'MrLight/dse-qwen2-2b-mrl-v1', 'OpenSearch-AI/Ops-Colqwen3-4B')
CPALI, CQ2, CQ25, QW3 = ('vidore/colpali-v1.3', 'vidore/colqwen2-v1.0', 'vidore/colqwen2.5-v0.2',
                         'Qwen/Qwen3-VL-Embedding-2B')
JM, JS = 'jinaai/jina-embeddings-v4#multi', 'jinaai/jina-embeddings-v4#single'
NEM, TOM = 'nvidia/llama-nemotron-colembed-vl-3b-v2', 'TomoroAI/tomoro-colqwen3-embed-8b'
TESS, SUR, BGE = 'ocr/bm25-tesseract', 'ocr/bm25-surya', 'ocr/bge-m3-surya'
V10 = [GME, CMVB, DSE, OPS, CPALI, CQ2, CQ25, QW3, JM, JS]
V12 = V10 + [NEM, TOM]
MULTI8 = [CPALI, CQ2, CQ25, CMVB, OPS, JM, NEM, TOM]
ALL15 = V12 + [TESS, SUR, BGE]

fails, n_checks = [], 0


def chk(label, snippet):
    global n_checks
    n_checks += 1
    if snippet not in TEX:
        fails.append(f'{label}: not found: {snippet!r}')


def eq(label, got, want):
    global n_checks
    n_checks += 1
    if got != want:
        fails.append(f'{label}: {got!r} != {want!r}')


def f(x, d):
    """plain decimal, ASCII minus"""
    return f'{x:.{d}f}'


def m(x, d, plus=False):
    """math-mode number as the paper writes it inside $...$: $-0.457$ / $+0.26$"""
    s = f'{x:.{d}f}'
    if s.startswith('-'):
        return f'$-{s[1:]}$'
    return f'$+{s}$' if plus else s


def tm(x, d):
    """table style used in the drops table: $-$1.0"""
    s = f'{x:.{d}f}'
    return f'$-${s[1:]}' if s.startswith('-') else s


def dot3(x):
    """.797 style"""
    return f'{x:.3f}'[1:] if x < 1 else f'{x:.3f}'


clean = G['clean']['per_row']            # lossless clean quality (the registered clean block)

# ---------------------------------------------------------------- abstract / intro
pages = 6729 + V['subsets']['D1']['pages'] + V['subsets']['D2']['pages'] + V['subsets']['TC']['pages']
chk('total pages', f'on the same {pages // 1000}{{,}}{pages % 1000:03d} pages')
fin = V['subsets']['D1']['pages'] + V['subsets']['D2']['pages']
chk('abstract financial pages', f'two harder financial subsets ({fin // 1000}{{,}}{fin % 1000:03d} pages)')
r_leg = V['clustered_ci']['v11_legibility']['pooled_r_clean_jpeg_own_panel']
chk('abstract r', f'$r={f(r_leg, 2)}$ on the financial subsets')
hard_R = CF['DH1']['clean_jpeg']['primary_V10']['hard_fleet_R']
chk('abstract 90%', f'and by {round((1 - hard_R) * 100)}\\% on the financial subsets')
mac = [clean[x]['v10_clean_macro'] for x in V12]
chk('intro V1 macro range', f'across the visual fleet, clean macro-averaged scores range from {f(min(mac), 2)} to {f(max(mac), 2)}')
d1 = [clean[x]['D1_clean_ndcg5'] for x in V12]
d2 = [clean[x]['D2_clean_ndcg5'] for x in V12]
chk('intro D1 range', f'(clean nDCG@5 {f(min(d1), 2)}--{f(max(d1), 2)} across the visual fleet)')
chk('intro D2 range', f'~\\cite{{wasserman-etal-2025-real}} ({f(min(d2), 2)}--{f(max(d2), 2)})')

# ---------------------------------------------------------------- resource
S = V['subsets']
chk('D1 pages/queries', f"has {S['D1']['pages'] // 1000}{{,}}{S['D1']['pages'] % 1000:03d} pages from six FY2024 10-K filings and {S['D1']['queries']} queries")
chk('D2 slides/queries', f"has {S['D2']['pages'] // 1000}{{,}}{S['D2']['pages'] % 1000:03d} slides from 65 quarterly earnings decks and {S['D2']['queries'] // 1000}{{,}}{S['D2']['queries'] % 1000:03d} queries")
chk('TC pages', f"{S['TC']['pages'] // 1000}{{,}}{S['TC']['pages'] % 1000:03d} pages (1654$\\times$2339 pixels) in {S['TC']['families']} families of eight siblings, covering five document genres")
eq('TC siblings', S['TC']['siblings_per_family'], 8)
eq('TC genres', S['TC']['genres'], 5)
chk('TC primary', f"We use {S['TC']['queries_primary'] // 1000}{{,}}{S['TC']['queries_primary'] % 1000:03d} primary queries")
L = A['legibility']
pd = L['panel_dcer_s4']
chk('pixelate dcer', f"\\dcer{{}} is {f(pd[D2]['pixelate'], 2)} on the slide panel, against {f(pd[D1]['pixelate'], 2)} on the annual-report panel and {f(L['panel_dcer_s4_v10']['pixelate'], 2)} on the ViDoRe V1 panel")
chk('panel monotone', f"monotone for all {L['panel_monotone_ladders'][D2]} core types on the slide panel and for {L['panel_monotone_ladders'][D1]} on the annual-report panel. The exception, brightness, stays below 0.02 at every level and dips slightly at s4")
eq('D2 panel all 12', L['panel_monotone_ladders'][D2], 12)
# which ladder is the exception: recomputed from the raw panel rows (mean docTR CER per subset, type, level)
from collections import defaultdict
acc_c = defaultdict(list)
for line in (REPO / 'docs/v1_1/ws_d/calibration/run/calibration_raw.jsonl').read_text(encoding='utf-8').splitlines():
    if line.strip():
        rr = json.loads(line)
        acc_c[(rr['subset'], rr['corruption'], int(rr['severity']))].append(float(rr['cer']))
lad = defaultdict(dict)
for (sb, ct, sv), v in acc_c.items():
    lad[(sb, ct)][sv] = sum(v) / len(v)
nonmono = sorted((sb, ct) for (sb, ct), v in lad.items() if ct != 'dim_scan'
                 and any(v[k + 1] < v[k] for k in (1, 2, 3)))
eq('non-monotone panel ladders', nonmono, [(D1, 'brightness')])
eq('brightness below 0.02, dips at s4', (max(lad[(D1, 'brightness')].values()) < 0.02,
                                        lad[(D1, 'brightness')][4] < lad[(D1, 'brightness')][3]), (True, True))
eq('raw s4 = canonical s4', all(abs(lad[(sb, ct)][4] - pd[sb][ct]) < 1e-6 for sb in (D1, D2) for ct in pd[sb]), True)
lg = V['label_gate']
chk('kappa infovqa', f"The infovqa labels pass ($\\kappa={f(lg['infovqa']['kappa_primary'], 2)}$)")
chk('kappa D2', f"D2 fails ($\\kappa={f(lg['realmmrag_finslides']['kappa_primary'], 2)}$)")
eq('200 per subset', (lg['infovqa']['n_sample'], lg['realmmrag_finslides']['n_sample']), (200, 200))
chk('re-checked 200', 'We checked 200 labels per subset by hand')
nver = lg['infovqa']['modes'].get('verify', 0) + lg['realmmrag_finslides']['modes'].get('verify', 0)
nbl = lg['infovqa']['modes'].get('blind', 0) + lg['realmmrag_finslides']['modes'].get('blind', 0)
eq('label modes (record only; not in the paper since 2026-10-25)', (nver, nbl), (395, 5))
wp = V['ws_c_checks']['production']
eq('100 production ok', (wp['n'], wp['ok']), (100, 100))
chk('100 production text', 'We checked a sample of 100 of these queries by hand and found all of them correct.')

# ---------------------------------------------------------------- protocol
eq('cells', V['provenance']['backbones']['campaign_a']['n_cells'], 1683)
chk('cells text', 'These 1{,}683 cells sit in a second locked results file')
eq('max dev', f"{PQV['max_abs_dev_vs_store']:.1e}", '1.1e-16')
eq('B', (A['meta']['B_confirmatory'], A['meta']['B_exploratory']), (10000, 2000))
chk('B text', 'Confidence intervals: 10{,}000 bootstrap resamples of queries, stratified within subset.')
chk('B text 2', 'Exploratory intervals on the financial and look-alike pages use 2{,}000 resamples.')

# ---------------------------------------------------------------- tab:v11tests
h1j, h1r = CF['DH1']['clean_jpeg']['primary_V10'], CF['DH1']['registered']['primary_V10']
hd = CF['holm_D']['clean_jpeg']
# H1 and H3 rows: the registered per-query confirmatory family on ViDoRe V1 (canonical v1.0 sections)
CQ = C['registered']['confirmatory_holm_perquery']
hf = CQ['holm_family']
for key, lab, first in (('colqwen2_minus_dse', 'ColQwen2 $-$ DSE', True), ('colqwen2_minus_gme', 'ColQwen2 $-$ GME', False),
                        ('jina_multi_minus_single', 'jina multi $-$ single', False)):
    e = CQ['h1_contrasts'][key]
    hp = hf[key]['p_holm_m4']
    hp_s = f(hp, 2) if hp >= 0.995 else f(hp, 3)
    val = f"{m(e['effect_R_pt'], 3, True)} [{m(e['effect_R_pt_ci95'][0], 2, True)}, {m(e['effect_R_pt_ci95'][1], 2, True)}]"
    chk(f'T H1 {key}', f"{'H1 ' if first else ' '}& {lab} & {val} & --- & {hp_s} & no \\\\")
    eq(f'H1 {key} not rejected', hf[key]['reject_at_fwer05'], False)
h3c = C['registered']['h3']['confirmatory']
n3 = sum(v['targeted_minus_background_pts'] < 0 for v in C['registered']['h3']['per_model_visual10'].values())
eq('H3 10 models', len(C['registered']['h3']['per_model_visual10']), 10)
chk('T H3', f"H3 & targeted $-$ background & {m(h3c['effect_pts_targeted_minus_background'], 3)} [{m(h3c['ci95'][0], 3)}, {m(h3c['ci95'][1], 3)}] & {n3}/10 & {hf['h3_targeted_minus_background']['p_holm_m4']} & yes \\\\")
eq('H3 rejected', hf['h3_targeted_minus_background']['reject_at_fwer05'], True)
chk('T DH1', f"H4 & hard $-$ V1, defocus s4 & {m(h1j['delta'], 3)} [{m(h1j['delta_ci95'][0], 3)}, {m(h1j['delta_ci95'][1], 3)}] ({m(h1r['delta'], 3)}) & {h1j['n_negative']}/10 & {f(hd['DH1'], 3)} & yes \\\\")
eq('holm D same', CF['holm_D']['registered'], CF['holm_D']['clean_jpeg'])
c2j, c2r = CF['DH2']['clean_jpeg']['conditions'], CF['DH2']['registered']['conditions']
x, y = c2j['defocus_blur:3'], c2r['defocus_blur:3']
chk('T DH2 d3', f"H5 & tables $-$ text, defocus s3 & {m(x['dR'], 3)} [{m(x['dR_ci95'][0], 3)}, {m(x['dR_ci95'][1], 3)}] ({m(y['dR'], 3)}) & {x['n_systems_negative']}/10 & {f(hd['DH2'], 3)} & yes \\\\")
x, y = c2j['motion_blur:4'], c2r['motion_blur:4']
chk('T DH2 m4', f" & tables $-$ text, motion s4 & {m(x['dR'], 3)} [{m(x['dR_ci95'][0], 3)}, {m(x['dR_ci95'][1], 3)}] ({m(y['dR'], 3)}) & {x['n_systems_negative']}/10 & & \\\\")
c1r, c1j = CF['C1']['registered']['contrasts'], CF['C1']['clean_jpeg']['contrasts']
hc = CF['holm_C']
for key, lab, first in (('ColQwen2 - DSE', 'ColQwen2 $-$ DSE', True), ('ColQwen2 - GME', 'ColQwen2 $-$ GME', False),
                        ('jina-multi - jina-single', 'jina multi $-$ single', False)):
    a, b = c1r[key], c1j[key]
    tail = f" & --- & {hc['registered']['C1']} & yes \\\\" if first else ' & --- & & \\\\'
    chk(f'T C1 {key}', f"{lab} & {m(a['diff_pts'], 1, True)} [{m(a['diff_pts_ci95'][0], 1, True)}, {m(a['diff_pts_ci95'][1], 1, True)}] ({m(b['diff_pts'], 1, True)}){tail}")
    eq(f'C1 p {key}', (a['p_signflip_mc'], b['p_signflip_mc']), (0.0001, 0.0001))
eq('holm C1 both', (hc['registered']['C1'], hc['clean_jpeg']['C1']), (0.0002, 0.0002))
cj, cr = CF['C2']['clean_jpeg'], CF['C2']['registered']
chk('T C2', f"H7 & TC $-$ V1, defocus s2 & {m(cj['statistic_mean_diff_pts'], 2)} [{m(cj['ci95'][0], 2)}, {m(cj['ci95'][1], 2, True)}] ({m(cr['statistic_mean_diff_pts'], 2)}) & {cj['n_rows_positive']}/8 & {f(hc['clean_jpeg']['C2'], 2)} ({f(hc['registered']['C2'], 2)}) & no \\\\")
eq('decisions', (CF['decisions']['registered'], CF['decisions']['clean_jpeg']),
   ({'DH1': True, 'DH2': True, 'C1': True, 'C2': False},) * 2)

# ---------------------------------------------------------------- D-H1 text
chk('DH1 hard R', f"keeps $R={f(h1j['hard_fleet_R'], 3)}$ [{f(h1j['hard_fleet_R_ci95'][0], 3)}, {f(h1j['hard_fleet_R_ci95'][1], 3)}] on the hard split, against {f(h1j['v10_fleet_R'], 3)} [{f(h1j['v10_fleet_R_ci95'][0], 3)}, {f(h1j['v10_fleet_R_ci95'][1], 3)}] on ViDoRe V1")
chk('DH1 90/45', f"removes {round((1 - h1j['hard_fleet_R']) * 100)}\\% of retrieval quality on the financial pages and {round((1 - h1j['v10_fleet_R']) * 100)}\\% on ViDoRe V1")
s12 = CF['DH1']['clean_jpeg']['sensitivity_V12']
chk('DH1 V12', f"({m(s12['delta'], 3)}, {s12['n_negative']} of {s12['n_systems']})")
chk('DH1 binarised', f"made binary ({m(CF['DH1']['clean_jpeg']['check_D1_binarised_V10']['delta'], 3)})")
sa = CF['DH1']['clean_jpeg']['sensitivity_PSDa_dropped_queries']
ndrop = sum(len(v) for v in sa['dropped'].values())
eq('eight dropped', ndrop, 8)
chk('DH1 PSDa', f"without the eight audit-flagged queries ({m(sa['delta'], 3)})")

# ---------------------------------------------------------------- tab:drops_hard and its text
TT = A['type_tables']
# the v1.0 column must equal Table tab:drops of the same file
v10tab = dict(re.findall(r'(\w+?)\\?_?(\w*) & (?:B|Ph|C|G|P) & \.\d+ & \.\d+ & (-?[\d.]+) \[', TEX) and [])
drops_v10 = {}
for mt in re.finditer(r'([a-z]+(?:\\_[a-z]+)?\.?) & (?:B|Ph|C|G|P) & \.\d+ & \.\d+ & ([\d.]+) \[', TEX):
    drops_v10[mt.group(1).replace('\\_', '_')] = mt.group(2)
alias = {'jpeg_compr.': 'jpeg_compression', 'shadow_light.': 'shadow_lighting'}
drops_v10 = {alias.get(k, k): v for k, v in drops_v10.items()}
eq('tab:drops parsed 12', len(drops_v10), 12)
order = ['defocus_blur', 'motion_blur', 'ink_bleed', 'pixelate', 'resolution_loss', 'rotation', 'contrast',
         'perspective', 'brightness', 'shadow_lighting', 'bad_photocopy', 'jpeg_compression']
for t in order:
    s4 = TT[t]['s4']
    v10d = f(s4['v10_drop_pct'], 1)
    eq(f'V1 drop {t} vs tab:drops', v10d, drops_v10[t])
    hd_, lo, hi = s4['hard_drop_pct'], s4['hard_drop_pct_ci95'][0], s4['hard_drop_pct_ci95'][1]
    d1d = (1 - s4[f'{D1}_fleet_R']) * 100
    d2d = (1 - s4[f'{D2}_fleet_R']) * 100
    row = (f"{t.replace('_', chr(92) + '_')} & {v10d} & {tm(hd_, 1)} [{tm(lo, 1)}, {tm(hi, 1)}] & {tm(d1d, 1)} & {tm(d2d, 1)} & "
           f"{dot3(pd[D1][t])} / {dot3(pd[D2][t])} \\\\")
    chk(f'drops row {t}', row)
n5h = sum(TT[t]['s4']['hard_drop_pct'] < 5 for t in order)
n5v = sum(TT[t]['s4']['v10_drop_pct'] < 5 for t in order)
chk('under 5%', f'{["zero","one","two","three","four","five","six","seven","eight","nine"][n5h].capitalize()} of twelve types now cost under 5\\%, against {["zero","one","two","three","four","five","six","seven","eight","nine"][n5v]} on ViDoRe V1')
chk('s4 list', 'at s4, defocus blur costs {}\\%, motion blur {}\\%, ink bleed {}\\%, pixelate {}\\% and resolution loss {}\\%'.format(
    *[f(TT[t]['s4']['hard_drop_pct'], 1) for t in ('defocus_blur', 'motion_blur', 'ink_bleed', 'pixelate', 'resolution_loss')]))
px = TT['pixelate']['s4']
chk('pixelate D2/D1', f"(pixelate costs {f((1 - px[f'{D2}_fleet_R']) * 100, 1)}\\% on D2 and {f((1 - px[f'{D1}_fleet_R']) * 100, 1)}\\% on D1)")
ro = TT['rotation']['s4']
chk('rotation', f"Rotation costs {f(ro['hard_drop_pct'], 1)}\\% [{f(ro['hard_drop_pct_ci95'][0], 1)}, {f(ro['hard_drop_pct_ci95'][1], 1)}], against {f(ro['v10_drop_pct'], 1)}\\% on ViDoRe V1")
rd = sorted([pd[D1]['rotation'], pd[D2]['rotation']])
chk('rotation dcer', f"its \\dcer{{}} of {f(rd[0], 2)}--{f(rd[1], 2)} would suggest")
mo = A['monotonicity']
chk('monotone', f"With the clean point included and a 0.01 tolerance, {f(mo[D1]['clean_inclusive_pct'], 1)}\\% (D1) and {f(mo[D2]['clean_inclusive_pct'], 1)}\\% (D2) of the V10 ladders are monotone. With the lossless clean point, the baseline of the {f(mo['v10']['clean_inclusive_pct'], 1)}\\% on ViDoRe V1, the rates are {f(G['monotonicity'][D1]['clean_inclusive_pct'], 1)}\\% and {f(G['monotonicity'][D2]['clean_inclusive_pct'], 1)}\\%.")
eq('V1 ladders same under both (V1 has one baseline)', G['monotonicity']['v10']['clean_inclusive_pct'], mo['v10']['clean_inclusive_pct'])

# ---------------------------------------------------------------- legibility
own = L['own_subset_panel']
chk('leg r', f"Over the {own['pooled_D1_D2']['n']} V10 cells, $r={f(own['pooled_D1_D2']['r_R_dCER'], 3)}$, against ${f(L['v10_reference']['visual10']['r_R_dCER'], 3)}$ on ViDoRe V1")
chk('leg slope', f"gives ${f(own['regression_dndcg_on_dcer']['slope_pts_per_unit_cer'], 1)}$ points per unit ($R^2={f(own['regression_dndcg_on_dcer']['r2'], 2)}$), against ${f(L['v10_reference']['regression']['slope_pts_per_unit_cer'], 1)}$ ($R^2={f(L['v10_reference']['regression']['r2'], 2)}$)")
chk('leg ssim', f"SSIM correlates with $R$ at $+{f(own['pooled_D1_D2']['r_R_SSIM'], 3)}$, but once \\dcer{{}} is held fixed its partial correlation turns negative (${f(own['pooled_D1_D2']['partial_R_SSIM_given_CER'], 3)}$)")
ps_ = own['per_subset']
chk('leg per subset', f"($r={f(ps_[D1]['r_R_dCER'], 3)}$ on D1 and ${f(ps_[D2]['r_R_dCER'], 3)}$ on D2)")
chk('leg v10 panel', f"($r={f(L['v10_condition_level']['pooled_D1_D2']['r_R_dCER'], 3)}$)")
cc = V['clustered_ci']['v11_legibility']['condition_clusters']
chk('leg CR1', f"(upper bound ${f(cc['ci95'][1], 2)}$; CR1, {cc['n_clusters']} conditions, $t$ with {cc['t_df']}\\,df)")
eq('leg CR1 excludes 0', cc['ci95'][1] < 0, True)

# ---------------------------------------------------------------- D-H2 text, D-H3, other strata
ss = CF['DH2']['clean_jpeg']['strata_sizes']
chk('DH2 sizes', f"On D1, {ss['Table']} queries are answered by a table, {ss['Text']} by text and {ss['Chart']} by a chart")
x, y = c2j['defocus_blur:3'], c2j['motion_blur:4']
chk('DH2 d3 text', f"keeps $R={f(x['fleet_R_table'], 3)}$ on them and {f(x['fleet_R_text'], 3)} on text-answered queries ($\\Delta R={f(x['dR'], 3)}$ [${f(x['dR_ci95'][0], 3)}$, ${f(x['dR_ci95'][1], 3)}$])")
chk('DH2 m4 text', f"at motion blur s4 it keeps {f(y['fleet_R_table'], 3)} against {f(y['fleet_R_text'], 3)} ($\\Delta R={f(y['dR'], 3)}$ [${f(y['dR_ci95'][0], 3)}$, ${f(y['dR_ci95'][1], 3)}$])")
chk('DH2 perm', f"shuffling the labels gives $p\\le{max(x['p_label_permutation'], y['p_label_permutation'])}$")
chk('DH2 multilabel', f"the gap shrinks to ${f(x['multilabel_view_dR'], 3)}$ and ${f(y['multilabel_view_dR'], 3)}$ but keeps its sign")
dh3 = A['DH3_DH4']['DH3']
eq('DH3 16', len(dh3), 16)
eq('DH3 none significant', any(v['q_bh'] <= 0.05 for v in dh3.values()), False)
ct = [v['dR'] for k, v in dh3.items() if k.startswith('Chart-Table')]
eq('DH3 chart-table 8 positive', (len(ct), all(d > 0 for d in ct)), (8, True))
inf = V['strata']['registered']['infovqa']
a2, a4 = inf['figure_minus_text']['defocus_blur:2'], inf['figure_minus_text']['defocus_blur:4']
chk('infovqa s2', f"($\\Delta R=+{f(a2['dR'], 2)}$ [{f(a2['ci95'][0], 2)}, {f(a2['ci95'][1], 2)}]; not significant after correction)")
eq('infovqa s2 q>0.05', a2['q_bh'] > 0.05, True)
chk('infovqa s4', f"(${'+' if a4['dR'] >= 0 else ''}{f(a4['dR'], 2)}$ [${f(a4['ci95'][0], 2)}$, {f(a4['ci95'][1], 2)}])")
eq('infovqa prediction', inf['prediction_b']['figure_loses_more_at_s2'], False)
fs = V['strata']['finslides_clean_jpeg']['table_minus_text']
b3, b4 = fs['defocus_blur:3'], fs['motion_blur:4']
chk('D2 strata', f"($\\Delta R={f(b3['dR'], 2)}$ [${f(b3['ci95'][0], 2)}$, ${f(b3['ci95'][1], 2)}$] at defocus s3 and ${f(b4['dR'], 2)}$ [${f(b4['ci95'][0], 2)}$, ${f(b4['ci95'][1], 2)}$] at motion blur s4)")

# ---------------------------------------------------------------- OCR
eq('OCR D1 clean both 0.501', (f(clean[TESS]['D1_clean_ndcg5'], 3), f(clean[SUR]['D1_clean_ndcg5'], 3)), ('0.501', '0.501'))
v10d1 = sum(clean[x]['D1_clean_ndcg5'] for x in V10) / 10
v10d2 = sum(clean[x]['D2_clean_ndcg5'] for x in V10) / 10
chk('OCR D1 text', f"it scores 0.501 with either engine, against {f(v10d1, 3)} for the V10 fleet, and beats ColPali ({f(clean[CPALI]['D1_clean_ndcg5'], 3)})")
o2 = [clean[x]['D2_clean_ndcg5'] for x in (TESS, SUR, BGE)]
chk('OCR D2 text', f"On clean slides the OCR rows trail ({f(min(o2), 2)}--{f(max(o2), 2)}, against {f(v10d2, 3)})")
sw = A['ocr_vs_visual']['engine_swap']
chk('swap', f"Surya keeps a mean $R$ of {f(sw['mean_R_surya_bm25'], 3)} over the {sw['n_pairs']} corrupted (set, condition) pairs of the financial and look-alike pages (primary queries on TC), against {f(sw['mean_R_tesseract'], 3)} for Tesseract, a gap of {round((sw['mean_R_surya_bm25'] - sw['mean_R_tesseract']) * 100)} $R$ points ({f(sw['v10_reference']['mean_R_diff_surya_minus_tesseract'] * 100, 1)} on M49), and it is ahead on all {sw['surya_ahead']} pairs")
eq('swap: ahead on all pairs', sw['surya_ahead'], sw['n_pairs'])
eq('M49 pairs', sw['v10_reference']['n_matched_corrupted_pairs'], 49)
eq('swap all ahead', sw['surya_ahead'], sw['n_pairs'])
po = A['ocr_vs_visual']['per_subset']
chk('ink s4', f"it keeps $R={f(po[D1]['ink_bleed:4'][SUR]['R'], 2)}$ on D1 and {f(po[D2]['ink_bleed:4'][SUR]['R'], 2)} on D2, against {f(po[D1]['ink_bleed:4']['V10']['R'], 2)} and {f(po[D2]['ink_bleed:4']['V10']['R'], 2)} for the V10 fleet")
chk('defocus s4 D1', f"(defocus s4 on D1: {f(po[D1]['defocus_blur:4'][SUR]['R'], 2)} for Surya, {f(po[D1]['defocus_blur:4']['V10']['R'], 2)} for the fleet)")
eq('OCR rows first', po[D1]['defocus_blur:4'][SUR]['R'] < po[D1]['defocus_blur:4']['V10']['R'], True)

# ---------------------------------------------------------------- architecture
H = A['H1_hard']
def ci_pts(k):
    v = H[k]
    return f"{m(v['hard_diff_R_pts'], 2, True)} [{m(v['hard_ci95_pts'][0], 2, True)}, {m(v['hard_ci95_pts'][1], 2, True)}]"
chk('H1 dse', f"ColQwen2 exceeds DSE by {ci_pts('colqwen2_minus_dse')} $R$ points")
chk('H1 gme', f"and GME by {ci_pts('colqwen2_minus_gme')}")
chk('H1 jina', f"exceeds its single-vector one by {ci_pts('jina_multi_minus_single')}")
cap = A['per_system']['capacity']
chk('capacity', f"at $r=+{f(cap['r_meanR_s24_size_hard'], 2)}$. Against the lossless clean page, the baseline of the $+{f(cap['r_meanR_s24_size_v10'], 2)}$ on ViDoRe V1, the correlation is only $+{f(G['per_system']['capacity']['r_meanR_s24_size_hard'], 2)}$.")
HRl = G['H1_hard']
chk('H1 lossless lead', f"ColQwen2 would lead by {m(HRl['colqwen2_minus_dse']['hard_diff_R_pts'], 2, True)} and {m(HRl['colqwen2_minus_gme']['hard_diff_R_pts'], 2, True)} points")
PS = A['per_system']['per_system']
d4 = {x: PS[x]['defocus4_hard'] for x in V12}
eq('Nemotron max def4', max(d4, key=d4.get), NEM)
eq('ColModernVBERT min def4', min(d4, key=d4.get), CMVB)
chk('def4 text', f"($R={f(d4[NEM], 3)}$ at defocus s4) and ColModernVBERT the least ({f(d4[CMVB], 3)})")
D6 = A['DH6']
G6 = G['DH6']
JP = json.loads((REPO / 'docs/v1_1/campaign_a/analysis/jpeg_path_check.json').read_text(encoding='utf-8'))


def spearman(a, b, keys):
    def ranks(d):
        order = sorted(keys, key=lambda k: d[k])
        return {k: i for i, k in enumerate(order)}
    ra, rb = ranks(a), ranks(b)
    n = len(keys)
    return 1 - 6 * sum((ra[k] - rb[k]) ** 2 for k in keys) / (n * (n * n - 1))


rho_jpeg_path = spearman(D6['hard_flat_R_V10'], JP['league_flat_RJ']['v10'], V10)
eq('DH6 consistent pairings agree', (f(G6['rho_V10_flat48'], 2), f(rho_jpeg_path, 2), f(JP['league_flat_RJ']['rho'], 2)), ('0.87', '0.87', '0.87'))
eq('DH6 criterion met', G6['rho_V10_flat48'] >= G6['criterion'] and rho_jpeg_path >= G6['criterion'], True)
chk('DH6 flat', f"agrees with ViDoRe V1's at $\\rho={f(G6['rho_V10_flat48'], 2)}$ [{f(G6['rho_V10_ci95'][0], 2)}, {f(G6['rho_V10_ci95'][1], 2)}].")
chk('DH6 jpeg path', f"against the JPEG-path estimate on ViDoRe V1 (again {f(rho_jpeg_path, 2)})")
chk('DH6 s24', f"At s2 and s4, with all twelve visual systems and the lossless page on both sides, $\\rho={f(G6['rho_V12_s24'], 2)}$ [{f(G6['rho_V12_ci95'][0], 2)}, {f(G6['rho_V12_ci95'][1], 2)}]")
chk('DH6 mixed', f"would give only $\\rho={f(D6['rho_V10_flat48'], 2)}$ [{f(D6['rho_V10_ci95'][0], 2)}, {f(D6['rho_V10_ci95'][1], 2)}]")
fl = sorted((PS[x]['flat_hard'] for x in V10), reverse=True)
eq('top four within 0.003', fl[0] - fl[3] < 0.003, True)

# ---------------------------------------------------------------- tab:league_hard
names = {GME: 'GME', CQ2: 'ColQwen2', OPS: 'Ops-Colqwen3-4B', DSE: 'DSE', JM: 'jina-v4 (multi)', JS: 'jina-v4 (single)',
         QW3: 'Qwen3-VL-Embedding-2B', CQ25: 'ColQwen2.5', CMVB: 'ColModernVBERT', CPALI: 'ColPali v1.3',
         NEM: 'Nemotron-ColEmbed-v2$^\\dagger$', TOM: 'Tomoro-ColQwen3-8B$^\\dagger$'}
order10 = sorted(V10, key=lambda x: -PS[x]['flat_hard'])
for x in order10 + [NEM, TOM]:
    p = PS[x]
    v1 = p['v10_flat'] if x in V10 else p['v10_s24']
    row = (f"{names[x]} & {f(clean[x]['D1_clean_ndcg5'], 3)} & {f(clean[x]['D2_clean_ndcg5'], 3)} & {f(p['flat_hard'], 3)} "
           f"[{f(p['flat_hard_ci95'][0], 3)}, {f(p['flat_hard_ci95'][1], 3)}] & {f(p['defocus4_hard'], 3)} & {f(v1, 3)} \\\\")
    chk(f'league row {names[x]}', row)
    if x in V10:   # the V1 column must equal Table tab:league of the same file
        chk(f'league V1 {names[x]} vs tab:league', f"{names[x]} & {f(p['v10_flat'], 3)} [")
    else:
        eq(f'{names[x]} flat = s24 on reduced grid', p['flat_n_conditions'], 24)
fv = A['per_system']['fleet_V10']
chk('league V10 fleet', f"V10 fleet & {f(v10d1, 3)} & {f(v10d2, 3)} & {f(fv['flat_hard'], 3)} & {f(fv['defocus4_hard'], 3)} & {f(fv['v10_flat'], 3)} \\\\")
chk('league nem/tom V1 in text', f"Nemotron leads in mean $R$ ({f(PS[NEM]['v10_s24'], 3)}; Tomoro {f(PS[TOM]['v10_s24'], 3)}")

# ---------------------------------------------------------------- template collapse
acc = {k: v['acc'] for k, v in CF['C1']['registered']['accuracy_clean_primary'].items()}
chk('C1 single', f"DSE {f(acc[DSE], 3)}, GME {f(acc[GME], 3)}, jina single {f(acc[JS], 3)}, and Qwen3-VL-Embedding {f(acc[QW3], 3)}. So does BGE-M3 over Surya's transcripts ({f(acc[BGE], 3)})")
eq('single near chance (<0.15)', max(acc[x] for x in (DSE, GME, JS, QW3, BGE)) < 0.15, True)
eq('CMVB = OPS at 3 dp', f(acc[CMVB], 3), f(acc[OPS], 3))
chk('C1 multi', f"Nemotron {f(acc[NEM], 3)}, Tomoro {f(acc[TOM], 3)}, ColModernVBERT and Ops-Colqwen3-4B {f(acc[CMVB], 3)}, jina multi {f(acc[JM], 3)}, ColQwen2.5 {f(acc[CQ25], 3)}, ColQwen2 {f(acc[CQ2], 3)} and ColPali {f(acc[CPALI], 3)}")
chk('C1 BM25', f"({f(acc[SUR], 3)} with Surya, {f(acc[TESS], 3)} with Tesseract)")
chk('C1 contrasts text', f"ColQwen2 exceeds DSE by {f(c1r['ColQwen2 - DSE']['diff_pts'], 1)} accuracy points and GME by {f(c1r['ColQwen2 - GME']['diff_pts'], 1)}, and jina's multi-vector readout exceeds the single-vector readout of the same checkpoint by {f(c1r['jina-multi - jina-single']['diff_pts'], 1)} ($p=0.0001$ each")
TCL = A['TC_ladders']['per_row']
s4m = [TCL[x]['defocus_blur:4']['acc_wf'] for x in MULTI8]
chk('collapse s4 range', f"fall to {f(min(s4m), 2)}--{f(max(s4m), 2)} at s4")
wf = A['ocr_vs_visual']['withinfamily_acc_TC']
chk('surya ladder', f"(0{f(wf['defocus_blur:2'][SUR], 2)[1:]} at s2, {f(wf['defocus_blur:3'][SUR], 2)} at s3) and then collapses ({f(wf['defocus_blur:4'][SUR], 2)} at s4)")
chk('tess ladder', f"degrades from s1 on ({f(wf['defocus_blur:1'][TESS], 2)}) and is near chance by s3 ({f(wf['defocus_blur:3'][TESS], 2)})")
rot = [(TCL[x]['clean']['acc_wf'] - TCL[x]['rotation:4']['acc_wf']) * 100 for x in MULTI8]
rot_rel = [(TCL[x]['clean']['acc_wf'] - TCL[x]['rotation:4']['acc_wf']) / TCL[x]['clean']['acc_wf'] * 100 for x in MULTI8]
chk('rotation TC', f"costs the multi-vector systems {round(min(rot))} to {round(max(rot))} accuracy points ({round(min(rot_rel))}\\% to {round(max(rot_rel))}\\% of their clean accuracy), against {f(ro['hard_drop_pct'], 1)}\\% of nDCG@5")
c3 = A['C3']['summary']['defocus_blur:3']
eq('C3 d3 6/6/6', (c3['n_rows'], c3['n_positive'], c3['n_positive_significant_bh']), (6, 6, 6))
eq('C3 registered d3 6/6', G['C3']['summary']['defocus_blur:3']['n_positive_significant_bh'], 6)
chk('C2 text', f"the difference is {m(cj['statistic_mean_diff_pts'], 2)} points [{m(cj['ci95'][0], 2)}, {m(cj['ci95'][1], 2, True)}], positive for four of the eight multi-vector systems (Holm $p={f(hc['clean_jpeg']['C2'], 2)}$)")
eq('C2 4 positive', cj['n_rows_positive'], 4)
chk('C2 s2 keep', f"keep nearly all of their clean accuracy ({f(wf['defocus_blur:2']['multi8'], 2)} against {f(wf['clean']['multi8'], 2)})")
cv = V['c4_after_check']['registered']['variants']
c4w = cv['without_wrong']          # the paper reports C4 without the one wrong query (Appendix A)
chk('C4', f"Without the one wrong query, $\\rho={f(c4w['rho_15'], 2)}$ [${f(c4w['rho_15_ci95'][0], 2)}$, {f(c4w['rho_15_ci95'][1], 2)}] over the 15 systems and {f(c4w['rho_12_visual'], 2)} [{f(c4w['rho_12_ci95'][0], 2)}, {f(c4w['rho_12_ci95'][1], 2)}] over the twelve visual systems;")
eq('C4 without wrong = 227 queries', c4w['n_queries'], 227)
rt = [clean[x]['RT_star_acc_clean'] for x in ALL15]
chk('RT easy', f"for {round(min(rt) * 100)}--{round(max(rt) * 100)}\\% of queries (chance {round(G['clean']['chance']['RT_star_mean'] * 100)}\\%)")
wr = V['ws_c_checks']['real_template']
import glob as _glob
_mk = {}
for _p in sorted(_glob.glob(str(REPO / 'docs/v1_1/ws_c/review/marks/real_template_marks_*.json'))):
    _mk['revised' if 'revised' in _p else 'original'] = json.loads(Path(_p).read_text(encoding='utf-8'))['counts']
eq('RT first pass 88/12', (_mk['original'].get('ok'), _mk['original'].get('ambiguous'), _mk['original'].get('wrong', 0)), (88, 12, 0))
eq('RT final = canonical', (_mk['revised'].get('ok'), _mk['revised'].get('ambiguous'), _mk['revised'].get('wrong')), (wr['n_ok'], wr['n_ambiguous'], wr['n_wrong']))
chk('RT checks', f"with a second look, made with an AI assistant, at the {_mk['original']['ambiguous']} unclear ones: {wr['n_ok']} are correct, {wr['n_ambiguous']} ambiguous and {wr['n_wrong']} wrong")
chk('C4 variants', f"without the ambiguous ones as well, $\\rho$ is {f(cv['without_wrong_and_ambiguous']['rho_15'], 2)}.")
eq('C4 lists', (len(V['c4_after_check']['registered']['wrong_dropped']), len(V['c4_after_check']['registered']['ambiguous'])), (1, 7))

# ---------------------------------------------------------------- tab:registered
# The canonical registered upper bound -0.4305 is a 6-dp midpoint; the unrounded value from
# analysis_v1_1.dh1() (same seeded bootstrap) is -0.4305003750806817, which rounds to -0.431.
eq('registered DH1 hi is the 6-dp midpoint', h1r['delta_ci95'][1], -0.4305)
H1R_HI = -0.4305003750806817
rows = [
    ('H4: $\\Delta R$ (hard $-$ V1), defocus s4', f"{m(h1j['delta'], 3)} [{m(h1j['delta_ci95'][0], 3)}, {m(h1j['delta_ci95'][1], 3)}]",
     f"{m(h1r['delta'], 3)} [{m(h1r['delta_ci95'][0], 3)}, {m(H1R_HI, 3)}]"),
    ('H4: hard-split fleet $R$, defocus s4', f(h1j['hard_fleet_R'], 3), f(h1r['hard_fleet_R'], 3)),
    ('H5: $\\Delta R$, defocus s3 / motion s4', f"{m(c2j['defocus_blur:3']['dR'], 3)} / {m(c2j['motion_blur:4']['dR'], 3)}",
     f"{m(c2r['defocus_blur:3']['dR'], 3)} / {m(c2r['motion_blur:4']['dR'], 3)}"),
    ('H6: contrasts (accuracy points)', ' / '.join(m(c1j[k]['diff_pts'], 1, True) for k in c1j),
     ' / '.join(m(c1r[k]['diff_pts'], 1, True) for k in c1r)),
    ('H7: points [CI]', f"{m(cj['statistic_mean_diff_pts'], 2)} [{m(cj['ci95'][0], 2)}, {m(cj['ci95'][1], 2, True)}]",
     f"{m(cr['statistic_mean_diff_pts'], 2)} [{m(cr['ci95'][0], 2)}, {m(cr['ci95'][1], 2, True)}]"),
    ('H7: Holm $p$', f(hc['clean_jpeg']['C2'], 2), f(hc['registered']['C2'], 2)),
]
Lr = G['legibility']['own_subset_panel']
rows.append(('Legibility: $r$, slope, $R^2$',
             f"{m(own['pooled_D1_D2']['r_R_dCER'], 3)}, {m(own['regression_dndcg_on_dcer']['slope_pts_per_unit_cer'], 1)}, {f(own['regression_dndcg_on_dcer']['r2'], 2)}",
             f"{m(Lr['pooled_D1_D2']['r_R_dCER'], 3)}, {m(Lr['regression_dndcg_on_dcer']['slope_pts_per_unit_cer'], 1)}, {f(Lr['regression_dndcg_on_dcer']['r2'], 2)}"))
TR = G['type_tables']
rows.append(('s4 drop (\\%): defocus / motion / ink', ' / '.join(f(TT[t]['s4']['hard_drop_pct'], 1) for t in order[:3]),
             ' / '.join(f(TR[t]['s4']['hard_drop_pct'], 1) for t in order[:3])))
rows.append(('s4 drop (\\%): pixelate / resolution / rotation', ' / '.join(f(TT[t]['s4']['hard_drop_pct'], 1) for t in order[3:6]),
             ' / '.join(f(TR[t]['s4']['hard_drop_pct'], 1) for t in order[3:6])))
rows.append(('Monotone ladders (\\%), D1 / D2', f"{f(mo[D1]['clean_inclusive_pct'], 1)} / {f(mo[D2]['clean_inclusive_pct'], 1)}",
             f"{f(G['monotonicity'][D1]['clean_inclusive_pct'], 1)} / {f(G['monotonicity'][D2]['clean_inclusive_pct'], 1)}"))
rows.append(('Cells with $R>1.02$, D1 / D2', f"{A['R_above_one'][D1]['n_R_gt_1_02']} / {A['R_above_one'][D2]['n_R_gt_1_02']}",
             f"{G['R_above_one'][D1]['n_R_gt_1_02']} / {G['R_above_one'][D2]['n_R_gt_1_02']}"))
HR = G['H1_hard']
rows.append(('Matched-backbone contrasts ($R$ points)',
             ' / '.join(m(H[k]['hard_diff_R_pts'], 2, True) for k in ('colqwen2_minus_dse', 'colqwen2_minus_gme', 'jina_multi_minus_single')),
             ' / '.join(m(HR[k]['hard_diff_R_pts'], 2, True) for k in ('colqwen2_minus_dse', 'colqwen2_minus_gme', 'jina_multi_minus_single'))))
rows.append(('$r$(size, mean $R$ at s2 and s4)', f(cap['r_meanR_s24_size_hard'], 2), f(G['per_system']['capacity']['r_meanR_s24_size_hard'], 2)))
rows.append(('$\\rho$ with V1 (lossless): all / s2, s4', f"{f(D6['rho_V10_flat48'], 2)} / {f(D6['rho_V12_s24'], 2)}",
             f"{f(G['DH6']['rho_V10_flat48'], 2)} / {f(G['DH6']['rho_V12_s24'], 2)}"))
swr = G['ocr_vs_visual']['engine_swap']
rows.append(('Engine swap: mean $R$, Surya / Tesseract', f"{f(sw['mean_R_surya_bm25'], 3)} / {f(sw['mean_R_tesseract'], 3)}",
             f"{f(swr['mean_R_surya_bm25'], 3)} / {f(swr['mean_R_tesseract'], 3)}"))
rows.append(('Real slide families: $\\rho$, 15 systems', f(A['C4']['rho_15'], 2), f(G['C4']['rho_15'], 2)))
for lab, a, b in rows:
    chk(f'registered row {lab}', f'{lab} & {a} & {b} \\\\')

# ---------------------------------------------------------------- v1.0 sensitivity CIs, appendix, limitations
vd = V['clustered_ci']['v10_dissociation']
chk('v10 cond clusters', f"is $[{f(vd['condition_clusters']['ci95'][0], 2)},{f(vd['condition_clusters']['ci95'][1], 2)}]$. It uses the CR1 sandwich estimator and a $t$ distribution with {vd['condition_clusters']['t_df']}\\,df")
sc = vd['subset_clusters_reproduced']
chk('v10 subset clusters', f"the CI is $[{f(sc['ci95_t_df9'][0], 3)},{f(sc['ci95_t_df9'][1], 3)}]$ ($t$ with 9\\,df)")
jb = max(abs(x['diff']) for x in V['jpeg_control']['jina_batch_check']['cells'])
eq('jina batch control 4 cells', len(V['jpeg_control']['jina_batch_check']['cells']), 4)
FC = C['factcheck_2026_10']
jd = FC['jina_batch_d1']
eq('jina batch D1 10 cells', jd['n_cells'], 10)
jmax = max(jb, jd['max_abs_diff'])
eq('jina batch 16 record', 'batch16_sha256' in jd and 'batch-16' in jd['note'], True)
chk('jina text', f"On these pages jina-v4 ran with a page batch of 4 instead of the 16 used on ViDoRe V1, to fit 24\\,GB cards; on the {jd['n_cells'] + 4} cells computed with both batch sizes, the batch changes nDCG@5 by at most {f(math.ceil(jmax * 1e4) / 1e4, 4)}")  # an upper bound rounds up
# other fact-check numbers (canonical factcheck_2026_10 and earlier sections)
rot = FC['rotation_s4_surya_panel']
chk('surya rotation', f"On the same six subsets the V10 fleet keeps $R={f(rot['fleet_V10_macro'], 3)}$, so on average the Surya rows lose no more than the fleet. Still, Surya$\\to$BM25 is below the fleet on five of the six subsets; arxivqa ($R={f(rot['ocr_rows']['ocr/bm25-surya']['per_subset']['arxivqa'], 3)}$) lifts its average.")
eq('surya rows lose no more on average', all(v['macro'] >= rot['fleet_V10_macro'] for v in rot['ocr_rows'].values()), True)
eq('surya bm25 below fleet 5 of 6', rot['ocr_rows']['ocr/bm25-surya']['n_subsets_below_fleet'], 5)
chk('surya rotation macro', f"stay at {f(rot['ocr_rows']['ocr/bm25-surya']['macro'], 3)}/{f(rot['ocr_rows']['ocr/bge-m3-surya']['macro'], 3)} (BM25/BGE-M3; a six-subset macro)")
shc = FC['shiftproject_clean']
chk('tesseract shiftproject', f"clean score of {f(shc['tesseract_clean_ndcg5'], 3)} lies within the visual systems' range ({f(shc['visual12_min'], 3)}--{f(shc['visual12_max'], 3)})")
eqc = FC['equivalence_checks']
chk('gpu checks', f"each machine re-scored {eqc['n_cells_min']} to {eqc['n_cells_max']} tabfquad cells of the ViDoRe V1 grid to within 0.01 nDCG@5 of the stored values (largest difference {eqc['max_abs_diff']:.4f})")
eq('gpu checks within 0.01', eqc['max_abs_diff'] <= 0.01, True)
PL = C['template_collapse_pilot']
chk('pilot DSE exact', f"DSE sits at {PL['headline']['dse_clean_acc']}, not distinguishable from chance")
chk('pilot JPEG exact', f"JPEG s4 costs almost nothing ({PL['headline']['colmodernvbert_jpeg_s4_acc']})")
eq('pilot cross-family perfect', PL['dse_verification']['company_augmented_crossfamily_acc'], 1.0)
_pc = json.loads((REPO / 'docs/paper/template_collapse_pilot.json').read_text(encoding='utf-8'))['retrievers']['colmodernvbert']['conditions']['clean']
chk('pilot strata exact', f"({_pc['figure']['acc']:.4f} vs.\\ {_pc['table']['acc']:.4f})")
chk('pilot cross-family text', 'cross-family retrieval becomes perfect once the company name is restored')
rk = lambda d: {mm: i + 1 for i, mm in enumerate(sorted(d, key=lambda k: -d[k]))}
eq('Qwen3 rank 1 on V1, 7 on hard', (rk(D6['v10_flat_R_V10'])[QW3], rk(D6['hard_flat_R_V10'])[QW3]), (1, 7))
eq('Qwen3 rank 7 on the V1 JPEG-path estimate', rk(JP['league_flat_RJ']['v10'])[QW3], 7)
chk('DH6 cause', 'Qwen3-VL-Embedding-2B is first on ViDoRe V1 against the lossless page but seventh on both corpora through the JPEG path')
# V1 top four inside the container effect; Gen 3 order reverses on the JPEG-path estimate
v1f = sorted(G6['v10_flat_R_V10'].values(), reverse=True)
eq('V1 top four within 0.004', v1f[0] - v1f[3] < 0.004, True)
chk('V1 top four text', 'The top four systems lie within 0.004 in mean $R$, less than the effect of how the clean page is stored (on the JPEG-path estimate, Qwen3-VL-Embedding-2B ranks seventh), so their order is not resolved.')
jv = JP['league_flat_RJ']['v10']
eq('Gen 3 reverses on the JPEG-path estimate', jv[QW3] < jv[OPS], True)
chk('Gen 3 text', f"the order reverses ({f(jv[QW3], 3)} against {f(jv[OPS], 3)})")
# container ratios (twenty-fourth note (i)) and the V1 statement the plan promised
CRt = V['jpeg_control']['container_ratio']
pairs = [(x, s_) for x in V12 for s_ in (D1, D2)]
eq('container within 3% for 18 of 24 visual pairs', sum(abs(CRt[x][s_]['CR'] - 1) <= 0.03 for x, s_ in pairs), 18)
eq('container OCR rows within 3%', all(abs(CRt[x][s_]['CR'] - 1) <= 0.03 for x in (TESS, SUR, BGE) for s_ in (D1, D2)), True)
pct = lambda v: f"{100 * (v - 1):.1f}"
c1, c2 = CRt[CQ2][D1], CRt[CQ2][D2]
chk('container colqwen2', f"ColQwen2, which scores {pct(c1['CR'])}\\% [{pct(c1['CR_ci95'][0])}, {pct(c1['CR_ci95'][1])}] higher with the JPEG-stored page on D1 and {pct(c2['CR'])}\\% [{pct(c2['CR_ci95'][0])}, {pct(c2['CR_ci95'][1])}] higher on D2")
chk('container others', f"The other exceptions are DSE ({pct(CRt[DSE][D1]['CR'])}\\% and {pct(CRt[DSE][D2]['CR'])}\\%), Qwen3-VL-Embedding-2B ({pct(CRt[QW3][D2]['CR'])}\\% on D2) and GME ({pct(CRt[GME][D1]['CR'])}\\% on D1)")
outside = sorted((x, s_) for x, s_ in pairs if abs(CRt[x][s_]['CR'] - 1) > 0.03)
eq('container exceptions named', outside, sorted([(CQ2, D1), (CQ2, D2), (DSE, D1), (DSE, D2), (QW3, D2), (GME, D1)]))
jcr = JP['container_ratio']
eq('V1 proxy medians within 0.5%', all(abs(v['v10_median'] - 1) <= 0.005 for v in jcr.values()), True)
chk('V1 proxy range', f"single system--subset ratios range from {f(min(v['v10_min'] for v in jcr.values()), 3)} to {f(max(v['v10_max'] for v in jcr.values()), 3)}.")
eq('JPEG-path conditions', JP['J_conditions'], ['bad_photocopy:2', 'shadow_lighting:2'])
# FinSlides author-label sensitivity (sixth note: reported beside it)
sen = V['strata']['registered']['realmmrag_finslides']['sensitivity_reviewed_200']
chk('label sensitivity', f"(${f(sen['author_labels']['defocus_blur:3'], 2)}$ and ${f(sen['author_labels']['motion_blur:4'], 2)}$, against ${f(sen['model_labels']['defocus_blur:3'], 2)}$ and ${f(sen['model_labels']['motion_blur:4'], 2)}$); only {sen['model_labels']['n_text']} to {sen['author_labels']['n_text']} of these items are text-answered.")
chk('kappa D2', f"D2 fails ($\\kappa={f(lg['realmmrag_finslides']['kappa_primary'], 2)}$)")
chk('chart stratum', f"its chart stratum is small ({ss['Chart']} queries)")

# ---------------------------------------------------------------- coverage pass (2026-10-17)
if 'ps0_exploratory' in C:
    P = C['ps0_exploratory']
    T = P['tatdqa_strata']
    sc_ = T['strata_counts']
    chk('tatdqa counts', "736, 381 and 546 questions")
    eq('tatdqa counts canon', (sc_['table'], sc_['text'], sc_['table-text']), (736, 381, 546))
    ct = T['contrasts_table_minus_text']
    eq('tatdqa primary set', sorted(k for k, v in ct.items() if v['primary']),
       ['defocus_blur:2', 'defocus_blur:3', 'defocus_blur:4', 'motion_blur:4'])
    d2_, d3_, d4_, m4_ = ct['defocus_blur:2'], ct['defocus_blur:3'], ct['defocus_blur:4'], ct['motion_blur:4']
    chk('tatdqa d2', f"$\\Delta R={f(d2_['dR'], 3)}$ [${f(d2_['dR_ci95'][0], 3)}$, ${f(d2_['dR_ci95'][1], 3)}$] at defocus s2")
    eq('tatdqa d2 page-cluster CI includes 0', d2_['dR_page_cluster_ci95'][0] < 0 < d2_['dR_page_cluster_ci95'][1], True)
    chk('tatdqa d3', f"${f(d3_['dR'], 3)}$ [${f(d3_['dR_ci95'][0], 3)}$, ${f(d3_['dR_ci95'][1], 3)}$] at s3")
    chk('tatdqa m4', f"${f(m4_['dR'], 3)}$ [${f(m4_['dR_ci95'][0], 3)}$, ${f(m4_['dR_ci95'][1], 3)}$] at motion blur s4")
    chk('tatdqa d4', f"($R={f(d4_['R_table'], 2)}$ and {f(d4_['R_text'], 2)}), and the gap is not significant (${f(d4_['dR'], 3)}$ [${f(d4_['dR_ci95'][0], 3)}$, $+{f(d4_['dR_ci95'][1], 3)}$])")
    eq('tatdqa 3 of 4 primary negative with CI', sum(v['primary'] and v['dR_ci95'][1] < 0 for v in ct.values()), 3)
    D_ = P['document_level']['conditions']
    e4, em, ei = D_['defocus_blur:4'], D_['motion_blur:4'], D_['ink_bleed:4']
    chk('doc d4', f"keeps $R={f(e4['R_page'], 3)}$ at defocus s4 at page level but {f(e4['R_doc_max'], 3)} at document level. The gap, $+{f(e4['gap_max'], 3)}$ [$+{f(e4['gap_max_ci95'][0], 3)}$, $+{f(e4['gap_max_ci95'][1], 3)}$], is positive for all ten systems")
    eq('doc d4 10/10', (e4['n_systems_gap_positive'], e4['n_systems']), (10, 10))
    # motion s4 upper bound 0.0775 is a 6-dp midpoint; unrounded 0.0774995490439046 (doclevel_results.json) -> 0.077
    eq('doc m4 hi midpoint', em['gap_max_ci95'][1], 0.0775)
    chk('doc m4/ink4', f"It is smaller at motion blur s4 ($+{f(em['gap_max'], 3)}$ [$+{f(em['gap_max_ci95'][0], 3)}$, $+0.077$]) and at ink bleed s4 ($+{f(ei['gap_max'], 3)}$ [$+{f(ei['gap_max_ci95'][0], 3)}$, $+{f(ei['gap_max_ci95'][1], 3)}$])")
    mech = P['document_level']['mechanism_defocus_s4']
    chk('doc mechanism', f"In 1{{,}}{mech['n_cases_gold_page_out_of_page_top5'] % 1000:03d} cases the answering page is outside the page-level top 5 at defocus s4. In {f(mech['frac_document_still_in_top5'] * 100, 1)}\\% of them the document stays in the document-level top 5, and in {f(mech['frac_rescued_by_sibling_page'] * 100, 1)}\\% of those")
    eq('doc four synthetic subsets', len(P['document_level']['subsets']), 4)
    FU = P['fusion']['per_ocr_row']['ocr/bm25-surya']
    rr, mm = FU['rrf']['per_condition'], FU['minmax']['per_condition']
    eq('fusion six S6 subsets', sorted(P['fusion']['subsets']), sorted(['arxivqa', 'docvqa', 'syntheticdocqa_artificial_intelligence', 'syntheticdocqa_government_reports', 'syntheticdocqa_healthcare_industry', 'tatdqa']))
    a_, b_ = rr['defocus_blur_s4'], mm['defocus_blur_s4']
    chk('fusion d4', f"$R$ is {f(a_['R_visual']['point'], 3)} for the visual systems and {f(a_['R_ocr']['point'], 3)} for the OCR row, but {f(a_['R_fused']['point'], 3)} after reciprocal-rank fusion ($k=60$) and {f(b_['R_fused']['point'], 3)} after equal-weight min--max fusion ($\\Delta R$ against the visual systems ${f(a_['dR_fused_minus_visual']['point'], 3)}$ [${f(a_['dR_fused_minus_visual']['ci95'][0], 3)}$, ${f(a_['dR_fused_minus_visual']['ci95'][1], 3)}$] and ${f(b_['dR_fused_minus_visual']['point'], 3)}$ [${f(b_['dR_fused_minus_visual']['ci95'][0], 3)}$, ${f(b_['dR_fused_minus_visual']['ci95'][1], 3)}$])")
    ib = mm['ink_bleed_s4']
    chk('fusion ink', f"(ink bleed s4: {f(ib['R_ocr']['point'], 3)} against {f(ib['R_visual']['point'], 3)}), min--max fusion gains $+{f(ib['dR_fused_minus_visual']['point'], 3)}$ [$+{f(ib['dR_fused_minus_visual']['ci95'][0], 3)}$, $+{f(ib['dR_fused_minus_visual']['ci95'][1], 3)}$] over the visual systems but stays {f(-ib['dR_fused_minus_best']['point'], 3)} below the OCR row")
    eq('fusion ink best = OCR', ib['R_ocr']['point'] > ib['R_visual']['point'], True)
    cl = rr['clean']
    chk('fusion clean', f"(nDCG@5 {f(cl['ndcg5_fused']['point'], 3)}--{f(mm['clean']['ndcg5_fused']['point'], 3)} against {f(cl['ndcg5_visual']['point'], 3)}; the OCR row alone scores {f(cl['ndcg5_ocr']['point'], 3)})")
    gap_close = [(x['clean']['ndcg5_fused']['point'] - cl['ndcg5_ocr']['point']) / (cl['ndcg5_visual']['point'] - cl['ndcg5_ocr']['point']) for x in (rr, mm)]
    eq('fusion about two-thirds', all(0.6 <= g_ <= 0.72 for g_ in gap_close), True)
    eq('fusion visual = S6 pool', a_['R_visual']['point'], C['ocr']['defocus_s4_pools']['visual10_surya_panel_subsets']['mean_R'])
    TS = P['type_size']['conditions']
    s3_, s4_ = TS['defocus_blur:3'], TS['defocus_blur:4']
    chk('type size slopes', f"by {f(-s3_['fe_slope'] * 100, 1)} points [{f(-s3_['fe_slope_ci95_per_query'][1] * 100, 1)}, {f(-s3_['fe_slope_ci95_per_query'][0] * 100, 1)}] at defocus s3 and by {f(-s4_['fe_slope'] * 100, 1)} points [{f(-s4_['fe_slope_ci95_per_query'][1] * 100, 1)}, {f(-s4_['fe_slope_ci95_per_query'][0] * 100, 1)}] at s4")
    eq('type size P1', (s4_['P1_subsets_negative_with_ci'], s4_['P1_holds'], s3_['P1_subsets_negative_with_ci'], s3_['P2_n_subsets']), (9, True, 8, 9))
    chk('type size P2', f"follow their overall fragility at s3 ($\\rho={f(s3_['P2_spearman_slope_vs_fleet_R'], 2)}$), but not at s4 ($\\rho={f(s4_['P2_spearman_slope_vs_fleet_R'], 2)}$)")
    eq('type size P2 verdicts', (s3_['P2_holds'], s4_['P2_holds']), (True, False))
else:
    fails.append('canonical has no ps0_exploratory section (expected canonical v2.1.0)')
# second phrasing (lossless clean, pilot-style)
ps2 = {x: clean[x]['TC_withinfamily_acc_clean_pilotstyle'] for x in ALL15}
pr2 = {x: clean[x]['TC_withinfamily_acc_clean_primary'] for x in ALL15}
sv2 = [ps2[x] for x in (DSE, GME, JS, QW3, BGE)]
chk('second phrasing', f"the single-vector systems stay between {f(min(sv2), 2)} and {f(max(sv2), 2)}, and every multi-vector system scores higher than with the primary phrasing")
eq('second phrasing multi higher', all(ps2[x] > pr2[x] for x in MULTI8), True)
# C3 at both primary levels
c3s = A['C3']['summary']
eq('C3 s2 8/6/3', (c3s['defocus_blur:2']['n_rows'], c3s['defocus_blur:2']['n_positive'], c3s['defocus_blur:2']['n_positive_significant_bh']), (8, 6, 3))
eq('C3 no negative significant', sum(v['n_negative_significant_bh'] for v in c3s.values()), 0)
chk('C3 text', 'at defocus s3 for all six multi-vector systems run at that level, each significant after correction; at s2 for six of the eight, three significantly')
# D-H4
dh4 = A['DH3_DH4']['DH4']
eq('DH4 18 all negative', (len(dh4), all(v['did'] < 0 for v in dh4.values())), (18, True))
chk('DH4 text', f"(all 18 differences negative), but none survives the correction (smallest $q={f(min(v['q_bh'] for v in dh4.values()), 2)}$)")
# H6 audit sensitivity
sa2 = CF['DH2']['clean_jpeg']['sensitivity_PSDa_dropped_queries']
chk('DH2 PSDa', f"without the two audit-flagged D1 queries it is unchanged (${f(sa2['defocus_blur:3']['dR'], 3)}$ and ${f(sa2['motion_blur:4']['dR'], 3)}$)")
eq('audit 2 D1 + 6 D2', (len(sa['dropped'][D1]), len(sa['dropped'][D2])), (2, 6))
# real slide families (build record)
RF = json.loads((REPO / 'docs/v1_1/ws_c/real_template/real_template_families.json').read_text(encoding='utf-8'))['counts']
chk('real families', f"There are {RF['families_with_queries']} families with queries, holding {RF['queries_in_families']} queries, and each query has one to five look-alike slides")
eq('real families negatives 1-5', (RF['hard_negatives_per_query']['min'], RF['hard_negatives_per_query']['max']), (1, 5))
chk('real families chance', f"so chance is {f(RF['chance_within_star_mean'], 2)} on average, not 0.125")
chk('real families year', f"({RF['queries_naming_the_gold_deck_year']} of the {RF['queries_in_families']} name the year of the answering deck)")

# ---- the figures: every plotted value against the numbers file (recomputed here, not taken from the figure
# script), and every number that a figure caption or alt text states
import csv as _csv
from collections import defaultdict as _dd
FIG = REPO / 'docs/paper/latex/figures'


def fig_rows(name):
    with open(FIG / f'{name}.csv', encoding='utf-8') as fh:
        return list(_csv.DictReader(fh))


def near(a, b, tol=1e-6):          # the CSVs carry six decimals
    return abs(float(a) - float(b)) <= tol


with open(REPO / 'docs/calibration/calibration_table.csv', encoding='utf-8') as fh:
    CAL = {(r['corruption'], int(r['severity'])): {k: float(r[k]) for k in ('cer_mean', 'ssim_mean', 'ms_ssim_mean')}
           for r in _csv.DictReader(fh)}
FAM = C['extend']['family_map'] if 'family_map' in C['extend'] else C['extend']['family_means']['family_map']
TYPES12 = sorted(FAM)

# ViDoRe V1 fleet mean R per condition, from the frozen store
_v10 = set(C['provenance']['systems']['visual10_full_490'])
_cells = {}
for _line in (REPO / 'results/merged_v2/results.jsonl').read_text(encoding='utf-8').splitlines():
    if _line.strip():
        _r = json.loads(_line)
        if _r['model_id'] in _v10:
            _cells[(_r['model_id'], _r['subset'], _r['condition'])] = float(_r['metrics']['ndcg@5'])
_by = _dd(list)
for (_m, _s, _c), _v in _cells.items():
    if _c != 'clean' and not _c.startswith('dim_scan') and (_m, _s, 'clean') in _cells:
        _by[_c].append(_v / _cells[(_m, _s, 'clean')])
V1R = {c: sum(v) / len(v) for c, v in _by.items()}
eq('fig: 48 V1 conditions with 100 cells each', (len(V1R), {len(v) for v in _by.values()}), (48, {100}))

# example grid
ex = fig_rows('fig_examples')
eq('fig examples: 6 types x 4 levels, dCER from C7',
   (len(ex), all(near(r['dcer_C7'], CAL[(r['type'], int(r['severity']))]['cer_mean']) for r in ex)), (24, True))
eq('fig examples caption: shadow lighting s4 below defocus s1',
   CAL[('shadow_lighting', 4)]['cer_mean'] < CAL[('defocus_blur', 1)]['cer_mean'], True)
eq('fig examples caption: rotation has the highest dCER at s1-s3',
   all(max(TYPES12 + ['dim_scan'], key=lambda t: CAL[(t, s)]['cer_mean']) == 'rotation' for s in (1, 2, 3)), True)
eq('fig examples alt: dCER from 0.005 to 0.788',
   (f(min(float(r['dcer_C7']) for r in ex), 3), f(max(float(r['dcer_C7']) for r in ex), 3)), ('0.005', '0.788'))

# calibration ladders
cb = fig_rows('fig_calibration')
eq('fig calibration: values from C7', (len(cb), all(near(r['value'], CAL[(r['type'], int(r['severity']))]['cer_mean'] if r['metric'] == 'cer_mean' else 1 - CAL[(r['type'], int(r['severity']))]['ms_ssim_mean']) for r in cb)), (104, True))
_lad = _dd(dict)
for r in cb:
    _lad[(r['metric'], r['type'])][int(r['severity'])] = float(r['value'])
_unordered = {m: sorted(t for (mm, t), v in _lad.items() if mm == m and any(v[k + 1] < v[k] for k in (1, 2, 3)))
              for m in ('cer_mean', 'ms_ssim_mean')}
eq('fig calibration caption: every dCER ladder in order', _unordered['cer_mean'], [])
eq('fig calibration caption: pixel change out of order on three types', _unordered['ms_ssim_mean'],
   ['perspective', 'pixelate', 'rotation'])
_s4 = {t: CAL[(t, 4)]['cer_mean'] for t in TYPES12 + ['dim_scan']}
_lo, _hi = min(_s4, key=_s4.get), max(_s4, key=_s4.get)
chk('fig calibration caption: s4 range', f"at s4, \\dcer{{}} runs from {f(_s4[_lo], 3)} (bad photocopy) to {f(_s4[_hi], 3)} (motion blur)")
eq('fig calibration caption: s4 extremes', (_lo, _hi), ('bad_photocopy', 'motion_blur'))

# readers, not lookers
px = fig_rows('fig_pixels_vs_ocr')
eq('fig pixels: values', (len(px), all(near(r['pixel_change_1_minus_ssim'], 1 - CAL[tuple([r['condition'].split(':')[0], int(r['condition'].split(':')[1])])]['ssim_mean'])
                                      and near(r['dcer'], CAL[tuple([r['condition'].split(':')[0], int(r['condition'].split(':')[1])])]['cer_mean'])
                                      and near(r['fleet_R'], V1R[r['condition']]) for r in px)), (48, True))
_top8 = sorted(px, key=lambda r: -float(r['pixel_change_1_minus_ssim']))[:8]
eq('fig pixels caption: rotation and perspective change the pixels most',
   {r['condition'].split(':')[0] for r in _top8}, {'rotation', 'perspective'})
eq('fig pixels caption: defocus s4 changes them less and costs 45%',
   (float(_top8[-1]['pixel_change_1_minus_ssim']) > 1 - CAL[('defocus_blur', 4)]['ssim_mean'], round(100 * (1 - V1R['defocus_blur:4']))), (True, 45))
chk('fig pixels caption: 45%', 'changes them less and costs 45\\%')
_med = C['mediation']['visual10']
chk('fig pixels caption: correlations', f"$R$ correlates with \\dcer{{}} at $r={f(_med['r_R_dCER'], 3)}$ and with SSIM at $+{f(_med['r_R_SSIM'], 3)}$")

# the three page sets
rd = fig_rows('fig_readability')
_pts = V['figures']['readability_points']
_want = {('V1', c): (CAL[(c.split(':')[0], int(c.split(':')[1]))]['cer_mean'], r) for c, r in V1R.items()}
for _key, _sub in (('D1', D1), ('D2', D2)):
    _want.update({(_key, p['condition']): (p['dcer_own_panel'], p['fleet_R_clean_jpeg']) for p in _pts[_sub]})
eq('fig readability: values', (len(rd), all(near(r['dcer'], _want[(r['set'], r['condition'])][0]) and near(r['fleet_R'], _want[(r['set'], r['condition'])][1]) for r in rd)), (144, True))
eq('fig readability alt: slides defocus s4 at 0.04',
   f(next(float(r['fleet_R']) for r in rd if r['set'] == 'D2' and r['condition'] == 'defocus_blur:4'), 2), '0.04')

# response curves
v1d = C['registered']['headline_drops_perquery']['visual10_full_table']
tt = A['type_tables']


def _resp(r):
    t, k = r['type'], int(r['severity'])
    if k == 0:
        return (1.0, 1.0, 1.0)
    if r['set'] == 'V1':
        d = v1d[t][f's{k}']
        return (1 - d['mean_rel_drop_pct'] / 100, 1 - d['ci95'][1] / 100, 1 - d['ci95'][0] / 100)
    d = tt[t][f's{k}']
    return (d['hard_fleet_R'], *d['hard_fleet_R_ci95'])


rc = fig_rows('fig_response_curves')
eq('fig response: values', (len(rc), all(all(near(r[c], w) for c, w in zip(('fleet_R', 'ci95_lo', 'ci95_hi'), _resp(r))) for r in rc)), (120, True))
_rv = {(r['type'], r['set'], int(r['severity'])): float(r['fleet_R']) for r in rc}
eq('fig response alt: defocus s4 about 0.1 (hard) and 0.55 (V1)',
   (f(_rv[('defocus_blur', 'hard', 4)], 1), f(_rv[('defocus_blur', 'V1', 4)], 2)), ('0.1', '0.55'))
eq('fig response alt: the seven other types stay close to 1 on both',
   all(_rv[(t, s, 4)] > 0.9 for t in ('rotation', 'contrast', 'perspective', 'brightness', 'jpeg_compression', 'shadow_lighting', 'bad_photocopy') for s in ('V1', 'hard')), True)

# the engine verdict
ov = C['extend']['ocr_vs_visual_league']
en = fig_rows('fig_engine_verdict')
eq('fig engine: values', (len(en), all(near(r['diff_R_points'], 100 * (ov[r['ocr_row']]['per_type_pooled_severities'][r['type']]['ocr_mean_R'] - ov[r['ocr_row']]['per_type_pooled_severities'][r['type']]['visual10_macro_mean_R']), 5e-5) for r in en)), (36, True))
_ge = {m: sum(float(r['diff_R_points']) >= 0 for r in en if r['ocr_row'] == m) for m in (TESS, SUR, BGE)}
eq('fig engine caption: 10 of 12 for Surya->BM25, none for Tesseract', (_ge[SUR], _ge[TESS]), (10, 0))
eq('fig engine: tallies equal the numbers file', (_ge[SUR], _ge[TESS], _ge[BGE]), tuple(ov[m]['n_types_ocr_ge_visual'] for m in (SUR, TESS, BGE)))
chk('fig engine caption: tally', 'Surya$\\to$BM25 ties or beats the fleet on 10 of the 12 types and Tesseract$\\to$BM25 on none')
_blur = [float(r['diff_R_points']) for r in en if r['type'] in ('defocus_blur', 'motion_blur')]
eq('fig engine caption: both blur types favor the visual systems', all(x < 0 for x in _blur), True)
_tess = {r['type']: float(r['diff_R_points']) for r in en if r['ocr_row'] == TESS}
eq('fig engine alt: Tesseract up to 47 points behind, on motion blur', (round(-min(_tess.values())), min(_tess, key=_tess.get)), (47, 'motion_blur'))
_sb = [float(r['diff_R_points']) for r in en if r['ocr_row'] in (SUR, BGE) and r['type'] in ('defocus_blur', 'motion_blur')]
eq('fig engine alt: Surya rows 9.5 to 13 points behind on blur', (f(-max(_sb), 1), f(-min(_sb), 1)), ('9.5', '13.0'))

# quality against robustness
q = fig_rows('fig_quality_vs_robustness')
_lg = {r['model']: r for r in C['registered']['league_perquery']['visual10_all_severities']['ranked']}
_cl = {r['model']: r['mean_clean_ndcg5'] for r in C['clean_league']['visual12_ranked']}
_ch, _hs = G['clean']['per_row'], A['per_system']['per_system']


def _qual(r):
    m = r['system']
    if r['set'] == 'V1':
        return (_cl[m], _lg[m]['macro_mean_R'], *_lg[m]['macro_mean_R_ci95'])
    return ((_ch[m]['D1_clean_ndcg5'] + _ch[m]['D2_clean_ndcg5']) / 2, _hs[m]['flat_hard'], *_hs[m]['flat_hard_ci95'])


eq('fig quality: values', (len(q), {r['system'] for r in q} == set(V10), all(all(near(r[c], w) for c, w in zip(('clean_ndcg5', 'flat_mean_R', 'ci95_lo', 'ci95_hi'), _qual(r))) for r in q)), (20, True, True))
_qv = [r for r in q if r['set'] == 'V1']
eq('fig quality alt: V1 robustness 0.947 to 0.987', (f(min(float(r['flat_mean_R']) for r in _qv), 3), f(max(float(r['flat_mean_R']) for r in _qv), 3)), ('0.947', '0.987'))
eq('fig quality alt: weakest clean system is the most robust',
   (min(_qv, key=lambda r: float(r['clean_ndcg5']))['system'], max(_qv, key=lambda r: float(r['flat_mean_R']))['system']), (QW3, QW3))

# look-alike pages
_names = {NEM: 'Nemotron', TOM: 'Tomoro', CMVB: 'ColModernVBERT', OPS: 'Ops-Colqwen3-4B', JM: 'jina-v4 multi',
          CQ25: 'ColQwen2.5', CQ2: 'ColQwen2', CPALI: 'ColPali', DSE: 'DSE', GME: 'GME', QW3: 'Qwen3-VL-Emb.',
          JS: 'jina-v4 single', TESS: 'Tesseract \u2192 BM25', SUR: 'Surya \u2192 BM25', BGE: 'Surya \u2192 BGE-M3'}
_lv = {'clean': 'clean_lossless', 's1': 'defocus_blur:1', 's2': 'defocus_blur:2', 's3': 'defocus_blur:3', 's4': 'defocus_blur:4'}
_tc = V['figures']['tc_curves']['per_row']
_inv = {v: k for k, v in _names.items()}
la = fig_rows('fig_lookalike')
eq('fig look-alike: values', all(near(r['within_family_accuracy'], _tc[_inv[r['system']]][_lv[r['level']]]) for r in la), True)
_mc = [_tc[x]['clean_lossless'] for x in MULTI8]
_m4 = [_tc[x]['defocus_blur:4'] for x in MULTI8]
eq('fig look-alike alt: multi-vector 0.29-0.99 clean, 0.13-0.24 at s4', (f(min(_mc), 2), f(max(_mc), 2), f(min(_m4), 2), f(max(_m4), 2)), ('0.29', '0.99', '0.13', '0.24'))
eq('fig look-alike alt: Surya->BM25 0.94 to s2, Tesseract 0.89 clean',
   (f(_tc[SUR]['defocus_blur:2'], 2), f(_tc[TESS]['clean_lossless'], 2)), ('0.94', '0.89'))
# where the damage lands (H3, H5)
wh = fig_rows('fig_where')
_h3 = C['registered']['h3']
_pm, _curve = _h3['per_model_visual10'], _h3['mixed_rho_curve_visual10']
_rk = {'0': 'rho_0.0_clean_anchor', '0.1': 'rho_0.1', '0.25': 'rho_0.25', '0.5': 'rho_0.5', '1': 'rho_1.0_full_corpus'}
_tat = C['ps0_exploratory']['tatdqa_strata']['contrasts_table_minus_text']
_d1l = CF['DH2']['clean_jpeg']['ladders_fleet_R_by_stratum']['defocus_blur']
_d2l = V['strata']['finslides_clean_jpeg']['ladders']['defocus_blur']
_lad_want = {('tatdqa', k): (_tat[f'defocus_blur:{k}']['R_table'], _tat[f'defocus_blur:{k}']['R_text']) for k in range(1, 5)}
_lad_want.update({('D1', k): (_d1l[f's{k}']['Table'], _d1l[f's{k}']['Text']) for k in range(1, 5)})
_lad_want.update({('D2', k): (_d2l[f's{k}']['table_cell'], _d2l[f's{k}']['body_text']) for k in range(1, 5)})


def _where_ok(r):
    if r['panel'] == 'a':
        return r['series'] in V10 and near(r['value'], _pm[r['series']][r['key']])
    if r['panel'] == 'b':
        src = _curve['mean_R'] if r['series'] == 'all_types' else _curve['per_family_mean_R'][r['series']]
        return near(r['value'], src[_rk[r['key']]])
    t, x = _lad_want[(r['series'], int(r['key'][1]))]
    return near(r['value'], t) and near(r['value2'], x)


eq('fig where: values', (len(wh), all(_where_ok(r) for r in wh)), (40 + 30 + 12, True))
eq('fig where caption: three draws per share, s2 and s4',
   (_h3['protocol']['mixed_rho']['replicates'], _h3['protocol']['severity_coverage'].split('mixed-rho: ')[1]), (3, 'severities {2,4}'))
eq('fig where caption: all pages cost about as much as the answer page alone (closer to it than to the other pages)',
   all(abs(_pm[m]['full_corpus_dndcg5_pts'] - _pm[m]['targeted_dndcg5_pts'])
       < abs(_pm[m]['full_corpus_dndcg5_pts'] - _pm[m]['background_dndcg5_pts']) for m in V10), True)
_tf = [_pm[m][k] for m in V10 for k in ('targeted_dndcg5_pts', 'full_corpus_dndcg5_pts')]
_bg = [_pm[m]['background_dndcg5_pts'] for m in V10]
eq('fig where alt: answer page and all pages from -0.9 to -5.7, other pages -0.6 to +1.4',
   (f(max(_tf), 1), f(min(_tf), 1), f(min(_bg), 1), f(max(_bg), 1)), ('-0.9', '-5.7', '-0.6', '1.4'))
eq('fig where alt: 0.96 on average and 0.83 for blur at the full share',
   (f(_curve['mean_R']['rho_1.0_full_corpus'], 2), f(_curve['per_family_mean_R']['blur']['rho_1.0_full_corpus'], 2)), ('0.96', '0.83'))
eq('fig where alt: the table line below the text line from level 1 on', all(t < x for t, x in _lad_want.values()), True)
eq('fig where: the other four families stay above the fleet line',
   all(_curve['per_family_mean_R'][fm][k] >= _curve['mean_R'][k] for fm in ('physical', 'compression', 'geometric', 'photometric') for k in _rk.values()), True)

# two look-alike siblings
pr = fig_rows('fig_pair')
_tcm = {r['image_id']: r for r in map(json.loads, (REPO / 'docs/v1_1/ws_c/production/manifest.jsonl').read_text(encoding='utf-8').splitlines())}
_tcq = {(r['page_id'], r['stratum']): r for r in map(json.loads, (REPO / 'docs/v1_1/ws_c/production/queries.jsonl').read_text(encoding='utf-8').splitlines())}
eq('fig pair: checksums, values and boxes from the tracked manifest',
   [(r['pixel_checksum'] == _tcm[r['page']]['pixel_checksum'], r['body_value'] == _tcm[r['page']]['queried']['body']['value'],
     r['body_bbox_metric'] == ' '.join(map(str, _tcm[r['page']]['queried']['body']['bbox_metric']))) for r in pr],
   [(True, True, True), (True, True, True)])
eq('fig pair: two siblings of the family of Fig. 1', (len({_tcm[r['page']]['family_id'] for r in pr}),
   _tcm[pr[0]['page']]['family_id'], _tcm[pr[0]['page']]['genre']), (1, 'F000', 'statement'))
_q8 = _tcq[(_tcm[pr[0]['page']]['page_id'], 'body')]['text']
eq('fig pair: the quoted query is the tracked one', pr[0]['query'], _q8)
chk('fig pair caption: the query', f"The query ``{_q8}'' is answered by (a)")
chk('fig pair alt: the two values', f"557.50 on the first page and 245.27 on the second")
eq('fig pair alt: the two values', (pr[0]['body_value'], pr[1]['body_value']), ('557.50', '245.27'))
eq('fig pair caption: six other siblings', sum(1 for r in _tcm.values() if r['family_id'] == 'F000') - 2, 6)

# every system at s4 (appendix): recomputed from the frozen stores
_v12 = set(V12)


def _cells_of(path):
    out = {}
    for line in (REPO / path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            if r['model_id'] in _v12:
                out[(r['model_id'], r['subset'], r['condition'])] = float(r['metrics']['ndcg@5'])
    return out


_s1, _s2, _sj = _cells_of('results/merged_v2/results.jsonl'), _cells_of('results/v1_1/results.jsonl'), _cells_of('results/v1_1_jpeg_control/results.jsonl')
_subs = sorted({s for (m, s, c) in _s1 if m in _v10})
_grid = {}
for m in V12:
    for t in TYPES12:
        _grid[('V1', m, t)] = sum(_s1[(m, s, f'{t}:4')] / _s1[(m, s, 'clean')] for s in _subs) / len(_subs)
        _grid[('hard', m, t)] = sum(_s2[(m, s, f'{t}:4')] / _sj[(m, s, 'clean_jpeg:1')] for s in (D1, D2)) / 2
hm = fig_rows('fig_heatmap_s4')
eq('fig heatmap: values', (len(_subs), len(hm), all(near(r['R_s4'], _grid[(r['set'], r['system'], r['type'])]) for r in hm)), (10, 288, True))
_ranked = [r['model'] for r in C['registered']['league_perquery']['visual10_all_severities']['ranked']]
eq('fig heatmap: rows in the order of Table tab:league, then the reduced grid',
   list(dict.fromkeys(r['system'] for r in hm if r['set'] == 'V1')), _ranked + [NEM, TOM])
_v1d = C['registered']['headline_drops_perquery']['visual10_full_table']
eq('fig heatmap caption: full-grid row means are the drops of Tables 4 and 5',
   all(near(sum(_grid[('V1', m, t)] for m in V10) / 10, 1 - _v1d[t]['s4']['mean_rel_drop_pct'] / 100, 1e-6)
       and near(sum(_grid[('hard', m, t)] for m in V10) / 10, A['type_tables'][t]['s4']['hard_fleet_R'], 1e-6) for t in TYPES12), True)


def _worst(st, m, k):
    return {t for _, t in sorted((_grid[(st, m, t)], t) for t in TYPES12)[:k]}


eq('app B: defocus blur the most damaging type for every system on both page sets',
   all(_worst(st, m, 1) == {'defocus_blur'} for st in ('V1', 'hard') for m in V12), True)
eq('app B and Sect. 5.2: on ViDoRe V1 the blur and ink types are the three most damaging for every system',
   all(_worst('V1', m, 3) == {'defocus_blur', 'motion_blur', 'ink_bleed'} for m in V12), True)
eq('app B: on the hard split, pixelate replaces ink bleed for ColModernVBERT only',
   [m for m in V12 if _worst('hard', m, 3) != {'defocus_blur', 'motion_blur', 'ink_bleed'}], [CMVB])
eq('app B: ColModernVBERT third worst on the hard split is pixelate', _worst('hard', CMVB, 3), {'defocus_blur', 'motion_blur', 'pixelate'})
_dv = {m: _grid[('V1', m, 'defocus_blur')] for m in V12}
_dh = {m: _grid[('hard', m, 'defocus_blur')] for m in V12}
chk('app B: defocus range', f"On ViDoRe V1 it leaves the systems between {f(min(_dv.values()), 3)} (ColModernVBERT) and {f(max(_dv.values()), 3)} (Nemotron), and on the hard split between {f(min(_dh.values()), 3)} and {f(max(_dh.values()), 3)}, for the same two systems")
eq('app B: the same two systems', (min(_dv, key=_dv.get), max(_dv, key=_dv.get), min(_dh, key=_dh.get), max(_dh, key=_dh.get)), (CMVB, NEM, CMVB, NEM))
_bm = [_grid[('V1', m, t)] for m in V12 for t in ('defocus_blur', 'motion_blur')]
eq('fig heatmap alt: V1 blur columns 0.27 to 0.95, hard defocus 0.04 to 0.21',
   (f(min(_bm), 2), f(max(_bm), 2), f(min(_dh.values()), 2), f(max(_dh.values()), 2)), ('0.27', '0.95', '0.04', '0.21'))
chk('Sect. 5.2: points to the appendix', 'These three types are the three most damaging for each of the 12 visual systems (Fig.~\\ref{fig:heatmap}, App.~\\ref{app:systems}).')
# every figure in the paper has alt text, and every figure file it includes exists
_inc = re.findall(r'\\includegraphics\[([^\]]*)\]\{([^}]+)\}', re.sub(r'(?m)^%.*$', '', TEX))
eq('figures: eleven included, each with alt text and an existing file',
   (len(_inc), all('alt={' in o for o, _ in _inc), all((REPO / 'docs/paper/latex' / p).exists() for _, p in _inc)), (11, True, True))

# Determinism paragraph: the financial and look-alike pages are checked per condition (scripts/verify_condition_digests.py)
_dig = {}
for _line in (REPO / 'results/v1_1/results.jsonl').read_text(encoding='utf-8').splitlines():
    _row = json.loads(_line) if _line.strip() else {}
    _shard = _row.get('shard')
    if isinstance(_shard, dict) and _shard.get('seed_checksum_sha256'):
        _dig.setdefault(_row['subset'], {}).setdefault(_row['condition'], set()).add(_shard['seed_checksum_sha256'])
eq('Determinism: D1, D2 and TC hold exactly one digest for each of their 48 conditions',
   {s: (len(_dig[s]), max(len(v) for v in _dig[s].values())) for s in (D1, D2, TC)}, {s: (48, 1) for s in (D1, D2, TC)})
chk('Determinism: the two kinds of check', 'per image in a manifest for the ViDoRe V1 subsets, and per condition, in the result rows, for the financial and look-alike pages')
chk('Determinism: where the released manifests come from', 'seven subsets from one class of cloud machine, three from the Windows machine')


# ---------------------------------------------------------------- fixes of 2026-12-04, recomputed from the stores
import numpy as np  # noqa: E402

_rows = [json.loads(x) for x in (REPO / 'results/merged_v2/results.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
_nd = {(r['model_id'], r['subset'], r['condition']): float(r['metrics']['ndcg@5']) for r in _rows}
_cal = {}
with open(REPO / 'docs/calibration/calibration_table.csv', encoding='utf-8') as fh:
    for r in csv.DictReader(fh):
        _cal[f"{r['corruption']}:{r['severity']}"] = (float(r['cer_mean']), float(r['ssim_mean']))


def _R(mo, s, c):
    return _nd[(mo, s, c)] / _nd[(mo, s, 'clean')]


def _diss(sel):
    r = np.array([_R(*x) for x in sel])
    cer = np.array([_cal[x[2]][0] for x in sel])
    ssim = np.array([_cal[x[2]][1] for x in sel])
    rab, rac, rbc = np.corrcoef(r, ssim)[0, 1], np.corrcoef(r, cer)[0, 1], np.corrcoef(ssim, cer)[0, 1]
    return (rab - rac * rbc) / math.sqrt((1 - rac ** 2) * (1 - rbc ** 2)), rbc


_cells = [(mo, s, c) for (mo, s, c) in _nd if mo in V10 and c != 'clean' and not c.startswith('dim_scan')]
eq('dissociation: 4,800 V10 cells on ViDoRe V1', len(_cells), 4800)
_p_all, _r_sc = _diss(_cells)
_p_nw, _ = _diss([x for x in _cells if x[2].split(':')[0] not in ('rotation', 'perspective')])
chk('dissociation: SSIM and dCER strongly correlated', f"strongly correlated ($r={f(_r_sc, 2)}$)")
def _mm(x, d):
    """as m() above, which the loop over V12 rebinds to a string"""
    s = f'{x:.{d}f}'
    return f'$-{s[1:]}$' if s.startswith('-') else s


chk('dissociation: partial correlation of SSIM', f"the partial correlation of SSIM is {_mm(_p_all, 3)}")
chk('dissociation: partial without rotation and perspective', f"without them the partial correlation is {_mm(_p_nw, 2)}, effectively zero")
_low = sorted((k for k in _cal if not k.startswith('dim_scan')), key=lambda k: _cal[k][1])[:4]
eq('dissociation: rotation and perspective change the pixels most', {k.split(':')[0] for k in _low}, {'rotation', 'perspective'})

_ov = C['extend']['ocr_vs_visual_league'][SUR]['per_type_pooled_severities']


def _tally(excl=()):
    wins, diffs = 0, {}
    for t in sorted(_ov):
        cs = [(s, c) for (mo, s, c) in _nd if mo == SUR and c.startswith(t + ':') and s not in excl]
        o = np.mean([_R(SUR, s, c) for s, c in cs])
        v = np.mean([np.mean([_R(mo, s, c) for mo in V10]) for s, c in cs])
        diffs[t] = o - v
        wins += (o - v) >= 0
    return wins, diffs


_w, _d = _tally()
eq('tally: method reproduces the numbers file', (_w, all(abs(_d[t] - _ov[t]['diff_ocr_minus_visual']) < 5e-7 for t in _ov)), (10, True))
_w1, _ = _tally(('arxivqa',))
_w2, _ = _tally(('arxivqa', 'docvqa'))


def _fleet_clean(s):
    return np.mean([_nd[(mo, s, 'clean')] for mo in V10])


_ax = [_R(SUR, 'arxivqa', c) for (mo, s, c) in _nd if mo == SUR and s == 'arxivqa' and c != 'clean']
chk('tally: arxivqa near the floor', f"(clean nDCG@5 {f(_nd[(SUR, 'arxivqa', 'clean')], 2)}, against {f(_fleet_clean('arxivqa'), 2)} for the visual systems)")
chk('tally: arxivqa cells above clean', f"{sum(x > 1 for x in _ax)} of its {len(_ax)} corrupted cells there score above their clean value")
chk('tally: without arxivqa, and without docvqa', f"Without arxivqa, Surya$\\to$BM25 ties or beats the visual systems on {_w1} of 12 types, and without docvqa as well (clean {f(_nd[(SUR, 'docvqa', 'clean')], 2)} against {f(_fleet_clean('docvqa'), 2)}), on {_w2} of 12")
_nb = [100 * _d[t] for t in _d if 'blur' not in t]
eq('tally: the ten non-blur types all tie or win', (len(_nb), all(x >= 0 for x in _nb)), (10, True))
chk('tally: within 4.1 R points', f"on ten of the twelve types (within {f(max(_nb), 1)}~$R$ points)")
_panel = sorted({s for (mo, s, c) in _nd if mo == SUR})
eq('Surya rows: seven subsets, severities s2 and s4', (len(_panel), sorted({c.split(':')[1] for (mo, s, c) in _nd if mo == SUR and c != 'clean'})), (7, ['2', '4']))
_per = [np.mean([_nd[(mo, s, 'clean')] for s in _panel]) for mo in V10]
chk('clean macro on the same subsets', f"{f(np.mean([_nd[(SUR, s, 'clean')] for s in _panel]), 3)} for Surya$\\to$BM25 over its seven subsets, against {f(min(_per), 3)}--{f(max(_per), 3)} for the ten full-grid visual systems on the same subsets")
chk('engine caption: severities', 'severities pooled (s2 and s4 for the Surya rows)')

# ---------------------------------------------------------------- 2026-12-06: H2 as a matched comparison (R6)
_h2 = C['extend']['h2_regression']
_oc = _h2['ocr_vs_visual_cer_controlled']
_gapdiff = max(abs(v['unadjusted_macro_gap_pts_ocr_minus_visual'] - v['cer_controlled_ocr_coef_pts'])
               for v in _oc.values() if isinstance(v, dict))
eq('H2: coefficient within 0.07 points of the unadjusted per-subset gap (and not within 0.06)',
   (_gapdiff <= 0.07, _gapdiff > 0.06), (True, True))
chk('H2: the bound in the text', "the indicator's coefficient equals the mean of the per-subset gaps to within 0.07 points")
chk('H2: Tesseract coefficient', "(coefficient $-11.1$ [$-12.6,-9.5$])")
eq('H2: Tesseract coefficient value', (f(_oc[TESS]['cer_controlled_ocr_coef_pts'], 1),
                                       [f(x, 1) for x in _oc[TESS]['cer_controlled_ocr_coef_pts_ci95']]),
   ('-11.1', ['-12.6', '-9.5']))
eq('H2: Surya rows', [(f(_oc[k]['cer_controlled_ocr_coef_pts'], 1), [f(x, 1) for x in _oc[k]['cer_controlled_ocr_coef_pts_ci95']])
                      for k in (SUR, BGE)], [('-0.2', ['-1.6', '1.5']), ('-0.3', ['-1.8', '1.2'])])
chk('H2: Surya rows in the text', "Surya$\\to$BM25 ($-0.2$ [$-1.6,+1.5$]) and Surya$\\to$BGE-M3 ($-0.3$ [$-1.8,+1.2$])")
_sl = _h2['per_system_slopes']
_vis_sl = [v['slope_pts_per_unit_cer'] for k, v in _sl.items() if not k.startswith('ocr/')]
chk('H2: slopes', f"Tesseract's slope is {_mm(_sl[TESS]['slope_pts_per_unit_cer'], 1)} per unit \\dcer{{}}, against "
                  f"{_mm(max(_vis_sl), 1)} to {_mm(min(_vis_sl), 1)} for the visual systems")

# ---------------------------------------------------------------- 2026-12-06: engine versions and input sizes (R8)
_env = (REPO / 'docs/ENVIRONMENTS.md').read_text(encoding='utf-8')
_ocrb = (REPO / 'src/docrobust/retrieval/ocr_baselines.py').read_text(encoding='utf-8')
_ds = (REPO / 'docs/DATASHEET.md').read_text(encoding='utf-8')
eq('R8: Tesseract 4.1.1 on every pod', 'tesseract 4.1.1' in _env, True)
eq('R8: Tesseract row settings -l eng --psm 3', bool(re.search(r'lang: str = "eng", psm: int = 3', _ocrb)), True)
chk('R8: Tesseract in the text', 'Tesseract 4.1.1 runs with its English language pack and its default, fully automatic page segmentation (\\texttt{-l eng -{}-psm 3})')
eq('R8: Surya pin', 'surya-ocr==0.17.1' in _ocrb, True)
chk('R8: Surya in the text', 'Surya runs as surya-ocr 0.17.1 with its default detection and recognition models')
eq('R8: docTR version', 'python-doctr 1.0.1' in _ds, True)
chk('R8: docTR in the text', 'We run python-doctr 1.0.1 with its default pretrained models (FAST-base text detection, CRNN-VGG16-BN recognition)')
_sv = (REPO / 'src/docrobust/retrieval/single_vector.py').read_text(encoding='utf-8')
_mv = (REPO / 'src/docrobust/retrieval/multi_vector_v2.py').read_text(encoding='utf-8')


def _px(expr):
    a, b, c = (int(x) for x in re.fullmatch(r'\s*(\d+)\s*\*\s*(\d+)\s*\*\s*(\d+)\s*', expr).groups())
    return a * b * c


_dse = _px(re.search(r'^_DSE_MAX_PIXELS = (.+)$', _sv, re.M).group(1))
_gme = _px(re.search(r'^_GME_MAX_PIXELS = (.+)$', _sv, re.M).group(1))
eq('R8: DSE and GME budgets from our wrapper', (_dse, _gme), (2007040, 1003520))
eq('R8: Tomoro budget from our wrapper (1280 visual tokens)', bool(re.search(r'max_num_visual_tokens: int = 1280', _mv)), True)
# Budgets read on 2026-12-06 from the pinned processor configs (preprocessor_config.json / processor_config.json of
# each checkpoint at its pinned revision): ColQwen2, ColQwen2.5 and jina-v4 max_pixels 768*28*28; Ops-Colqwen3-4B and
# Qwen3-VL-Embedding-2B max_pixels 1280*32*32 (Tomoro: 1280 tokens of 32x32 pixels, set by our wrapper); ColPali a
# fixed 448x448; ColModernVBERT and Nemotron 512-pixel tiles.
_inp = {'ColPali v1.3': '448$\\times$448', 'ColQwen2': f'$\\le${768 * 28 * 28 / 1e6:.2f}\\,MP',
        'ColQwen2.5': f'$\\le${768 * 28 * 28 / 1e6:.2f}\\,MP', 'ColModernVBERT': 'tiles',
        'jina-v4': f'$\\le${768 * 28 * 28 / 1e6:.2f}\\,MP', 'Ops-Colqwen3-4B': f'$\\le${1280 * 32 * 32 / 1e6:.2f}\\,MP',
        'Qwen3-VL-Embedding-2B': f'$\\le${1280 * 32 * 32 / 1e6:.2f}\\,MP', 'DSE': f'$\\le${_dse / 1e6:.2f}\\,MP',
        'GME': f'$\\le${_gme / 1e6:.2f}\\,MP', 'Nemotron-ColEmbed-v2': 'tiles',
        'Tomoro-ColQwen3-8B': f'$\\le${1280 * 32 * 32 / 1e6:.2f}\\,MP'}
_t2 = TEX[TEX.index('\\label{tab:models}'):]
_t2 = _t2[_t2.index('\\midrule'):_t2.index('\\bottomrule')]
_rows2 = [[c.strip() for c in r.split('&')] for r in _t2.replace('\\midrule', '').split('\\\\') if r.strip()]
eq('R8: Table 2 has 11 checkpoint rows of 6 columns', [len(r) for r in _rows2], [6] * 11)
for _r in _rows2:
    _name = re.sub(r'~\\cite\{[^}]*\}', '', _r[0])
    eq(f'R8: input size of {_name}', _r[4], _inp[_name])

print(f'{n_checks} checks, {len(fails)} failures')
for x in fails:
    print(' FAIL', x)
sys.exit(1 if fails else 0)
