# -*- coding: utf-8 -*-
"""Compare the independent recompute (docs/v1_1/campaign_a/analysis/independent_recompute_v11.json, written
without reading the canonical implementation) with canonical v2.0.0. Canonical values carry 6 decimals, so a
leaf agrees when |independent - canonical| <= 6e-7 (x100 quantities: 6e-5). Read-only."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
IND = json.loads((REPO / 'docs/v1_1/campaign_a/analysis/independent_recompute_v11.json').read_text(encoding='utf-8'))
C = json.loads((REPO / 'docs/paper/canonical_numbers.json').read_text(encoding='utf-8'))
V = C['v1_1']
AN = V['analysis']
D1, D2, TC = 'vidore_v3_finance_en', 'realmmrag_finslides', 'template_collapse_v1_1'
SUB = {'D1': D1, 'D2': D2, 'TC': TC}
rows, n = [], 0


def cmp(label, ind, can, tol=6e-7):
    global n
    n += 1
    d = abs(ind - can)
    if d > tol:
        rows.append((label, ind, can, d))


for base in ('registered', 'clean_jpeg'):
    A = AN[base]
    # D-H1
    i, c = IND['DH1'][base], V['confirmatory']['DH1'][base]['primary_V10']
    cmp(f'{base} DH1 hard R', i['hard_split_fleet_R'], c['hard_fleet_R'])
    cmp(f'{base} DH1 v10 R', i['v10_fleet_R'], c['v10_fleet_R'])
    cmp(f'{base} DH1 delta', i['mean_d'], c['delta'])
    cmp(f'{base} DH1 n_neg', i['n_negative_d'], c['n_negative'], 0)
    cmp(f'{base} DH1 p', i['sign_flip_p_two_sided'], c['p_signflip_exact'])
    for m, v in i['per_system'].items():
        cs = c['per_system'][m]
        cmp(f'{base} DH1 {m} hard R', v.get('hard_R', v.get('R_hard', 0)), cs['hard_R'])
    # D-H2
    for cond in ('defocus_blur:3', 'motion_blur:4'):
        i, c = IND['DH2'][base][cond], V['confirmatory']['DH2'][base]['conditions'][cond]
        cmp(f'{base} DH2 {cond} table', i['fleet_R_Table'], c['fleet_R_table'])
        cmp(f'{base} DH2 {cond} text', i['fleet_R_Text'], c['fleet_R_text'])
        cmp(f'{base} DH2 {cond} dR', i['dR_Table_minus_Text'], c['dR'])
    # type drops at s4
    for t, v in IND['per_type_rel_drop_pct_s4_hard_split_V10'][base].items():
        cmp(f'{base} drop {t}', v, A['type_tables'][t]['s4']['hard_drop_pct'], 6e-5)
    # legibility
    i, c = IND['legibility_own_panel'][base], A['legibility']['own_subset_panel']
    cmp(f'{base} leg r', i['pearson_r_R_vs_own_dCER'], c['pooled_D1_D2']['r_R_dCER'])
    cmp(f'{base} leg slope', i['ols_slope_x100_ndcg_diff_on_own_dCER'], c['regression_dndcg_on_dcer']['slope_pts_per_unit_cer'], 6e-5)
    # monotonicity and R > 1.02
    for s in ('D1', 'D2'):
        cmp(f'{base} mono {s}', IND['monotonicity_hard_split_V10'][base][s]['pct_monotone'], A['monotonicity'][SUB[s]]['clean_inclusive_pct'], 6e-5)
        cmp(f'{base} R>1.02 {s}', IND['cells_R_gt_1_02_V10'][base][s]['n_R_gt_1_02'], A['R_above_one'][SUB[s]]['n_R_gt_1_02'], 0)
    # H1 contrasts
    i, c = IND['H1_contrasts_hard_split'][base], A['H1_hard']
    cmp(f'{base} H1 dse', i['colqwen2_minus_dse_x100'], c['colqwen2_minus_dse']['hard_diff_R_pts'], 6e-5)
    cmp(f'{base} H1 gme', i['colqwen2_minus_gme_x100'], c['colqwen2_minus_gme']['hard_diff_R_pts'], 6e-5)
    cmp(f'{base} H1 jina', i['jina_multi_minus_jina_single_x100'], c['jina_multi_minus_single']['hard_diff_R_pts'], 6e-5)
    for m, v in i['flat_R'].items():
        cmp(f'{base} flat {m}', v, A['per_system']['per_system'][m]['flat_hard'])
    # C2
    cmp(f'{base} C2', IND['C2'][base]['statistic_mean_L_TC_minus_L_v10'], V['confirmatory']['C2'][base]['statistic_mean_diff_pts'], 6e-5)
    # engine swap: D1 and D2 pairs only (TC: canonical uses the primary queries, the recompute all 9,600)
    can_pairs = {(p['subset'], p['condition']): p for p in A['ocr_vs_visual']['engine_swap']['pairs']}
    for p in IND['engine_swap'][base]['pairs']:
        if p['subset'] == 'TC':
            continue
        cp = can_pairs[(SUB[p['subset']], p['condition'])]
        cmp(f"{base} swap {p['subset']} {p['condition']} tess", p['R_tesseract'], cp['R_tesseract'])
        cmp(f"{base} swap {p['subset']} {p['condition']} surya", p['R_surya'], cp['R_surya_bm25'])

# clean quality (lossless) and container ratios on D1, D2
for m, v in IND['clean_quality_lossless_ndcg5'].items():
    cmp(f'clean D1 {m}', v['D1'], AN['registered']['clean']['per_row'][m]['D1_clean_ndcg5'])
    cmp(f'clean D2 {m}', v['D2'], AN['registered']['clean']['per_row'][m]['D2_clean_ndcg5'])
tc_cr = []
for m, v in IND['container_ratio'].items():
    for s in ('D1', 'D2'):
        cmp(f'CR {s} {m}', v[s]['CR'], V['jpeg_control']['container_ratio'][m][SUB[s]]['CR'])
    tc_cr.append((m, v['TC']['CR'], V['jpeg_control']['container_ratio'][m].get(TC, {}).get('CR')))
# TC within-family accuracy (primary) and C1
acc_can = {m: x['acc'] for m, x in V['confirmatory']['C1']['registered']['accuracy_clean_primary'].items()}
acc_can_j = {m: x['acc'] for m, x in V['confirmatory']['C1']['clean_jpeg']['accuracy_clean_primary'].items()}
for m, v in IND['TC_within_family_accuracy_primary']['per_row'].items():
    cmp(f'TC acc clean {m}', v['clean'], acc_can[m])
    cmp(f'TC acc clean_jpeg {m}', v['clean_jpeg:1'], acc_can_j[m])
    lad = AN['clean_jpeg']['TC_ladders']['per_row'].get(m, {})
    for cond in ('defocus_blur:2', 'defocus_blur:4'):
        if cond in v and cond in lad:
            cmp(f'TC acc {cond} {m}', v[cond], lad[cond]['acc_wf'])
# clustered CIs
cc = V['clustered_ci']
i = IND['legibility_own_panel']['clean_jpeg']['cr1_clusters_condition']
cmp('v11 CR1 48 lo', i['ci95_low'], cc['v11_legibility']['condition_clusters']['ci95'][0])
cmp('v11 CR1 48 hi', i['ci95_high'], cc['v11_legibility']['condition_clusters']['ci95'][1])
i = IND['legibility_own_panel']['clean_jpeg']['cr1_clusters_subset_condition']
cmp('v11 CR1 96 lo', i['ci95_low'], cc['v11_legibility']['subset_condition_clusters']['ci95'][0])
cmp('v11 CR1 96 hi', i['ci95_high'], cc['v11_legibility']['subset_condition_clusters']['ci95'][1])
i = IND['v10_dissociation']
cmp('v10 r', i['pearson_r_R_vs_v10_panel_cer'], cc['v10_dissociation']['pooled_r_visual10'])
cmp('v10 CR1 48 lo', i['cr1_clusters_condition']['ci95_low'], cc['v10_dissociation']['condition_clusters']['ci95'][0])
cmp('v10 CR1 48 hi', i['cr1_clusters_condition']['ci95_high'], cc['v10_dissociation']['condition_clusters']['ci95'][1])
cmp('v10 CR1 10 lo', i['cr1_clusters_subset']['ci95_low'], cc['v10_dissociation']['subset_clusters_reproduced']['ci95_t_df9'][0])
cmp('v10 CR1 10 hi', i['cr1_clusters_subset']['ci95_high'], cc['v10_dissociation']['subset_clusters_reproduced']['ci95_t_df9'][1])

print(f'{n} leaves compared, {len(rows)} outside rounding tolerance')
for r in rows:
    print('  MISMATCH', r)
print('TC container ratio (recompute over all 9,600 queries vs canonical):')
for m, a, b in tc_cr:
    print(f'   {m:45s} {a:.6f} {b}')
