#!/usr/bin/env python3
"""AlphaGenome 2 variant-effect analysis for the UKB CVD multi-omics project.

Pipeline (each step resumable — existing outputs are skipped):

  conditions   Refresh supported-condition catalog + write curated CVD panel.
  prepare      Build variant input tables from project artifacts:
                 - variants/gwas_sentinels.tsv   <- cvd_pre/output/lead_snps.csv
                 - variants/cis_pqtl_sentinels.tsv<- TableS5 lead SNPs resolved
                   against cvd_pre/output/pqtl_cis/raw/GCST*.tsv.gz (alleles+pos)
  atlas-scan   Bulk precomputed scoring via AtlasClient.query_variants
               (AVI_SCORE + signed modality scorers). Suitable for thousands
               of variants; writes one long-format parquet per scorer plus a
               top-hit summary TSV.
  score        Live tissue/cell-type-specific scoring via DnaClient.score_variants
               on a curated CVD condition panel (small variant sets only).
  predict      predict_variant deep-dive: REF/ALT tracks for ONE variant x
               condition x outputs -> TSV + REF/ALT overlay PNG.

Allele convention: ALT = the allele whose effect we want a positive sign for
(GWAS risk_allele for sentinels; pQTL effect_allele for cis instruments).
Positive RNA_SEQ score then reads as "risk/effect allele raises expression".
REF/ALT are nominal (the API does not check against the reference genome), so
for variants without allele info the sign is arbitrary and only |score| counts.

API key: reads ALPHA_GENOME_API_KEY from env or ./.env (never printed).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEAD_SNPS = Path('/home/qiao/biobank/cvd_pre/output/lead_snps.csv')
PQTL_RAW = Path('/home/qiao/biobank/cvd_pre/output/pqtl_cis/raw')
TABLES5 = Path('/home/qiao/biobank/UKB_RAP/integrated_reportv3/supplementary/TableS5_cis_pqtl_coverage.tsv')
TABLES6D = Path('/home/qiao/biobank/UKB_RAP/integrated_reportv3/manuscript/supplementary/TableS6d_native_coloc_family.tsv')
BRIDGE = Path('/home/qiao/biobank/UKB_RAP/integrated_reportv3/results/genetic_plasma_diagnostic_bridge_all.csv')

# GCST pQTL sumstats are GRCh37; AlphaGenome is GRCh38. Variant tables built
# from GCST files carry build='grch37' until `lift` rewrites them via NCBI
# eutils esummary chrpos (NC_*.11 accessions = GRCh38).
VARIANT_DIR = HERE / 'variants'
RESULT_DIR = HERE / 'results'

# Canonical CVD loci that must be in the sentinel set if present in lead_snps.csv.
PRIORITY_RSIDS = [
    'rs10455872', 'rs3798220', 'rs73596816',           # LPA
    'rs12740374', 'rs599839', 'rs646776',             # SORT1/CELSR2/PSRC1
    'rs6511720',                                      # LDLR
    'rs11591147',                                     # PCSK9 (coding caveat)
    'rs7412', 'rs429358', 'rs4452060', 'rs4420638',
    'rs1065853', 'rs116843064',                       # APOE/TOMM40/APOC1
    'rs964184', 'rs2266788',                          # APOA5/C3
    'rs247616', 'rs1532624',                          # CETP
    'rs2954021', 'rs28601761',                        # TRIB1
    'rs4299376',                                      # ABCG5/8
    'rs6801957',                                      # SCN10A/SCN5A
    'rs6843082', 'rs2129977', 'rs6847935', 'rs75021220',
    'rs67249485', 'rs17042175',                       # chr4 PITX2 AF cluster
]

# Curated CVD condition panel (verified against supported_conditions 2026-11-13).
CVD_CONDITIONS = [
    'UBERON:0002107',               # liver
    'UBERON:0002107_CL:0000182',    # liver hepatocyte
    'UBERON:0002107_CL:0000235',    # liver macrophage (Kupffer-like)
    'UBERON:0000948',               # heart
    'UBERON:0000948_CL:0000746',    # heart cardiac muscle cell
    'UBERON:0000948_CL:0000235',    # heart macrophage
    'UBERON:0001621',               # coronary artery
    'UBERON:0002257_CL:0002592',    # coronary artery smooth muscle cell
    'UBERON:0002257_CL:2000018',    # coronary artery endothelial cell
    'UBERON:0000947',               # aorta
    'UBERON:0001013',               # adipose tissue
    'UBERON:0035818_CL:0000235',    # visceral fat macrophage
    'UBERON:0000178',               # blood
    'UBERON:0000178_CL:0001054',    # blood CD14+ monocyte
    'UBERON:0000178_CL:0000235',    # blood macrophage
    'UBERON:0001155_CL:0000235',    # colon macrophage (ETS2-style control)
]

ATLAS_SIGNED = ['RNA_SEQ', 'CAGE', 'DNASE', 'ATAC', 'CHIP_TF', 'CHIP_HISTONE']
ALLELE_RE = re.compile(r'^([ACGT])/([ACGT])$')

log = logging.getLogger('alphagenome_scan')


def load_key() -> str:
    key = os.environ.get('ALPHA_GENOME_API_KEY')
    if not key and (HERE / '.env').exists():
        for line in (HERE / '.env').read_text().splitlines():
            m = re.match(r'\s*ALPHA_GENOME_API_KEY\s*=\s*(\S+)', line)
            if m:
                key = m.group(1)
    if not key:
        sys.exit('ALPHA_GENOME_API_KEY not found in env or ./.env')
    return key


def atlas_client():
    from alphagenome.atlas import atlas
    return atlas.create(load_key())


def dna_client_v2():
    from alphagenome.models.v2 import dna_client
    return dna_client.create(load_key())


def chrnorm(c) -> str:
    c = str(c).strip()
    return c if c.startswith('chr') else f'chr{c}'


# ---------------------------------------------------------------- conditions
def cmd_conditions(_args):
    client = dna_client_v2()
    cond = client.supported_conditions()
    RESULT_DIR.mkdir(exist_ok=True)
    cond.to_parquet(RESULT_DIR / 'supported_conditions.parquet')
    panel = cond[cond['condition'].isin(CVD_CONDITIONS)]
    panel.to_csv(RESULT_DIR / 'cvd_condition_panel.tsv', sep='\t', index=False)
    missing = set(CVD_CONDITIONS) - set(panel['condition'])
    log.info('conditions=%d, panel=%d, missing=%s', len(cond), len(panel), missing or 'none')


# ------------------------------------------------------------------- prepare
def _parse_lead_snps(top_n: int) -> pd.DataFrame:
    df = pd.read_csv(LEAD_SNPS)
    df = df[df['chr'].notna() & df['pos'].notna() & df['alleles'].astype(str).str.match(ALLELE_RE)]
    rows = []
    for _, r in df.iterrows():
        a1, a2 = ALLELE_RE.match(str(r['alleles'])).groups()
        risk = str(r['risk_allele']) if isinstance(r['risk_allele'], str) else a2
        alt = risk if risk in (a1, a2) else a2
        ref = a2 if alt == a1 else a1
        rows.append(dict(
            variant_id=f"{chrnorm(r['chr'])}:{int(r['pos'])}:{ref}>{alt}",
            rsid=r['rsid'], chr=chrnorm(r['chr']), pos=int(r['pos']),
            ref=ref, alt=alt, effect_allele=alt,
            source='gwas_lead', gene='', efo_id=r['efo_id'],
            beta=r.get('beta', np.nan), pvalue=r.get('pvalue', np.nan),
            priority=r['rsid'] in PRIORITY_RSIDS))
    out = pd.DataFrame(rows).drop_duplicates('variant_id').drop_duplicates('rsid')
    pri = out[out['priority']]
    rest = out[~out['priority']].assign(absbeta=lambda d: d['beta'].abs())
    rest = rest.sort_values('absbeta', ascending=False, na_position='last')
    return pd.concat([pri, rest]).head(top_n)


def _resolve_pqtl_sentinels() -> pd.DataFrame:
    t5 = pd.read_csv(TABLES5, sep='\t')
    rows = []
    for _, r in t5.iterrows():
        acc = str(r.get('ukbppp_accession', ''))
        f = PQTL_RAW / f'{acc}.tsv.gz'
        for endpoint in ('CAD', 'HF'):
            rsid = r.get(f'{endpoint}_lead_snp')
            if not isinstance(rsid, str) or not rsid.startswith('rs') or not f.exists():
                continue
            hit = None
            m = subprocess.run(['zgrep', '-m1', rsid, str(f)], capture_output=True, text=True)
            for line in m.stdout.splitlines():
                c = line.rstrip('\n').split('\t')
                if len(c) >= 10 and c[9] == rsid:
                    hit = c
                    break
            if not hit:
                continue
            rows.append(dict(
                variant_id=f"chr{hit[0]}:{hit[1]}:{hit[3]}>{hit[2]}",
                rsid=rsid, chr=chrnorm(hit[0]), pos=int(hit[1]),
                ref=hit[3], alt=hit[2], effect_allele=hit[2],
                source=f'cis_pqtl_{endpoint}', gene=r['gene'],
                efo_id=endpoint, beta=float(hit[4]), pvalue=float(hit[7]),
                priority=False))
    return pd.DataFrame(rows).drop_duplicates('variant_id')


def _resolve_coloc_ivs() -> pd.DataFrame:
    """Top cis-pQTL (min p in coloc window, rsid present) per TableS6d passer."""
    t6 = pd.read_csv(TABLES6D, sep='\t')
    passers = t6[t6.iloc[:, -1] == True]  # noqa: E712 last col = grid_and_perm_pass
    rows = []
    for (acc, ch, lo, hi), grp in passers.groupby(['acc', 'chr', 'lo', 'hi']):
        f = PQTL_RAW / f'{acc}.tsv.gz'
        if not f.exists():
            log.warning('missing %s', f)
            continue
        cmd = ("zcat %s | awk -F'\\t' 'NR>1 && $1==%s && $2>=%d && $2<=%d "
               "&& $10!=\"NA\" {print $8,$0}' | sort -g | head -1") % (f, ch, lo, hi)
        m = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if not m.stdout.strip():
            log.warning('no rs-id SNP in %s window %s:%d-%d', acc, ch, lo, hi)
            continue
        c = m.stdout.split(None, 1)[1].rstrip('\n').split('\t')
        for gene, endpoint in zip(grp['gene'], grp['endpoint']):
            rows.append(dict(
                variant_id=f"chr{c[0]}:{c[1]}:{c[3]}>{c[2]}",  # grch37 placeholder
                rsid=c[9], chr=chrnorm(c[0]), pos=int(c[1]),
                ref=c[3], alt=c[2], effect_allele=c[2],
                source=f"coloc_iv_{'HF' if 'HF' in endpoint else 'MI'}",
                gene=gene, efo_id=endpoint, beta=float(c[4]),
                pvalue=float(c[7]), priority=False, build='grch37'))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(['variant_id', 'gene'])


def _lift_grch38(df: pd.DataFrame) -> pd.DataFrame:
    """Batch-lift grch37 rows to GRCh38 via NCBI esummary chrpos (one call)."""
    import urllib.request
    if df.empty or 'build' not in df.columns:
        return df
    rsids = df.loc[df['build'] == 'grch37', 'rsid'].dropna().unique()
    if not len(rsids):
        return df
    ids = ','.join(r.replace('rs', '') for r in rsids)
    url = ('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi'
           f'?db=snp&id={ids}&retmode=json')
    d = json.load(urllib.request.urlopen(url, timeout=30))['result']
    pos38 = {f'rs{u}': tuple(d[u]['chrpos'].split(':')) for u in d['uids']}
    for i, r in df.iterrows():
        if r.get('build') == 'grch37' and r['rsid'] in pos38:
            ch38, p38 = pos38[r['rsid']]
            df.loc[i, 'chr'] = f'chr{ch38}'
            df.loc[i, 'pos'] = int(p38)
            df.loc[i, 'variant_id'] = f"chr{ch38}:{p38}:{r['ref']}>{r['alt']}"
            df.loc[i, 'build'] = 'grch38'
    missing = set(rsids) - set(pos38)
    if missing:
        log.warning('no GRCh38 mapping for %s', missing)
    return df


def cmd_prepare(args):
    VARIANT_DIR.mkdir(exist_ok=True)
    g = _parse_lead_snps(args.top_n)
    g['build'] = 'grch38'
    g.to_csv(VARIANT_DIR / 'gwas_sentinels.tsv', sep='\t', index=False)
    p = _resolve_pqtl_sentinels()
    if not p.empty:
        p['build'] = 'grch37'
    c = _resolve_coloc_ivs()
    pq = _lift_grch38(pd.concat([p, c], ignore_index=True))
    pq.to_csv(VARIANT_DIR / 'cis_pqtl_sentinels.tsv', sep='\t', index=False)
    log.info('gwas_sentinels=%d (priority=%d), cis_pqtl+coloc_iv=%d (grch38=%d)',
             len(g), int(g['priority'].sum()), len(pq), int((pq['build'] == 'grch38').sum()))


def _load_variants(sources: list[str]) -> pd.DataFrame:
    frames = []
    for s in sources:
        p = VARIANT_DIR / f'{s}.tsv'
        if not p.exists():
            sys.exit(f'{p} missing — run `prepare` first')
        frames.append(pd.read_csv(p, sep='\t'))
    out = pd.concat(frames).drop_duplicates('variant_id').reset_index(drop=True)
    if 'build' in out.columns:
        dropped = out[out['build'] != 'grch38']
        if len(dropped):
            log.warning('dropping %d non-GRCh38 variants: %s',
                        len(dropped), dropped['rsid'].tolist())
        out = out[out['build'] == 'grch38'].reset_index(drop=True)
    return out


def _to_variants(df: pd.DataFrame):
    from alphagenome.data import genome
    return [genome.Variant(chromosome=r.chr, position=int(r.pos),
                           reference_bases=r.ref, alternate_bases=r.alt,
                           name=r.rsid if isinstance(r.rsid, str) else '')
            for r in df.itertuples()]


def _swapped(v):
    from alphagenome.data import genome
    return genome.Variant(chromosome=v.chromosome, position=v.position,
                          reference_bases=v.alternate_bases,
                          alternate_bases=v.reference_bases, name=v.name)


def _query_variants_safe(ac, variants, scorers):
    """Query one batch; auto-flip REF/ALT when the server reports the true REF.

    Returns (results_dict, swaps) where swaps maps variant_id -> True when the
    submitted ALT turned out to be the reference base (so the effect allele in
    the input table is the REF and the signed score must be inverted for
    risk-allele-directional reading).
    """
    results, swaps = {}, {}
    for v in variants:
        try:
            res = ac.query_variants([v], requested_scorers=scorers, progress_bar=False)
        except ValueError as e:
            if 'reference base does not match' not in str(e):
                log.warning('skip %s: %s', v, e)
                continue
            try:
                res = ac.query_variants([_swapped(v)], requested_scorers=scorers, progress_bar=False)
                swaps[str(_swapped(v))] = True
            except ValueError as e2:
                log.warning('skip %s after swap: %s', v, e2)
                continue
        for k, ad in res.items():
            results.setdefault(k, []).append(ad)
    merged = {}
    for k, ads in results.items():
        import anndata as ad_
        merged[k] = ad_.concat(ads, axis=0, merge='same') if len(ads) > 1 else ads[0]
    return merged, swaps


# ---------------------------------------------------------------- atlas-scan
def _flatten_scorer(ad, scorer: str) -> pd.DataFrame:
    """AnnData -> long df. obs may carry variant(+gene) or variant only."""
    X = np.asarray(ad.X.todense() if hasattr(ad.X, 'todense') else ad.X, dtype=np.float32)
    obs = ad.obs.reset_index(drop=True).copy()
    var = ad.var.reset_index(drop=True)
    if 'variant' in obs.columns:
        obs['variant'] = obs['variant'].astype(str)
    else:  # variant identifiers live in the obs index for flat scorers
        obs['variant'] = ad.obs.index.astype(str)
    keep = [c for c in ('biosample_name', 'ontology_curie', 'biosample_type',
                        'transcription_factor', 'histone_mark', 'gtex_tissue') if c in var.columns]
    recs = []
    for i in range(X.shape[0]):
        nz = np.where(np.abs(X[i]) > 0)[0]
        for j in nz:
            rec = dict(variant=obs.loc[i, 'variant'], scorer=scorer, score=float(X[i, j]))
            for k in ('gene_id', 'gene_name'):
                if k in obs.columns:
                    rec[k] = obs.loc[i, k]
            for k in keep:
                rec[k] = var.loc[j, k]
            recs.append(rec)
    return pd.DataFrame(recs)


def cmd_atlas_scan(args):
    ac = atlas_client()
    vdf = _load_variants(args.sources)
    if args.rsid:
        vdf = vdf[vdf['rsid'].isin(args.rsid)]
    vdf = vdf.head(args.top_n) if args.top_n else vdf
    RESULT_DIR.mkdir(exist_ok=True)
    scorers = args.scorers or ['AVI_SCORE'] + ATLAS_SIGNED
    variants_all = _to_variants(vdf)
    done = set()
    flag = RESULT_DIR / 'atlas_done.txt'
    if flag.exists():
        done = set(flag.read_text().split())
    todo = [v for v, (_, r) in zip(variants_all, vdf.iterrows()) if r['variant_id'] not in done]
    log.info('atlas-scan: %d variants total, %d cached, %d to run', len(vdf), len(done), len(todo))
    swap_map = {}
    if (RESULT_DIR / 'atlas_ref_swapped.tsv').exists():
        swap_map = dict(pd.read_csv(RESULT_DIR / 'atlas_ref_swapped.tsv',
                                    sep='\t', header=None, names=['variant', 'swapped'])
                        .itertuples(index=False))
    for i in range(0, len(todo), args.chunk):
        batch = todo[i:i + args.chunk]
        res, swaps = _query_variants_safe(ac, batch, scorers)
        swap_map.update(swaps)
        for scorer, ad in res.items():
            long = _flatten_scorer(ad, scorer)
            if long.empty:
                continue
            out = RESULT_DIR / f'atlas_{scorer}.parquet'
            if out.exists():
                long = pd.concat([pd.read_parquet(out), long], ignore_index=True)
            long.to_parquet(out)
        with flag.open('a') as fh:
            for v in batch:
                fh.write(str(v) + '\n')
        log.info('  batch %d-%d done', i, i + len(batch) - 1)
    pd.Series(swap_map).to_csv(RESULT_DIR / 'atlas_ref_swapped.tsv', sep='\t', header=False)
    _summarize_atlas()


def _summarize_atlas():
    """Top-hit summary: RNA_SEQ gene x tissue hits + AVI magnitude ranking."""
    frames = []
    for scorer, p in [(f.stem.replace('atlas_', ''), f)
                      for f in RESULT_DIR.glob('atlas_*.parquet')]:
        d = pd.read_parquet(p)
        if 'gene_name' in d.columns:
            d = d[d['score'].abs() >= 0.3]
        else:
            d = d[d['score'].abs() >= 0.5]
        frames.append(d)
    if not frames:
        return
    hits = pd.concat(frames, ignore_index=True)
    swap_file = RESULT_DIR / 'atlas_ref_swapped.tsv'
    if swap_file.exists():
        swapped = set(pd.read_csv(swap_file, sep='\t', header=None)[0])
        hits['effect_dir_score'] = np.where(hits['variant'].isin(swapped),
                                            -hits['score'], hits['score'])
    else:
        hits['effect_dir_score'] = hits['score']
    hits.to_csv(RESULT_DIR / 'atlas_top_hits.tsv', sep='\t', index=False)
    if (RESULT_DIR / 'atlas_AVI_SCORE.parquet').exists():
        avi = pd.read_parquet(RESULT_DIR / 'atlas_AVI_SCORE.parquet')
        avi = avi.assign(abs_score=avi['score'].abs()).sort_values('abs_score', ascending=False)
        avi.to_csv(RESULT_DIR / 'atlas_avi_ranked.tsv', sep='\t', index=False)
    log.info('summary: %d hit rows -> atlas_top_hits.tsv', len(hits))


# --------------------------------------------------------------------- score
def cmd_score(args):
    from alphagenome.models.v2 import variant_scorers as vs
    client = dna_client_v2()
    vdf = _load_variants(args.sources)
    if args.rsid:
        vdf = vdf[vdf['rsid'].isin(args.rsid)]
    vdf = vdf.head(args.top_n or 20)
    conditions = args.conditions or CVD_CONDITIONS
    scorers = [vs.RECOMMENDED_VARIANT_SCORERS[k] for k in
               (args.scorers or ['RNA_SEQ', 'CAGE', 'SPLICE_SITES', 'SPLICE_JUNCTIONS'])
               if k in vs.RECOMMENDED_VARIANT_SCORERS]
    intervals = [v.reference_interval.resize(2**20) for v in _to_variants(vdf)]
    results = client.score_variants(
        intervals=intervals, variants=_to_variants(vdf),
        conditions=conditions, variant_scorers=scorers, progress_bar=True)
    tidy = vs.tidy_scores(results)
    out = RESULT_DIR / 'live_scores.tsv'
    tidy.to_csv(out, sep='\t', index=False)
    log.info('live scores: %d rows -> %s', len(tidy), out)


# ------------------------------------------------------------------- predict
def cmd_predict(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client as dc
    from alphagenome.visualization import plot_components
    client = dna_client_v2()
    vdf = _load_variants(args.sources)
    hit = vdf[vdf['rsid'] == args.rsid]
    if hit.empty:
        sys.exit(f'{args.rsid} not in prepared tables')
    r = hit.iloc[0]
    variant = genome.Variant(chromosome=r.chr, position=int(r.pos),
                             reference_bases=r.ref, alternate_bases=r.alt, name=r.rsid)
    interval = variant.reference_interval.resize(dc.SEQUENCE_LENGTH_1MB)
    outputs = {dc.OutputType[k] for k in (args.outputs or ['RNA_SEQ', 'CAGE', 'ATAC', 'DNASE'])}
    for cond in (args.conditions or CVD_CONDITIONS[:4]):
        out = client.predict_variant(interval=interval, variant=variant,
                                     requested_outputs=outputs, condition=cond)
        tag = f"{args.rsid}_{cond.replace(':', '-')}"
        for ot in outputs:
            attr = ot.name.lower()
            ref_t, alt_t = getattr(out.reference, attr, None), getattr(out.alternate, attr, None)
            if ref_t is None or alt_t is None:
                continue
            try:
                plot_components.plot(
                    [plot_components.OverlaidTracks(
                        tdata={'REF': ref_t, 'ALT': alt_t},
                        colors={'REF': 'dimgrey', 'ALT': 'crimson'})],
                    interval=ref_t.interval.resize(2**15),
                    annotations=[plot_components.VariantAnnotation([variant], alpha=0.8)])
                plt.savefig(RESULT_DIR / f'{tag}_{attr}.png', dpi=200, bbox_inches='tight')
                plt.close('all')
            except Exception as e:  # noqa: BLE001
                log.warning('plot %s %s failed: %s', tag, attr, e)
        log.info('predict done: %s', cond)


# ----------------------------------------------------------------------- cli
def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('conditions').set_defaults(fn=cmd_conditions)

    p = sub.add_parser('prepare')
    p.add_argument('--top-n', type=int, default=500)
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser('atlas-scan')
    p.add_argument('--sources', nargs='+', default=['gwas_sentinels', 'cis_pqtl_sentinels'])
    p.add_argument('--scorers', nargs='+')
    p.add_argument('--top-n', type=int)
    p.add_argument('--rsid', nargs='+')
    p.add_argument('--chunk', type=int, default=100)
    p.set_defaults(fn=cmd_atlas_scan)

    p = sub.add_parser('score')
    p.add_argument('--sources', nargs='+', default=['cis_pqtl_sentinels'])
    p.add_argument('--scorers', nargs='+')
    p.add_argument('--conditions', nargs='+')
    p.add_argument('--top-n', type=int)
    p.add_argument('--rsid', nargs='+')
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser('predict')
    p.add_argument('rsid')
    p.add_argument('--sources', nargs='+', default=['gwas_sentinels', 'cis_pqtl_sentinels'])
    p.add_argument('--outputs', nargs='+')
    p.add_argument('--conditions', nargs='+')
    p.set_defaults(fn=cmd_predict)

    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
