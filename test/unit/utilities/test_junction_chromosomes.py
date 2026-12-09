"""
test_junction_chromosomes.py

Unit tests for the per-chromosome reading of the junction table of a sample in
SQANTI-reads: the runs of rows of each chromosome are the same whatever the
number of byte ranges the file is scanned in, and the summaries of the table
are the same when the chromosomes are summarized in several processes.

Version: 1.0
Author: Adrian Berenguer-Agustí (I2SysBio-CSIC)
Date: 2026-12-09
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

main_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, main_path)

from src.utilities import sqanti_reads_plots  # noqa: E402

# One sample of the test data (chr22 only).
SAMPLE_DIR = os.path.join(main_path, "test/test_data/sqanti_reads/sqanti_dirs/sqR1")
JUNCTIONS = os.path.join(SAMPLE_DIR, "SQ_R1_junctions.txt")
CLASSIFICATION = os.path.join(SAMPLE_DIR, "SQ_R1_classification.txt")
# Columns and types read by proc_samples.
JXN_COLS = ['isoform', 'chrom', 'strand', 'junction_number', 'genomic_start_coord',
            'genomic_end_coord', 'junction_category', 'diff_to_Ref_start_site',
            'diff_to_Ref_end_site', 'canonical', 'total_coverage_unique']
JXN_DTYPES = {'isoform': 'string', 'chrom': 'string', 'strand': 'string',
              'junction_number': 'string', 'genomic_start_coord': 'Int64',
              'genomic_end_coord': 'Int64', 'junction_category': 'string',
              'diff_to_Ref_start_site': 'Int64', 'diff_to_Ref_end_site': 'Int64',
              'canonical': 'string', 'total_coverage_unique': 'Int64'}
# Rows of each run when the chromosomes of the test table are interleaved.
RUN_ROWS = 700
# Junctions written on a chromosome without reference sites.
UNSITED_ROWS = 40


def _two_chromosome_sample(tmp_path) -> tuple[str, pd.DataFrame]:
    """Write a junction table with the reads of the sample on chr22 and a
    copy of them (renamed) on chr21, in alternating runs of rows with some
    empty lines, and give its classification.

    Args:
        tmp_path: Folder of the test.

    Returns:
        Path of the junction table and the classification (isoform, chrom
        and associated_gene).
    """
    with open(JUNCTIONS) as handle:
        header = handle.readline()
        lines = handle.readlines()
    copy = []
    for line in lines:
        fields = line.split("\t")
        fields[0] = f"{fields[0]}_b"
        fields[1] = "chr21"
        copy.append("\t".join(fields))
    path = tmp_path / "S_junctions.txt"
    with open(path, "w") as out:
        out.write(header)
        for i in range(0, len(lines), RUN_ROWS):
            out.writelines(lines[i:i + RUN_ROWS])
            out.write("\n")
            out.writelines(copy[i:i + RUN_ROWS])
    class_DF = pd.read_csv(CLASSIFICATION, sep="\t",
                           usecols=['isoform', 'chrom', 'associated_gene'],
                           dtype=sqanti_reads_plots.TEXT_DTYPE)
    class_copy = class_DF.assign(isoform=class_DF['isoform'] + "_b", chrom="chr21")
    class_DF = pd.concat([class_DF, class_copy], ignore_index=True)
    class_DF['chrom'] = class_DF['chrom'].astype(sqanti_reads_plots.TEXT_DTYPE)
    result = (str(path), class_DF)

    return result


def test_row_runs_same_in_ranges(tmp_path):
    jxn_file, _ = _two_chromosome_sample(tmp_path)
    one = sqanti_reads_plots._chromosome_row_runs(jxn_file)
    assert list(one) == ["chr22", "chr21"]
    assert len(one["chr22"]) > 1
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n_ranges in (2, 3, 7, 50):
            assert sqanti_reads_plots._chromosome_row_runs(jxn_file, pool, n_ranges) == one


def test_parallel_summaries_same_as_serial(tmp_path, monkeypatch):
    jxn_file, class_DF = _two_chromosome_sample(tmp_path)
    ref_DF = pd.DataFrame({'gene_id': class_DF['associated_gene'].dropna().unique()})
    cfg = {}
    serial = sqanti_reads_plots._summarize_junction_table(
        jxn_file, JXN_COLS, JXN_DTYPES, class_DF, ref_DF, cfg, "S", "factor", "a")
    monkeypatch.setattr(sqanti_reads_plots, "PARALLEL_JUNCTION_BYTES", 0)
    parallel = sqanti_reads_plots._summarize_junction_table(
        jxn_file, JXN_COLS, JXN_DTYPES, class_DF, ref_DF, cfg, "S", "factor", "a",
        workers=3)
    assert serial.keys() == parallel.keys()
    for key, value in serial.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(parallel[key], value)
        else:
            assert parallel[key] == value
    assert serial["n_junctions"] == 2 * (sum(1 for _ in open(JUNCTIONS)) - 1)


def test_chromosome_without_sites(tmp_path, monkeypatch):
    # A chromosome whose junctions have no distance to a reference site
    # (a scaffold without annotation) adds no site to the cv table
    jxn_file, class_DF = _two_chromosome_sample(tmp_path)
    with open(JUNCTIONS) as handle:
        header = handle.readline().rstrip("\n").split("\t")
        lines = [handle.readline() for _ in range(UNSITED_ROWS)]
    start_col = header.index('diff_to_Ref_start_site')
    end_col = header.index('diff_to_Ref_end_site')
    with open(jxn_file, "a") as out:
        for line in lines:
            fields = line.split("\t")
            fields[0] = f"{fields[0]}_c"
            fields[1] = "chrUn"
            fields[start_col] = "NA"
            fields[end_col] = "NA"
            out.write("\t".join(fields))
    isoforms = pd.Series([line.split("\t")[0] + "_c" for line in lines]).unique()
    class_copy = pd.DataFrame({'isoform': isoforms, 'chrom': "chrUn",
                               'associated_gene': "novelGene_chrUn"})
    class_DF = pd.concat([class_DF, class_copy.astype(class_DF.dtypes.to_dict())],
                         ignore_index=True)
    ref_DF = pd.DataFrame({'gene_id': class_DF['associated_gene'].dropna().unique()})
    serial = sqanti_reads_plots._summarize_junction_table(
        jxn_file, JXN_COLS, JXN_DTYPES, class_DF, ref_DF, {}, "S", "factor", "a")
    monkeypatch.setattr(sqanti_reads_plots, "PARALLEL_JUNCTION_BYTES", 0)
    parallel = sqanti_reads_plots._summarize_junction_table(
        jxn_file, JXN_COLS, JXN_DTYPES, class_DF, ref_DF, {}, "S", "factor", "a",
        workers=3)
    for key, value in serial.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(parallel[key], value)
        else:
            assert parallel[key] == value
    assert serial["n_junctions"] == 2 * (sum(1 for _ in open(JUNCTIONS)) - 1) + UNSITED_ROWS


def test_read_missing_from_its_chromosome(tmp_path, monkeypatch):
    # A read whose classification row is on another chromosome than its
    # junctions: that chromosome is summarized with the whole classification
    jxn_file, class_DF = _two_chromosome_sample(tmp_path)
    jxn = pd.read_csv(jxn_file, sep="\t", usecols=JXN_COLS)
    with_sites = (jxn['chrom'] == "chr21") & jxn['diff_to_Ref_start_site'].notna() \
        & jxn['diff_to_Ref_end_site'].notna()
    target = jxn.loc[with_sites, 'isoform'].iloc[0]
    class_DF.loc[class_DF['isoform'] == target, 'chrom'] = "chrX"
    runs = sqanti_reads_plots._chromosome_row_runs(jxn_file)
    chr21_genes = class_DF.loc[class_DF['chrom'] == "chr21", ['isoform', 'associated_gene']]
    assert sqanti_reads_plots._chromosome_junction_summaries(
        jxn_file, runs["chr21"], JXN_COLS, JXN_DTYPES, chr21_genes, "S", "factor", "a",
        15) is None
    ref_DF = pd.DataFrame({'gene_id': class_DF['associated_gene'].dropna().unique()})
    serial = sqanti_reads_plots._summarize_junction_table(
        jxn_file, JXN_COLS, JXN_DTYPES, class_DF, ref_DF, {}, "S", "factor", "a")
    monkeypatch.setattr(sqanti_reads_plots, "PARALLEL_JUNCTION_BYTES", 0)
    parallel = sqanti_reads_plots._summarize_junction_table(
        jxn_file, JXN_COLS, JXN_DTYPES, class_DF, ref_DF, {}, "S", "factor", "a",
        workers=2)
    pd.testing.assert_frame_equal(parallel["cv_DF"], serial["cv_DF"])
    pd.testing.assert_frame_equal(parallel["count_jxns_DF"], serial["count_jxns_DF"])
