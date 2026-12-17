# unctions with no imports within SQANTI3
import bisect
from collections.abc import Iterable
import math
import os
import re

def is_expressed(count, min_expression):
    """Whether a count is expression in a sample, given --min_expression.

    With min_expression 0 (the default) any count above 0 is expression; otherwise
    the count must reach min_expression. Works on numbers and on pandas objects.
    """
    if min_expression == 0:
        return count > 0
    return count >= min_expression

def mergeDict(dict1, dict2):
    """ Merge dictionaries to collect info from several files"""
    dict3 = {**dict1, **dict2}
    for key, value in dict3.items():
        if key in dict1 and key in dict2:
                dict3[key] = [value , dict1[key]]
    return dict3

def flatten(lis):
     """ Recursively flattens a nested iterable"""
     for item in lis:
         if isinstance(item, Iterable) and not isinstance(item, str):
             for x in flatten(item):
                 yield x
         else:
             yield item

def pstdev(data):
    """Calculates the population standard deviation."""
    n = len(data)
    mean = sum(data)*1. / n  # mean
    var = sum(pow(x - mean, 2) for x in data) / n  # variance
    return math.sqrt(var)  # standard deviation

def find_polyA_motif(genome_seq, polyA_motif_list):
    """    
    Searches for the first occurrence of any polyA motif from a ranked list within a given genomic sequence.

    Args:
        genome_seq (str): The genomic sequence to search for polyA motifs. The sequence must already be oriented.
        polyA_motif_list (list of str): A ranked list of motifs to search for. The function will report the first motif found.

    Returns:
        tuple: A tuple containing:
            - polyA_motif (str): The first polyA motif found in the sequence. If no motif is found, returns 'NA'.
            - polyA_dist (int or str): The distance (in bases) upstream from the end of the sequence where the motif is found. If no motif is found, returns 'NA'.
            - found (str): 'TRUE' if a motif is found, otherwise 'FALSE'.
    """
    for motif in polyA_motif_list:
        i = genome_seq.find(motif)
        if i >= 0:
            return motif, -(len(genome_seq)-i-len(motif)+1), 'TRUE'
    return 'NA', 'NA', 'FALSE'


# Scores of minimap2 used to find the adenine stretch an aligner extends
# a read over: a match adds one and a mismatch takes two, so a stretch
# grows while more than two thirds of its bases are adenines.
STRETCH_A_SCORE = 1
STRETCH_OTHER_SCORE = -2

# Longest adenine stretch an end is moved along (nt)
STRETCH_MAX = 100

# Bases an end may lie past the 3' border of its stretch and still be
# brought back to it. Homopolymer errors and soft clipping leave read
# ends on either side of the border.
BORDER_TOLERANCE = 10

# Strong polyadenylation signals, and the window where they rescue an
# end, as motif positions relative to the 3' border of the stretch (nt)
BORDER_HEXAMERS = ("AATAAA", "ATTAAA")
BORDER_SIGNAL_START = -45
BORDER_SIGNAL_END = 0

# Complement of the bases, for the reverse strand
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def stretch_length(sequence: str, start: int, forward: bool) -> int:
    """Length of the adenine stretch that starts or ends at a position.

    The stretch is the highest scoring segment under the minimap2
    scores, so it crosses the odd base that is not an adenine instead of
    stopping at it. Among equal scores the shortest segment is taken.

    Args:
        sequence: Oriented sequence, in upper case.
        start: Position between two bases: the stretch is read from
            sequence[start] onwards, or from sequence[start - 1] back.
        forward: Whether to read downstream (True) or upstream (False).

    Returns:
        Length of the stretch over at most STRETCH_MAX bases, zero when
        no segment scores above zero.
    """
    best = 0
    length = 0
    score = 0
    for step in range(STRETCH_MAX):
        base = sequence[start + step] if forward else sequence[start - 1 - step]
        score += STRETCH_A_SCORE if base == "A" else STRETCH_OTHER_SCORE
        if score > best:
            best = score
            length = step + 1
    result = length

    return result


def border_offset(sequence: str, site: int) -> int | None:
    """Distance from an end to the 3' border of its adenine stretch.

    An end followed by a stretch is carried to the end of that stretch,
    where an aligner that extends the read over the genomic adenines
    stops. That end only counts as a border when the stretch closes
    before STRETCH_MAX bases. An end followed by nothing worth crossing
    may lie just past a border, so the nearest border up to
    BORDER_TOLERANCE bases back is taken.

    Args:
        sequence: Oriented sequence, in upper case.
        site: Position of the first base after the end.

    Returns:
        Signed number of bases from the end to the border, positive
        downstream, or None when there is no border within reach.
    """
    length = stretch_length(sequence, site, True)
    offset = None
    closed = (0 < length < STRETCH_MAX
              and not stretch_length(sequence, site + length, True))
    if closed:
        offset = length
    step = 0
    # An end inside a stretch that does not close is not searched back,
    # because the border it belongs to lies ahead and out of reach.
    while offset is None and not length and step <= BORDER_TOLERANCE:
        at = site - step
        if sequence[at - 1] == "A" and not stretch_length(sequence, at, True):
            offset = -step
        step += 1
    result = offset

    return result


def find_polyA_image(chrom_seq, strand: str, pos_TTS: int,
                     window: int) -> tuple[int, float, str]:
    """Move a transcript end to the image of its adenine stretch.

    The image is the 5' border of the adenine stretch whose 3' border
    lies at or just before the end. Each platform leaves the end at a
    different place of that stretch (Iso-Seq trims the tail down to the
    5' border, aligners extend untrimmed ONT reads to the 3' border), so
    the A content read from the image does not depend on the platform.
    The strong hexamers are searched in a window read from the 3' border,
    where the signal of a genuine end lies whatever the platform.

    Args:
        chrom_seq: Chromosome sequence (str or Bio.Seq), any case.
        strand: "+" or "-".
        pos_TTS: TTS position as used by the A content of SQANTI3: the
            0-based exon end on "+", the 0-based exon start on "-".
        window: Bases downstream of the image whose A content is given.

    Returns:
        Signed shift from the end to the image along the transcript
        (negative upstream, zero when the end has no image), the
        percentage of adenines in the window after the image, and
        "TRUE" or "FALSE" for a strong hexamer in the border window.
    """
    flank = 2 * STRETCH_MAX + BORDER_TOLERANCE + window + 1
    # Oriented coordinate of the first base after the end
    site = pos_TTS if strand == "+" else pos_TTS - 1
    low = site - flank if strand == "+" else site - flank + 1
    high = low + 2 * flank
    # Bases beyond the chromosome are read as N, which is never an
    # adenine, so that an end near a chromosome edge keeps its offsets.
    sequence = ("N" * max(-low, 0)
                + str(chrom_seq[max(low, 0):max(high, 0)]).upper())
    sequence += "N" * (2 * flank - len(sequence))
    if strand == "-":
        sequence = sequence.translate(COMPLEMENT)[::-1]
    image = flank
    signal = False
    offset = border_offset(sequence, flank)
    if offset is not None:
        border = flank + offset
        start = border - stretch_length(sequence, border, False)
        if (border - start < STRETCH_MAX
                and not stretch_length(sequence, start, False)):
            image = start
        region = sequence[border + BORDER_SIGNAL_START:
                          border + BORDER_SIGNAL_END]
        signal = any(motif in region for motif in BORDER_HEXAMERS)
    perc_A = sequence[image:image + window].count("A") / window * 100
    result = (image - flank, perc_A, "TRUE" if signal else "FALSE")

    return result


def get_files_from_dir(directory, extension):
    """ Get all files with a given extension from a directory or a file"""
    if os.path.isfile(directory):
        with open(directory) as f:
            return [line.strip() for line in f]  # Corrected strip method call
    else:
        return [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(extension)]
    

def find_closest_in_list(lst, pos):
    """
    Finds the closest value in a sorted list to a given position.

    Args:
        lst (list of int/float): A sorted list of numbers.
        pos (int/float): The position to find the closest value to.

    Returns:
        int/float: The difference between the closest value in the list and the given position.

    Example:
        >>> find_closest_in_list([1, 3, 5, 7], 4)
        -1
    """
    i = bisect.bisect_left(lst, pos)
    if i == 0:
        return lst[0]-pos
    elif i == len(lst):
        return lst[-1]-pos
    else:
        a, b = lst[i-1]-pos, lst[i]-pos
        if abs(a) < abs(b): return a
        else: return b
    
def alphanum_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]

    
def calculate_tss(strand, start0, end1):
    """
    Strand aware calculation of the middle of the peak in the bed file
    If the cage peak length is of 1 nucleotide, the average is not calculcated
    """
    if end1 - start0 > 1:
        tss0 = int((start0 + end1) / 2)
        if strand == '+':
            return tss0
        else:
            return tss0 + 1
    else:
        if strand == '+':
            return start0
        else:
            return end1