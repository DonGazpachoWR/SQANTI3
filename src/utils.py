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

# polyA_dist of a typical polyA signal: the hexamer ends ~21 nt upstream of the
# cleavage site (Tian et al. 2005, NAR; Gruber et al. 2016, Genome Res)
POLYA_SIGNAL_TYPICAL_DIST = -22

def find_polyA_motif(genome_seq, polyA_motif_list):
    """    
    Searches for the polyA motif best placed to act as the polyA signal of a 3' end.

    The polyA signal usually ends 10-35 nt upstream of the cleavage site, so
    among all occurrences of the listed motifs the function reports the one
    closest to that typical position. Reporting the first motif of the list
    wherever it occurs can point to a hexamer far upstream, or right at the
    end, while a well-placed one exists, which makes polyA_dist useless for
    positional rules. Ties keep the list rank.

    Args:
        genome_seq (str): The genomic sequence to search for polyA motifs. The sequence must already be oriented.
        polyA_motif_list (list of str): A ranked list of motifs to search for. The rank only breaks ties.

    Returns:
        tuple: A tuple containing:
            - polyA_motif (str): The best-placed polyA motif. If no motif is found, returns 'NA'.
            - polyA_dist (int or str): The distance (in bases) upstream from the end of the sequence where the motif is found. If no motif is found, returns 'NA'.
            - found (str): 'TRUE' if a motif is found, otherwise 'FALSE'.
    """
    best = ('NA', 'NA', 'FALSE')
    for motif in polyA_motif_list:
        i = genome_seq.find(motif)
        while i >= 0:
            dist = -(len(genome_seq)-i-len(motif)+1)
            offset = abs(dist - POLYA_SIGNAL_TYPICAL_DIST)
            if best[1] == 'NA' or offset < abs(best[1] - POLYA_SIGNAL_TYPICAL_DIST):
                best = (motif, dist, 'TRUE')
            i = genome_seq.find(motif, i + 1)
    return best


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