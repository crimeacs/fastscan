# What is new here, and what is not

Mostly, fastscan is careful engineering of known ideas. This page names them, so that nobody has to find out alone.

## Known before

| Idea | Where it was before |
|---|---|
| Finding all pairs above a similarity, without a query | Bayardo, Ma and Srikant, [*Scaling up all pairs similarity search*](https://doi.org/10.1145/1242572.1242591), WWW 2007, and many exact set joins since |
| All pairs of binary fingerprints above a Tanimoto similarity, by counting bits with SIMD | Dalke, [*The chemfp project*](https://doi.org/10.1186/s13321-019-0398-8), J. Cheminformatics 2019 |
| Leaving out rows whose number of ones differs too much | Swamidass and Baldi, J. Chem. Inf. Model. 2007 |
| **Folding a row by exclusive or, and rejecting a pair if the short rows differ too much** | Baldi, Hirschberg and Nasr, [*Speeding up chemical database searches using a proximity filter based on the logical exclusive OR*](https://ics.uci.edu/~dhirschb/pubs/ci800076s.pdf), J. Chem. Inf. Model. 2008. Their inequality 6 is the reason why this loses no pair. They fold to 128 bits and search with queries |
| Tables of rows that agree in several smallest places of random orders | MinHash, Broder 1997, and locality-sensitive hashing, Indyk and Motwani 1998 |
| Putting each row in only some of the tables, chosen by the row itself | Locality-sensitive filtering, such as Christiani and Pagh, [*Set similarity search beyond MinHash*](https://arxiv.org/abs/1612.07710), STOC 2017 |
| Repeating earthquakes from binary fingerprints of recordings | FAST: Yoon et al. 2015, Rong et al. 2018 |
| Exact search for repeats in more than a year of continuous recordings, without a template | SCAMP: Zimmerman et al., [*Matrix Profile XIV*](https://www.cs.ucr.edu/~eamonn/SCAMP-camera-ready-final1.pdf), SoCC 2019: 1.59 years at 20 Hz on 40 GPUs for about 480 dollars. It finds the nearest neighbour of each moment, not all pairs above a similarity |

fastscan folds to 512 bits, rotates the four parts before it adds them because set bits come in clumps, and splits the
result into two halves of which the first alone rejects most pairs. The first half is compared with a limit that allows
for chance, so unlike the whole fold it can lose a pair. In `pairs`, for recordings, both limits are measured
estimates.

## Perhaps new

**The rule by which a table takes a row**: the ranks of the row in the five lanes of the table must sum to less than 31.
The bucket is then known to hold only rows with small ranks. We know of no earlier use of this rule, after a short
search and not a thorough one. It belongs to the family of locality-sensitive filters above, so what may be new is the
rule and how cheap it is to test 64 rows at once, not the idea of taking only some rows. If you know an earlier use,
please open an issue.

## Exact self-join at Jaccard 0.8

The [research build](../bench/exact80/README.md) uses disjoint windows of sorted set bits.
Choosing inexpensive disjoint probes has precedents in [pivotal prefix filtering](https://dbgroup.cs.tsinghua.edu.cn/ligl/papers/sigmod2014-pivotal.pdf).
[Partition joins](https://www.vldb.org/pvldb/vol9/p360-deng.pdf) also guarantee a shared part.
[Length-ordered posting lists](https://www.vldb.org/pvldb/vol9/p636-mann.pdf) are established practice.

Here the target indexes every needed window. The query chooses disjoint windows by estimated posting cost.
One stable row order survives parallel emission and radix scatter, removing the need to sort individual lists.
The measured gain is for this combination in Fastscan. We make no claim to have invented length filtering.

## Limits of the released rank filter

- **There is no proof of recall.** The number of tables is a constant over the fifth power of the similarity, and the
  constants (`TABLES`, `FIRST`, `SPREAD`, `SEED_SLACK` and others) were chosen by measurement. The recall in
  [Benchmarks](benchmarks.md) holds for data like that measured, and has to be measured again for other data.
  `vast` is the exception in part: its number of tables follows from the recall that is asked for.
- **There is no analysis of the rule above**: how many rows it takes and how many pairs it loses as a function of the
  number of ones and of the similarity.
- **`alike` is quadratic.** It compares a constant part of all pairs, [as measured](benchmarks.md#which-part-of-all-pairs-is-compared).
