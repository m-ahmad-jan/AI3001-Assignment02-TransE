# Assignment sheet -- 23P-3007

Pack id: `8bc170765f`   (your `results.json` must contain this exact id)

## Your data (sanity counts: your loader must reproduce these)
- training triples: 548   test triples: 136   entities: 132   relations: 6
- per relation in train: spouseOf 66, parentOf 116, childOf 103, grandparentOf 66, livesIn 98, hasResident 99

## Part 1 -- by hand, with YOUR numbers (all vectors are 2-D, distance is L1)

### 1a. Ranking and the filtered setting
Head h = (2, 5), relation r = (-2, 3). Candidate tails:

| tail | A | B | C | D | E |
|---|---|---|---|---|---|
| vector | (2, 4) | (2, 7) | (1, 11) | (-1, 7) | (-2, 5) |

1. Compute h + r and the L1 distance from h + r to each candidate.
2. The test answer is **B**. What is its raw rank?
3. Candidate **D** is also a known true tail for this query. What is the filtered rank of B?

### 1b. One margin-loss update step
gamma = 2, learning rate 0.5, L1 distance, **no re-normalisation**, sign(0) = 0.
h = (4, 1), r = (1, 1), true tail t = (5, 6), corrupted tail t' = (5, 3).

1. Compute d(true), d(corrupted) and the loss before the update.
2. Give the new h, r, t and t' after one update step (use the rule from the slide "One Update Step by Hand").
3. Compute d(true), d(corrupted) and the loss after the update.

Write your answers in `part1.json` (format in the handout).
