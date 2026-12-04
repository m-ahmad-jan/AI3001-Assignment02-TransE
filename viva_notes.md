# Viva notes — AI3001 A2, 23P-3007 (pack 8bc170765f)

The viva is 5 minutes on your own laptop: (1) a question on one of your numbers, (2) a question on a line of code,
(3) one small live change where you predict the result before running it.

---

## Part A — Concepts in plain English

**Knowledge graph.** Facts stored as triples (head, relation, tail), e.g. (Ali, parentOf, Sara). Real graphs are
incomplete; link prediction tries to rank the missing facts.

**Entities / relations.** Entities are the things (132 people and places). Relations are the 6 link types.

**TransE.** Every entity and relation is a vector. A triple is plausible when **h + r ≈ t**: the relation is an
arrow that moves the head onto the tail.

**Entity / relation embeddings.** The learned vectors (50 numbers each). Entities live in matrix `E` (132 × 50),
relations in `R` (6 × 50).

**L1 distance.** d(h,r,t) = sum of |h + r − t| over all coordinates. Lower = more plausible. 0 = perfect.

**Negative sampling.** The graph only has true triples. To learn what is false, we corrupt a true triple by
swapping its head or tail (50/50) for a random entity.

**Margin loss.** loss = max(0, γ + d_true − d_fake). The true triple must be closer than the fake by at least γ.
If it already is, loss = 0 and we skip it.

**SGD.** Stochastic gradient descent: take a small batch (64 triples), compute how each vector should move, move it a
little (learning rate η), repeat.

**Update rule (Part 1b).** g = sign(h + r − t), g′ = sign(h′ + r − t′).
h ← h − η g, t ← t + η g (pull true pair together); h′ ← h′ + η g′, t′ ← t′ − η g′ (push fake apart);
r ← r − η(g − g′).

**Normalisation.** After every batch, every entity vector is scaled back to length 1. Otherwise the model could
"cheat" by making vectors huge or tiny. Relations are NOT renormalised (handout rule).

**Filtered ranking.** For query (h, r, ?), score all entities. Remove every *other* correct answer (from train ∪ test)
so the model isn't punished for ranking another true answer above the test one. Rank = 1 + #strictly better
+ 0.5 × #ties.

**MR** = average rank (lower better, one bad rank hurts it a lot).
**MRR** = average of 1/rank (higher better, max 1).
**Hits@1 / Hits@3** = fraction of queries where the answer is ranked 1st / in the top 3.

**One-to-many / many-to-one.** hasResident: one place → ~15.5 residents (1-to-N). livesIn: many people → one place
(N-to-1). Exact translation would force all those residents onto one point.

**Symmetric relation.** spouseOf: a + r = b and b + r = a ⇒ 2r = 0 ⇒ r ≈ 0 ⇒ a ≈ b. TransE cannot do this well.

**Data leakage.** A test triple whose answer is already implied by training data (e.g. test has (A, childOf, B) and
train has (B, parentOf, A)). The model gets "easy" marks without learning anything general.

**Rule baseline.** No learning. A candidate scores 1 if a rule derives it from train, else 0. Shows how much of the
test set is trivially answerable.

**Clean test set.** Test triples that no rule can derive. Measures real generalisation.

**Hyperparameter tuning.** Trying different learning rates / margins. Shows how sensitive the result is to settings.

---

## Part B — Your numbers (know these)

| Thing | Value |
|---|---|
| Train / test / entities / relations | 548 / 136 / 132 / 6 |
| Queries evaluated | 272 (2 per test triple) |
| Derivable test triples | 115 / 136 = **84.6%** |
| Clean test triples | **21** |
| TransE full MRR / H@1 / H@3 / MR | 0.727 / 0.585 / 0.853 / 3.84 |
| TransE clean MRR / H@1 / H@3 | 0.544 / 0.357 / 0.690 |
| Rule full MRR / H@1 / H@3 | 0.848 / 0.846 / 0.846 |
| Rule clean MRR | 0.016 |
| Worst relation | spouseOf 0.410 |
| Best relation | grandparentOf 0.940 |
| Tuning (0.05,2) / (0.01,1) / (0.01,2) | 0.197 / 0.559 / 0.727, gap 0.530 |
| Seeds 0–4, default config | 0.714 – 0.774 |
| Avg distance true vs random fake (trained) | 6.31 vs 10.22 |

**Why rule clean MRR is 0.016:** on the clean set the true answer is never derivable, so it scores 0 and ties with
almost every other entity → rank ≈ half of 132 → 1/rank ≈ 0.016.

**Why lr 0.05 fails:** loss stays around 430 (vs ~50). Relation vectors grow to length 3–4 while entities are held at
length 1, so h + r lands far from every entity. The step is too big for unit vectors with coordinates ~0.14.

**Why livesIn/hasResident are low:** the failing direction is always the "many" side: (?, livesIn, place) 0.458 and
(place, hasResident, ?) 0.376, vs 0.73–0.75 for the "one" side.

**predictions.md (your checkpoint answers):** spouseOf lowest — right (0.410). About 80% derivable — close (84.6%). Full MRR 0.35–0.55 — wrong (0.727); lower on clean — right (0.544). Why 3 was too low: you underestimated how much the leaked inverse triples help TransE (it scores 0.9+ on parentOf/childOf/grandparentOf).

---

## Part C — Every function in transe.py

**`load_pack(pack_dir)`** (provided) — In: folder path. Out: train list, test list, entity list, pack id. Reads the
TSV files into (h, r, t) tuples.

**`summarise(ranks)`** (provided) — In: list of ranks. Out: dict with MRR, H1, H3, MR.

**`is_derivable(triple, train_set, train_by_hr)`** — In: one triple, the training set, and a dict (h, r) → tails.
Out: True/False. Checks (a) is the reversed triple with the inverse relation in train, (b) for grandparentOf, is
there an m with (h, parentOf, m) and (m, parentOf, t). Needed for leakage, the clean set and the rule baseline.
`train_by_hr` makes (b) fast: we only look at h's own children instead of all triples.

**`rule_baseline_ranks(test, train, ents, known=None)`** — In: test triples, train, entities, optional known set.
Out: one rank per query (tail query, then head query). Each candidate scores 1 if `is_derivable` says yes. Higher is
better here, so "strictly better" means score > target. `known` exists so the clean-set run still filters with the
full train ∪ test.

**`update_step(E, R, h, r, t, h_neg, t_neg, lr, margin)`** — In: the matrices and index arrays for a batch. Out: new
E, new R, batch loss. Computes all distances and signs from the OLD values, collects every change in `dE` / `dR`,
then adds them at once. `np.add.at` is used because the same entity can appear twice in a batch — normal `+=`
would only count it once.

**`train_model(train, ents, dim, epochs, lr, margin, seed)`** — In: data and settings. Out: dict with E, R, index
maps, loss history. Steps: map names to numbers → random init in [−b, b], b = 6/√50 → scale rows to length 1 → each
epoch: shuffle, batches of 64, corrupt head or tail, `update_step`, renormalise entities.

**`filtered_ranks(model, queries, known, ents)`** — In: trained model, test triples, known triples. Out: one rank per
query (tail then head). Builds known_tails[(h, r)] and known_heads[(r, t)], scores all 132 entities with L1
distance in one numpy line, removes other known answers, applies the average-tie rank formula.

**`main()`** (provided) — Parses `--pack --seed --out`, builds the clean set, trains once, evaluates per relation,
full and clean, writes results.json.

---

## Part D — Likely questions with answers

1. *Why compute all updates before applying them?* If you update h first and then use the new h to compute the
   next term, the gradients are wrong (the "bug that eats an hour"). All terms must come from the same snapshot.
2. *Why normalise entities?* Otherwise the model can shrink everything to reduce distances or blow up vectors;
   length 1 forces it to learn directions.
3. *Why filtered and not raw ranking?* A query can have several true answers; raw ranking punishes the model for
   ranking another true answer first.
4. *Why is spouseOf worst?* Symmetry forces r ≈ 0 and spouses onto one point.
5. *Why does the rule baseline beat TransE on the full set?* 84.6% of the test set is leaked; the rule answers those
   perfectly. On the clean set it gets 0.016.
6. *Is TransE good then?* On the clean set it still gets 0.544, so it learned something real, but the full-set
   number overstates it.
7. *What does 0.5 × ties do?* Gives the average position among tied candidates instead of the best or worst.
8. *Why 272 queries?* 136 test triples × (tail query + head query).
9. *Point at `np.add.at` — why not `dE[h] += ...`?* Repeated indices would only be added once.
10. *Point at `corrupt_head = rng.random(len(batch)) < 0.5`* — True for about half the triples; those get a random
    head, the rest a random tail.

---

## Part E — Live-change exercises (predict BEFORE running)

**1. Change the margin to 1** (`CONFIG = dict(dim=50, epochs=400, lr=0.01, margin=1.0)`).
Expect: MRR drops to about **0.56** (you measured 0.559 at seed 0). Reason: a smaller margin means fewer triples
have positive loss, so the model stops pushing fakes away earlier and separates true from false less.

**2. Change the learning rate to 0.05.**
Expect: MRR collapses to about **0.20**. Relation vectors grow too long, loss stays high.

**3. Remove spouseOf from training** (in `main()`, add `train = [x for x in train if x[1] != "spouseOf"]` after
`load_pack`). Expect: spouseOf MRR falls (measured 0.410 → **0.267**) because its relation vector is never trained. It does not
fall to random: spouses still sit near each other because they share children and places, so h + (untrained r)
still lands in the right family. n_clean_test rises 21 → **37** (spouseOf test triples are no longer derivable),
and the rule baseline full MRR drops 0.848 → 0.732. Full TransE MRR drops only slightly (0.727 → 0.701).
Other relations DO shift (measured: parentOf 0.905 → 0.729, livesIn 0.595 → 0.792): removing 66 triples changes
how the whole space is arranged. Honest answer if asked why exactly: "the embedding is shared, so every relation
affects every other; I can't predict the exact direction for each one."

**4. Change the seed** (`--seed 1`). Expect MRR around 0.77 (measured 0.774): small changes only, showing seed noise
is ~0.06 while tuning is ~0.5.

Run with: `python 23P-3007\transe.py --pack . --seed 0 --out tmp.json` (write to tmp.json so results.json stays
untouched), then undo the change.
