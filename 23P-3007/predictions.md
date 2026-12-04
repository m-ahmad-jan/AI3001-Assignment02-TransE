# Predictions -- fill in BEFORE you run any experiment (23P-3007)
Submitted at the checkpoint. Do not edit after submitting. One or two sentences of reasoning each.

1. Which of the six relations will have the LOWEST filtered MRR for TransE?  Why?

   **spouseOf.** It is symmetric, so TransE needs h + r ≈ t and t + r ≈ h, which forces r ≈ 0 and pulls spouses onto each other; then for a query (h, spouseOf, ?) the point h + r ≈ h, so the head entity itself (and other nearby family members) compete with the true spouse for the top ranks.

2. What fraction of your TEST triples (0-100%) can be derived from TRAIN by the inverse, symmetric and composition rules?

   **About 80%.** Almost every fact appears in two directions (spouseOf both ways, parentOf/childOf, livesIn/hasResident), and with roughly 80% of triples in train (548 of 684) the partner of a test triple will usually be in train; grandparentOf needs two parentOf edges in train, so it is derivable a little less often.

3. Your guess for TransE's overall filtered MRR on the FULL test set (a range is fine), and whether it will be higher, lower or the same on the CLEAN test set:

   **Full test MRR ≈ 0.35 – 0.55.** It will be **lower on the CLEAN test set**, because the derivable triples are the easy ones (the model has effectively seen their reverse in training); without them the model has to generalise from structure alone.
