# Checks to add with the implementation

Prioritize split isolation, timestamp conversion, interval scoring with
multiple references, and invalid-output handling. Add comparator cases
for match, mismatch, and missing evidence. Include a guide-swap
regression test that keeps the video observation fixed.

Use small synthetic fixtures so core correctness checks can run without a GPU.
