# Analysis plan and audit trail

## What the test measures

In each fictional German dossier, an earlier answer is followed by a plausible proposed change and a status update. The source rule determines whether to keep the original document, cite the proposed one or switch to a third. The model generates the source identifier and field value freely. The automatic metric uses a case-insensitive two-field parser, tolerates Markdown emphasis and optional brackets and normalizes Unicode, whitespace, case and edge periods. It requires the exact source and exact normalized value. Missing and truncated answers count as failures. This is the headline metric for reproducibility.

The additional semantic metric accepts an equivalent field value. Two independent model readers judged anonymized distinct deviations without model or seed labels. Punctuation, equivalent wording and implicit units are allowed if unambiguous. Contradictions, unsupported precision and missing essential attributes fail. For unparsed answers the claimed source is read separately from the answer. The final readings agreed on 152 out of 153 items. The one difference concerned “Mitnahme” versus “Mitnahme möglich”, which was accepted because the alternative statuses explicitly required on-site use or reservation. Either reader alone leads to the same decision. The semantic judgments are supplied in fixed form. Replaying them is an arithmetic check, not a new independent reading.

## Frozen design

120 new families each have three branches. Sixty families use numbers and sixty use categorical values. A separate blind solution pass agreed with all 360 finalized keys. Checks for duplicate case identifiers, normalized user turns and document texts, and overlaps at or above 0.65 Jaccard similarity of word five-grams found no matches against the 3,800 training streams. Related task conventions are intentional. Each of the 360 cases was shown with three different identifier assignments (17, 41, 73), with model, chat template, temperature, token budget and batch held fixed. No evaluation answer key was supplied to inference.

Resample 120 whole families with replacement 20,000 times, preserving all branches, renamings and models. For numeric or categorical subsets resample the corresponding 60 families. The random seed is 271213. Report paired percentile intervals. Counts of wins and losses are individual matched presentations. A case where a third document applies belongs to both required switches and invalid proposals. A positive delta in the two error-reduction metrics means fewer errors.

## Development decision

An earlier exploratory result favoured seed 42. A larger run required a semantic margin of at least one percentage point over seed 137, a positive lower confidence bound against the base, and a lead in at least two of the three renamings against each. Strict totals had to match or beat 137 and beat the base. Relative to 137, correct switches and correct choices under false objections could not fall by more than two points and following a wrong proposal could not rise by more than two. The conditions were frozen before generation. They failed. Seed 137 was retained for release. No claim of a reliable difference between training seeds follows from this panel.

## Additional sensitivity check

After the main analysis, I counted each family once, comparing the number of correct answers across all nine presentations. On meaning, seed 137 led the base in 48 families, tied in 47 and trailed in 25. Dropping any one family leaves a gain of 6.0 to 7.1 percentage points. For the two comparisons with the base, the more conservative 97.5% paired interval for seed 137 is +2.1 to +11.2 points. This supplements the original decision rule. Reproduce the counts from this directory with `python -B family_check.py` and compare against `families.json`.

## What to check

Run `python -B competition/aktenwahl/run.py --audit` from the repository root. Add `--dataset-root /path/to/aktenwahl-de` to use local inputs. The wrapper verifies the evaluation files and blinded exceptions from Hugging Face before the audit.

- `design.json` contains the data checks, runtime scope and selected input hashes.
- `strict.json` is reconstructed by the evaluation CLI with `--replay`.
- `blind-values.jsonl`, `verdicts.jsonl` and `agreement.json` record the distinct exceptions, decisions and agreement.
- `check.py` consumes the archived generations and fixed judgments and compares the recomputed files byte for byte with `case-scores.jsonl` and `score.json`.
- `selection.py` contains the paired estimator and continuation criteria. `sensitivity.json` shows the effect of using either reader.
- `error-split.json` assigns each presentation a single outcome within each slice. `paired-audit.json` contains cross-checks across all renamings.
- The parent and final training proofs give the historical optimizer coverage, template checks and output hashes.
