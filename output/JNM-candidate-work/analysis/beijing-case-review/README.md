# Participant 0025913 and Beijing validation

The primary analysis includes all 57 participants. After observing the large loss, this comparison checked existing graph similarity, inactive repeat parcels and validation errors. It repeats donor-only tuning after removing the participant from both validation and evaluation, and reselects settings in 10,000 participant-bootstrap samples. The sensitivity therefore differs from dropping a single score while preserving the original validation choices. It does not define an exclusion or screening rule.

From the base project directory, run:

    python output/JNM-candidate-work/analysis/beijing-case-review/case_review.py --project .

The full-cohort case, corresponding map-specific validation choices and reselected sensitivity results are in this directory. Hangzhou ages (20–30) are reported by the original investigators in Chen et al., 2015, doi:10.1371/journal.pone.0144963. The Hangzhou directory provides a separate calculation of graph density and fixed-penalty moments.
