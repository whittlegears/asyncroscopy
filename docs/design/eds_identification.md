# EDS identification: firm or tentative (design, not built)

Status: design only. view_data still names candidate lines as it did at 3f6649e6. This file records what a rule
must do before it may call an element "identified" or "tentative", and why the first two attempts were withdrawn.

## The question

A peak above the decision threshold (`PEAK_SIGMA`, Currie's critical level L_C; not his detection limit
L_D = 2.71 + 4.65 sqrt(B) for a paired blank) is real. Whether the element named for it is present is another
question. Newbury (Microsc. Microanal. 11 (2005) 545; Scanning 31 (2009) 91) and Goldstein et al. (Scanning Electron
Microscopy and X-ray Microanalysis, 4th ed., 2018) answer it with the element's other lines and with the overlaps
the detector cannot resolve.

## Withdrawn attempts

1. e25bf480: tentative when net counts < Currie's determination limit L_Q. L_Q is a limit for a 10 % quantitative
   measurement, not for an identification: a 40-count peak on B of about 1 is certainly real and can be named, and a
   strong peak on an overlap is not firm.
2. b787761f: confirm by a family line above L_C in a +-FWHM/2 window, overlap within +-2 sigma of the centroid.
   The review measured these failures:
   - E1. The window at a confirming line counts the tail of a found peak. A lone Au L-alpha, Si with no K-beta in the
     data, and Tb on Cu K-alpha were all "confirmed". `got` was never compared with `expected`. K-alpha1/2 and
     L-alpha1/2 were not merged (lines were merged within FWHM/2; it must be about 1 FWHM). Several lines were tested
     one after another, so noise confirmed an element in 59 of 200 noise trials.
   - E2. The golden output certified Tb at 6310 eV. That peak is the Si escape peak of Cu K-alpha (8050 - 1740 eV).
     `_artefact` missed it because the Poisson z-score saturates near 34.5 (see below), so the 8050 eV peak was not
     sorted before the escape peak.
   - E3. A strong line that should be there and is missing must count against the element, not only fail to confirm it.
   - E4. A +-10 eV overlap test is wrong. Two lines overlap when they are within the detector's resolution, about
     1 FWHM, and the test must be symmetric (each element is ambiguous with the other).
   - E5. An element with one line in range (C K, N K, O K) cannot be cross-checked. It needs its own status,
     "single line, not cross-checked", not "tentative".
   - E6. Expected line ratios must include the detector efficiency (window absorption, Si dead layer), which differs
     much between K-alpha and K-beta below about 2 keV.
   - E7. `EDS_FWHM_MN_KA_EV`, the calibration error and the overlap width must come from the dataset or the detector
     configuration, not constants in code.

## Rule for a later change

1. Fit the found peaks (Gaussian at the detector width, on a fitted background) or subtract them before any
   confirming line is measured, so a window never counts another peak's tail.
2. Merge the lines of one family within about 1 FWHM (K-alpha1/2, L-alpha1/2, K-beta1/3) into one expected peak.
3. For each candidate element, predict every other merged peak in range: expected counts = observed counts x the
   ratio of relative intensities x the detector efficiency ratio (E6).
4. Compare `got` with `expected` within a tolerance from counting statistics (sqrt of the expected counts plus the
   background), and use one combined test for the element, not one test per line, so noise cannot pass it by
   chance (E1: 59/200).
   - got agrees with expected and expected is above L_C: identified.
   - expected is above L_D and got is far below it: argues against the element (E3).
   - expected is below L_C for every other line: "not cross-checked at this exposure".
   - no other line in range: "single line, not cross-checked" (E5).
5. Overlap: any other element with a line within about 1 FWHM of the peak (from the detector's own resolution, E7)
   is ambiguous with it, both ways (E4).
6. Check escape and sum peaks against the strongest peaks by net counts, not by the saturated z-score (E2).

## The z-score saturation in views.py

`find_peaks` (asyncroscopy/data/views.py, the line with `norm.isf(max(poisson.sf(...), 1e-300))`) caps the tail
probability at 1e-300, so z stops near 37 / sqrt(spread), about 34.5 here. Every strong peak then has the same
significance, and the sort "most significant first" puts them in channel order. `_name_peaks` takes peaks strongest
first to find escape and sum peaks, so a 34.5-sigma escape peak can come before its parent (E2). Sort by net counts,
or use the log of the tail probability, which does not saturate.

## Tests a rule must pass

- The review's cases: lone Au L-alpha, Si without K-beta, Tb on Cu K-alpha, Tb at the Cu K-alpha Si escape: none firm.
- 200 noise-only spectra: no element firm more than the chosen false-positive rate.
- Cu with K-alpha and K-beta at their ratio: firm. Cu with K-alpha and no K-beta at 10^4 counts: against.
- C K alone: "single line, not cross-checked".
