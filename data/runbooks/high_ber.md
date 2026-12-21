# Runbook: Pre-FEC BER degradation (synthetic)

Symptom: pre-FEC bit error rate rising toward the FEC threshold; post-FEC errors at zero for now.

Steps:
1. Check OSNR on the channel. Low OSNR usually comes from amplifier noise or excess span loss.
2. Check chromatic dispersion and PMD readings against the transceiver's tolerance.
3. Look for recent changes: new channels added to the same fiber can cause nonlinear effects.
4. If OSNR is fine and errors persist, swap to a spare wavelength if available and test the transceiver.
Post-FEC errors mean customer traffic is affected: open a priority incident immediately.
