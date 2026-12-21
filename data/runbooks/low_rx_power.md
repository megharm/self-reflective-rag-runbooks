# Runbook: Low received optical power on a line port (synthetic)

Symptom: alarm "Rx power low" or "Loss of signal warning" on a line-side port; Rx power below the
receiver's minimum sensitivity, or trending down over days.

Steps:
1. Compare current Rx power with the 7-day history. A sudden drop suggests a fiber or connector event;
   a slow decline suggests a dirty connector, aging amplifier or bend.
2. Check the far-end transmitter's Tx power. If Tx is also low, troubleshoot the far-end transceiver first.
3. Check span loss against the design value. Loss more than 3 dB above design points to the fiber plant.
4. Inspect and clean connectors on both ends with a fiber scope before replacing any optics.
5. If loss is still high, request an OTDR trace to locate the event distance.
Escalate to the fiber plant team when the OTDR shows a break or high-loss event on the span.
