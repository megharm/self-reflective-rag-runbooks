# Runbook: Optical amplifier gain or pump alarm (synthetic)

Symptom: amplifier alarm for gain out of range, pump laser bias high, or amplifier input loss.

Steps:
1. If the amplifier reports input loss, the problem is upstream: follow the low Rx power runbook for the previous span.
2. Pump bias high with falling output power indicates pump aging; schedule a card replacement.
3. Gain out of range after channel adds or deletes may be transient; wait for gain control to settle (a few minutes) before acting.
4. Never pull an amplifier card carrying live traffic without a maintenance window and traffic protection in place.
