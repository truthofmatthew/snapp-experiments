# Biker order-history API returns past customers' PII the app never shows (Snappbox)

**Reporter:** Matthew Truth
**Date:** 2026-12-21
**Class:** Data leakage / excessive data exposure (broken data minimization on an authenticated endpoint)
**Severity (self-assessed):** High

> **SCOPE NOTE — read first.** This was observed at runtime on `api.snapp-box.ir`, which is **not** in the published scope (the in-scope hosts are `*.snapp-box.com`, `*.snapp.site`, `*.snapp.ir`, etc., not `snapp-box.ir`). The in-scope gateway `api.snapp.site` returns `401` (not `404`) for biker paths like `/v1/biker/config`, which suggests it fronts the same API and likely serves this endpoint too. **Before treating this as in-scope, the same request must be confirmed against `api.snapp.site`.** If it only exists on `api.snapp-box.ir`, please treat this as a courtesy FYI about customer-data exposure rather than an in-scope submission.

## Summary
The biker order-history endpoint (response key `BIKER_ORDER_SUCCESS`, HTTP 200) returns the biker's last 20 completed orders in one JSON response. For every order it includes customer personal data that the driver UI never displays, with no field masking. Any biker, or anyone holding a biker token, can call this endpoint and harvest every past customer's name, phone number, exact home/work GPS, address, and payment type, and keep doing it indefinitely.

This is the direct answer to the earlier "an attacker would need access to the victim's phone" objection: here the server hands over the phone number and exact location of every customer the driver has served, with no victim interaction at all.

## What the response exposes (per order)
- `customerName` — the customer's full name.
- `customerPhonenumber` — the customer's phone (e.g. +9891xxxxx55). The UI shows no phone for completed orders.
- `customerRefId` — a persistent, sequential-looking customer id (samples all begin `1404…`, so likely enumerable).
- `payingPartyCustomerId`, `deliveryFarePaymentType` (`cod` / `prepaid`) — reveals which customers pay cash.
- `isAddressMasked`: `false` — addresses are explicitly not masked.
- Full fare breakdown (`bikerDeliveryFare`, `afterCommission`, `customerDeliveryFare`) and `voucherCode`.
- `terminals[]`, each with `id`, exact `latitude` / `longitude` (~10 decimals), full `address`, `contactName`, and `contactPhoneNumber`, plus timestamps.

## Steps to reproduce (own account; no customer data kept)
1. Log in to the biker app with your own account and obtain a biker token.
2. Call the order-history endpoint (the one that returns `BIKER_ORDER_SUCCESS`).
3. In the JSON, observe `customerPhonenumber`, `customerRefId`, and the exact `latitude`/`longitude` and `address` under `terminals[]`, for completed orders the UI shows no contact details for.

Captured from my own driver account by decrypting my own app's TLS (patched app + local capture). No production writes were made, no real customer data was retained, and sample values are redacted. Raw JSON with masked values is available on request.

## Impact
Any biker (or anyone with a biker token) can pull their full recent order history and read, for every customer they served, the customer's name, phone, exact home/work coordinates, address, and whether they pay cash. The data is handed over by the server with no field masking and no victim interaction. The sequential-looking `customerRefId` suggests enumeration may widen this further, and the `cod` flag lets an attacker single out cash-paying customers at a known address. This is systematic customer-PII exposure, not a one-off.

## Enumeration lead (not confirmed, flagged honestly)
The ids in the response look sequential, which makes the exposure worse if the order-detail endpoint lacks object-level authorization:
- Order ids are near-sequential. My own completed order was `SAMPLE-NNNNNN53`; the id one lower (`SAMPLE-NNNNNN52`) is therefore almost certainly a real adjacent order belonging to another customer. The id space looks walkable. (Real values redacted for public release.)
- `customerRefId` is also sequential over time: across roughly one hour of my own orders it moved steadily upward by a few hundred (predictable, not random). (Real values redacted for public release.)

I did **not** request any id I don't own, so I have not confirmed whether fetching another user's order id returns their data. Confirming that safely needs a controlled test using a second account that I own (place an order on my own account B, then try to read it with my own account A's token). If the order-detail endpoint is missing object-level authorization, these sequential ids would let an attacker enumerate and harvest other customers' PII at scale, which would raise this from High to Critical. Treating it as an unconfirmed lead until a clean, own-accounts test is run.

## Suggested fix
- Apply data minimization to the history response: do not return `customerPhonenumber` / `contactPhoneNumber`, `customerRefId`, or precise coordinates for completed orders. The client UI does not use them.
- Honor `isAddressMasked`, and mask addresses and coarse-grain location in history.
- If contact is ever needed post-delivery, route it through the existing number-masking rather than returning the raw number.
- Treat `customerRefId` as non-enumerable (opaque, non-sequential) if it must be returned at all.

## Notes
Observed with my own driver account from my own app's traffic; no real customer data retained, samples redacted. Distinct from the earlier pre-accept MQTT offer leak: this is the authenticated REST history endpoint returning more than the client needs. Asset host must be confirmed in-scope (`api.snapp.site`) before submission; as observed on `api.snapp-box.ir` it may be out of scope.

*Reported in good faith under Snapp's responsible-disclosure program. All customer example values are redacted.*
