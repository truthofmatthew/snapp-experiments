# Customer phone number exposed to any online biker before order acceptance (Snappbox)

**Reporter:** Matthew Truth
**Date:** 2026-12-14
**Asset:** Snappbox biker dispatch. MQTT broker `ssl://emqx.snapp-box.com:1882` (in scope via `*.snapp-box.com`, not on the excluded list). The broker URL and credentials come from the in-scope biker API `https://api.snapp.site/v1/biker/config`.
**Class:** Data leakage (sensitive customer data disclosed before authorization)
**Severity (self-assessed):** High

## Summary
When a biker goes online, Snappbox sends dispatch offers over MQTT (topic `biker_update/{bikerId}`) before the biker accepts anything. Each offer already contains the customer's phone number (`contactPhoneNumber`). Since an offer arrives just for being online, a biker can stay online, collect the phone numbers of nearby customers, and never accept a single order.

The pickup and drop-off location in the offer is fine, because a biker needs it to decide whether to take the delivery. The phone number is the problem: a biker has no reason to hold a customer's contact number until they have accepted the order.

## What is exposed before acceptance
- The customer's `contactPhoneNumber`, on both the pickup and drop terminals.
- Order metadata: payment type (`dfpt`), fare (`bdf`), `orderId`, customer id (`cId`), tracking id (`li`).
- `drm` is an encrypted token and was not readable.

## How it works
The broker URL and credentials come from `GET https://api.snapp.site/v1/biker/config`, under `remote_config.mqttMessagingConfig`:
- `brokerUrl`: `ssl://emqx.snapp-box.com:1882`
- `username`: the biker id
- `password`: an HS512 JWT whose `sub` is the biker id
- `topics`: `["biker_update/{bikerId}"]`

Offers arrive as an `IncomingDataMessageDto`. The `data` field is Base64, then GZIP, then JSON. Decoding it gives the offer object, which includes `contactPhoneNumber`.

## Steps to reproduce (own account, no customer data kept)
1. Log in to the Snappbox biker app with your own account.
2. Read the MQTT config from `GET /v1/biker/config` on `api.snapp.site` (broker URL, username, password, topic).
3. Set the account online. Do not accept any offer.
4. Subscribe to `biker_update/{yourBikerId}`.
5. On an incoming message, decode `data`: base64 decode, gunzip, parse JSON.
6. The decoded offer already contains the customer's `contactPhoneNumber`, with no acceptance.

I saw this with my own online account. I did not store, copy, or forward any real customer number, and the example in this report is redacted (`+9893XXXXXXX`). I stopped once I confirmed the field was present.

## Impact
Any biker who goes online receives the phone number of every nearby customer, with no commitment. Someone can go online across an area, collect numbers, and never accept, leaving no order history behind. Those numbers feed spam, fraud, and targeted scams against your customers, and the more area and time a biker covers, the more they collect.

## Suggested fix
- Leave `contactPhoneNumber` out of the pre-acceptance offer. Send only what a biker needs to decide: location, fare, payment type.
- Reveal the number after the biker accepts the order.
- Use the existing number-masking instead of the raw number even after acceptance.
- Watch for bikers who receive many offers and accept none.

## Notes
Found with my own account and my own online toggle. Nothing in production was changed and no real customer data was kept. The asset is the biker dispatch path: the MQTT broker `emqx.snapp-box.com` (in scope via `*.snapp-box.com`, not excluded), configured through the in-scope `api.snapp.site`. If you scope the broker differently, let me know.
