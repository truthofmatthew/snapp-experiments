# Exported activity can show a fake Snapp dialog over the screen (Snappbox Biker Android app)

**Reporter:** Matthew Truth
**Date:** 2026-12-14
**Asset:** Snappbox Biker Android app, package `com.snappbox.bikerapp`.
**Class:** Exported component / UI spoofing
**Severity (self-assessed):** Low to Medium (CVSS:3.1 AV:L/AC:L/PR:N/UI:R/S:U/C:N/I:L/A:N)

Scope note up front: I know clickjacking and social engineering are out of scope. I'm reporting this as an exported-component issue, not as social engineering, and leaving the severity to you. I'd rather send it than sit on it.

## Summary
`com.snappbox.biker.OrderStatusChangeActivity` is exported (`android:exported="true"`) with no permission or caller check. It shows a translucent, Snapp-branded order dialog whose title comes straight from an Intent extra. Any app on the biker's phone, with no permissions, can launch it and put an official-looking Snapp dialog, with attacker-chosen text and an "Open app" button, over whatever is on screen.

## Affected component
Manifest:
```xml
<activity android:name="com.snappbox.biker.OrderStatusChangeActivity"
          android:exported="true"
          android:theme="@android:style/Theme.Translucent.NoTitleBar"
          android:noHistory="true"
          android:excludeFromRecents="true"
          android:launchMode="singleTask"/>
```
Decompiled code: the activity takes its content from the caller's extras, with no check on the caller.
```
orderId     = getIntent().getStringExtra("orderId")
changeType  = getIntent().getStringExtra("changeType")
title       = getIntent().getStringExtra("title")        // shown as-is in the dialog
description = getIntent().getStringExtra("description")
```

## Steps to reproduce
From any app on a device with the biker app installed (shown with `adb`, but any app can call `startActivity`):
```bash
adb shell am start -W \
  -n com.snappbox.bikerapp/com.snappbox.biker.OrderStatusChangeActivity \
  --es orderId TESTIDOR123 \
  --es changeType delivery \
  --es title "SPOOFED by external app" \
  --es description "Attacker-controlled content"
```
A Snapp-branded dialog appears over the current screen (I reproduced it over the Android launcher, with the biker app not running). The title shows the attacker's string and the dialog has an "Open app" button. A screenshot is available on request.

## Impact
An app on the phone, such as a trojanized utility the driver installed, can pop an official-looking Snapp dialog at any time with any title and a prominent button, for example a fake "Your account needs re-verification. Open app." Since the activity is translucent, `noHistory`, and `excludeFromRecents`, it looks like a system prompt and leaves nothing in recents.

## Notes
- It needs a malicious app already on the device.
- The dialog body is a fixed, server-defined string keyed off `changeType`; the attacker-controlled field is the title. `orderId` is also attacker-controlled and feeds an internal deeplink (`snapp-box-driver://offer/scheduled/<orderId>`), which may be worth a separate look for server-side object authorization.
- Tested on a Samsung Galaxy S24, own device, no real user data.

## Suggested fix
- Set `android:exported="false"` on `OrderStatusChangeActivity` (it is launched internally from notifications), or guard it with a signature-level permission.
- Do not render a caller-supplied title from an exported entry point. Build the text from trusted local state keyed by a validated `orderId` that belongs to the signed-in session.
