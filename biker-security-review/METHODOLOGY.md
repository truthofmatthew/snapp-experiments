<div dir="rtl">

# روش کار و یادداشت‌های فنی

شرحِ نحوه‌ی انجامِ بررسیِ اپلیکیشنِ راننده‌ی اسنپ‌باکس، برای خواننده‌ی فنی. همه‌ی اعتبارها و مسیرها **پاک‌سازی‌شده** هستند؛ هیچ توکن یا داده‌ی واقعی اینجا نیست.

## ۱. تحلیل ایستا (Static)
- APK از روی دستگاه گرفته شد (`adb shell pm path com.snappbox.bikerapp` → split APKها). نسخه `5.20.0`، `versionCode 210052000`، `minSdk 21`، `targetSdk 34`.
- دیکامپایل با JADX. نکاتِ کلیدیِ مانیفست: `allowBackup="false"`، وجودِ `networkSecurityConfig` (در نسخه‌ی release، CAی کاربر پذیرفته نمی‌شود)، دو اکتیویتیِ `exported="true"` بدون permission (`SupportActivity`، `OrderStatusChangeActivity`).
- لایه‌ی شبکه: Retrofit روی OkHttp. هم OkHttp و هم کدِ اپ obfuscate (R8) شده‌اند. زنجیره‌ی interceptorِ کلاینتِ راننده:
  `calculateClientTimeOffset → addUserIdentity → addCredentials → refreshCredentials → preventExpiredCredentials → addClientInfo → [chucker, httpLogging, curl, analytics]`.
- ساختِ هدرِ احراز هویت، از کلاس‌های interceptorِ غیرِobfuscate بازیابی شد:
  - `AddCredentialsInterceptor`: هدرِ `Authorization: <raw accessToken>` (بدونِ پیشوندِ `Bearer`).
  - `AddUserIdentityInterceptor`: هدرِ `biker-identity: <userIdentity JWT>`.
  - `addClientInfo`: هدرهای `platform: android`، `osVersion`، `osRelease`، `clientType: bikerapp`، `appSource: snappbox`، `appVersionCode`، `appVersion`، `device`، `timestamp`.
  - در کل `com/snappbox/http` هیچ امضای درخواست/HMAC دیده نشد؛ پس replayِ درست‌هدر در اصول ممکن است.

## ۲. چرا امولاتورِ روت‌شده لازم بود
دستگاه واقعی، یک نسخه‌ی release، غیرِروت و با `allowBackup="false"` است، پس توکنِ سشن از روی آن قابل خواندن نیست. یک امولاتورِ روت‌شده‌ی اندروید (ایمیجِ Google **APIs**، نه Play Store، تا `adb root` کار کند) برای خواندنِ توکن از حافظه‌ی اپ و اجرای Frida استفاده شد.

راه‌اندازی:
- امولاتور + ایمیجِ سیستم از یک میرورِ فیلترنشده (شبکه‌ی این دستگاه `dl.google.com/android/repository/*` را می‌بندد)؛ باینریِ امولاتورِ نیتیوِ Apple Silicon (`emulator-darwin_aarch64`) لازم است (نسخه‌ی Intel نمی‌تواند مهمانِ arm64 را شتاب دهد).
- AVD دستی ساخته شد (فایل `config.ini` دستی) تا بررسیِ ثبتِ پکیجِ `avdmanager` روی ایمیجِ دستی‌استخراج‌شده دور زده شود.
- بوت با `-gpu swiftshader_indirect` (حالتِ host-GPU فریم‌بافرِ سیاه می‌داد).
- `frida-server` (هم‌نسخه با کلاینت، android-arm64) در `/data/local/tmp` قرار گرفت و با روت اجرا شد.
- اپ روی امولاتور بدونِ فعال‌شدنِ تشخیصِ روت/امولاتور اجرا شد؛ ورود با حسابِ شخصیِ پژوهشگر موفق بود.

## ۳. استخراجِ توکن
- اعتبارها در یک proto از Jetpack **DataStore** هستند: `/data/data/com.snappbox.bikerapp/files/datastore/snappbox_preferences.preferences_pb`، ذیلِ کلیدِ `user_account` (آنجا plaintext؛ در SharedPreferences نیست).
- فیلدها: `accessToken` (JWTِ EdDSA، `aud: biker-client`، عمرِ حدود ۳۸ دقیقه)، `refreshToken`، `snappCabToken` (ES256)، `userIdentity` (JWTِ RS256 با claimهای رمزشده).
- `remote_config` در همان proto، `baseUrl: https://api.snapp.site/` و کانفیگِ MQTTِ یافته‌ی ۱ را داد.

## ۴. replayِ API — مسئله‌ی باز
replayِ دستی به `api.snapp.site` با توکنِ تازه و کاملِ هدرهای بازسازی‌شده، روی `/v1/biker/config` پاسخِ **401** داد، در حالی که اپِ زنده بی‌مشکل احراز هویت می‌کند. هدرِ دقیقی که gateway بررسی می‌کند مشخص نشد. تلاش برای گرفتنِ درخواستِ واقعیِ اپ، همه به‌خاطرِ **تغییراتِ APIِ Frida 17** شکست خورد:
- حذفِ پلِ Java از اسکریپت‌های پیش‌فرض (`Java is not defined`)؛ فقط CLIِ `frida` آن را همراه دارد.
- تغییرِ `Module.findExportByName` و توابعِ کمکیِ exportِ نیتیو، که هوکِ نیتیوِ `SSL_write` و هوکِ `getaddrinfo` را شکست.
- نام‌های کلاس/متدِ JADX (`C14677a`، `de.C19329d`، `m54858f`) نام‌های **runtime** نیستند، پس هوک‌های Java روی OkHttp resolve نشدند.
- پایشِ اتصال (`ss`) و هوکِ DNS در بازه‌ی زمانی چیزی نگرفتند (اتصال‌ها reuse / resolve پیش از attach).

**نتیجه:** هاستِ داخلِ دامنه برای اندپوینتِ تاریخچه‌ی سفارش (یافته‌ی ۴) مستقلاً تأیید نشد. کانفیگِ زنده `api.snapp.site` (داخلِ دامنه) را می‌گوید؛ یک کپچرِ قبلی روی `api.snapp-box.ir` (خارج از دامنه) بود. برای داوریِ اسنپ باقی ماند.

## ۵. ابزارها
`adb`، JADX، امولاتورِ اندروید + ایمیجِ Google APIs arm64، `frida`/`frida-server` نسخه ۱۷، پایتون `urllib` (replayِ دستی و کم‌نرخ)، `rsvg-convert`/`qlmanage` (رندرِ اینفوگرافیک). اسکنرها (nuclei/ffuf/amass/sqlmap/nmap) نصب بودند اما روی زیرساختِ اسنپ **اجرا نشدند** (برنامه ممنوعشان کرده).

## ۶. محدودیت‌ها / تأییدنشده‌ها
- دامنه/هاستِ یافته‌ی ۴ (بالا).
- IDOR روی شناسه‌ها/`customerRefId` یک **سرنخِ تأییدنشده** است؛ تستِ تمیز نیازمندِ حسابِ دومِ متعلق به پژوهشگر است.
- یافته‌های ۲ و ۳ بردارِ محلی دارند؛ PoC پویای مخربِ یافته‌ی ۲ سشنِ ذخیره‌شده را بازنویسی می‌کند و به‌صورت ایستا تأیید شد.

</div>
