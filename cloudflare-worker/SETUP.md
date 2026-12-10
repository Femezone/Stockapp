# StockApp Alerts — Cloudflare Worker setup (free, no card)

Yeh worker laptop band hone par bhi **Shock (crash/surge) + NewsNow + Pre-Market**
alerts bhejta hai — har 5 minute, Mon–Fri 08:30–15:30 IST.

**Important:** Worker sirf naye subdomain `stockalerts.femezone.com` par chalega.
Aapki asal site `www.femezone.com` (store) par **koi asar nahi padega** — route
sirf usi subdomain ko pakdega, baaki traffic pehle jaisa origin par jayega.

## Files

| File | Kaam |
|---|---|
| `src/index.js` | Cron handler + status page + KV state |
| `src/news.js` | Yahoo index snapshots + shock check |
| `src/gnews.js` | Google News RSS fetch + breaking scan |
| `src/classifier.js` + `src/topics.js` | News topic/sentiment classifier (Python se port) |
| `src/alerts.js` + `src/dispatch.js` | Alert formatting + Telegram/WhatsApp send |

## Setup — sirf 5 steps (lagbhag 10 minute)

### Step 1: Worker banao (dashboard)
1. Cloudflare dashboard → **Workers & Pages** → **Create application**
2. **Start with Hello World!** par click karo
3. Name likho: `stock-alerts` → **Deploy**

### Step 2: KV namespace banao (state ke liye)
1. Dashboard me left menu → **Storage & Databases** (purane dashboard me: Workers & Pages ke upar) → **KV** → **Create a namespace**
2. Naam: `stockapp-alerts` → **Add**
3. Namespace ki **ID copy karo** (32-char hex string)

### Step 3: Code deploy karo (apne laptop se)
Is folder me pehle KV id daalo `wrangler.toml` me (`REPLACE_WITH_KV_NAMESPACE_ID` ki jagah),
phir terminal me:

```powershell
cd C:\Users\HP\Stockapp-split\cloudflare-worker
npx wrangler login        # ek baar browser me Cloudflare login hoga
npx wrangler deploy
```

### Step 4: Secrets daalo (dashboard)
Worker page → **Settings** → **Variables & Secrets** → **Add**:

| Secret | Value |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Aapka Telegram bot token (BotFather wala) |
| `TELEGRAM_CHAT_ID` | Aapka chat ID |

WhatsApp bhi chahiye to ye bhi daalo (jo use karte ho usi provider ke):
- Twilio: `WHATSAPP_TO`, `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_WHATSAPP_FROM`
- Meta: `WHATSAPP_TO`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_PROVIDER=Meta Cloud`

### Step 5: Subdomain route lagao (site ko touch kiye bina)
1. Worker page → **Settings** → **Domains & Routes** → **Add route**
2. Route: `stockalerts.femezone.com/*`
3. Zone: `femezone.com` select karo → **Save**

> ⚠️ Galti se `femezone.com/*` ya `www.femezone.com/*` mat lagana — sirf
> `stockalerts.femezone.com/*` lagana hai. Aisi galti se store ruk sakti hai.

### Verify karo
- Browser me kholo: `https://stockalerts.femezone.com/health` → `{"ok":true,...}` aana chahiye
- Phir kholo: `https://stockalerts.femezone.com/` → status page dikhega (last check time)
- `https://www.femezone.com/` khol ke dekho — store pehle jaisa chal raha hoga ✅

## Kaunsa alert kab jata hai

| Alert | Trigger | Cooldown |
|---|---|---|
| 🔴 CRASH | Koi index din me ≤ −1.2% | 30 min |
| 🟢 SURGE | Koi index din me ≥ +1.2% | 30 min |
| 📰 NewsNow | Nayi badi headline (Fed/crude/war/trade/RBI/policy/orders/threats) | 30 min per topic, ek hi headline ek baar |
| 🌅 Pre-Market | 08:30–09:15 IST, din me ek baar | — |

Cron schedule UTC me hai (`*/5 3-10 * * 1-5`) = IST 08:30–15:30, Mon–Fri.
Har run par worker Yahoo se 3 indices + Google News scan karta hai, aur sirf
trigger hone par hi Telegram/WhatsApp par bhejta hai.

## Limits (free plan)
- Requests: 100,000/day inbound (aapka use ~300/day) — koi problem nahi
- CPU: 10 ms/invocation — network wait count nahi hota, isliye RSS/Yahoo calls fit hote hain
- KV: free tier me 1,000 writes/day — aapka use ~100/day

## Troubleshooting
- **Status page khaali dikhe:** cron abhi propagate hua hai (15 min tak lag sakta hai). `stockalerts.femezone.com/__run` kholo to turant ek cycle chalega.
- **Telegram nahi aaya:** Secrets sahi daale? Token me spaces to nahi? Code me `TELEGRAM_BOT_TOKEN` naam exact rakho.
- **Logs:** Worker page → **Observability** → Logs me har cycle ki detail dikhegi.
