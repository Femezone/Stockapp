// Telegram + WhatsApp dispatch — ported from alert_notifier.py send_* fns.

async function sendTelegram(token, chatId, text) {
  if (!token || !chatId) return { ok: false, channel: "Telegram", error: "token/chat missing" };
  try {
    const resp = await fetch(`https://api.telegram.org/bot${token}/sendMessage`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chat_id: chatId, text: text.slice(0, 4096), disable_web_page_preview: true }),
    });
    const payload = await resp.json().catch(() => ({}));
    if (!resp.ok || !payload.ok) {
      return { ok: false, channel: "Telegram", error: payload.description || `HTTP ${resp.status}` };
    }
    return { ok: true, channel: "Telegram", message_id: payload.result?.message_id };
  } catch (e) {
    return { ok: false, channel: "Telegram", error: `network error (${e.name})` };
  }
}

function normalizeTwilioNumber(number) {
  let n = (number || "").trim();
  if (!n) return "";
  if (n.toLowerCase().startsWith("whatsapp:")) return n;
  if (!n.startsWith("+")) n = "+" + n.replace(/^0+/, "");
  return `whatsapp:${n}`;
}

async function sendWhatsAppTwilio(sid, token, fromNumber, toNumber, text) {
  if (!sid || !token || !fromNumber || !toNumber) {
    return { ok: false, channel: "WhatsApp (Twilio)", error: "credentials missing" };
  }
  try {
    const body = new URLSearchParams({
      From: normalizeTwilioNumber(fromNumber),
      To: normalizeTwilioNumber(toNumber),
      Body: text.slice(0, 1600),
    });
    const resp = await fetch(`https://api.twilio.com/2010-04-01/Accounts/${sid}/Messages.json`, {
      method: "POST",
      headers: {
        Authorization: `Basic ${btoa(`${sid}:${token}`)}`,
        "Content-Type": "application/x-www-form-urlencoded",
      },
      body,
    });
    const payload = await resp.json().catch(() => ({}));
    if (!resp.ok) return { ok: false, channel: "WhatsApp (Twilio)", error: payload.message || `HTTP ${resp.status}` };
    return { ok: true, channel: "WhatsApp (Twilio)", message_id: payload.sid };
  } catch (e) {
    return { ok: false, channel: "WhatsApp (Twilio)", error: `network error (${e.name})` };
  }
}

function normalizeMetaPhone(number) {
  let n = (number || "").trim();
  if (n.toLowerCase().startsWith("whatsapp:")) n = n.slice("whatsapp:".length);
  return n.replace(/\D/g, "");
}

async function sendWhatsAppMeta(token, phoneId, toNumber, text) {
  if (!token || !phoneId || !toNumber) {
    return { ok: false, channel: "WhatsApp (Meta Cloud)", error: "credentials missing" };
  }
  try {
    const resp = await fetch(`https://graph.facebook.com/v21.0/${phoneId}/messages`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        messaging_product: "whatsapp", to: normalizeMetaPhone(toNumber),
        type: "text", text: { preview_url: false, body: text.slice(0, 4096) },
      }),
    });
    const payload = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const err = payload.error?.message || `HTTP ${resp.status}`;
      return { ok: false, channel: "WhatsApp (Meta Cloud)", error: err };
    }
    return { ok: true, channel: "WhatsApp (Meta Cloud)", message_id: payload.messages?.[0]?.id };
  } catch (e) {
    return { ok: false, channel: "WhatsApp (Meta Cloud)", error: `network error (${e.name})` };
  }
}

export async function dispatchAlerts(text, config, { sendTelegram: tg = true, sendWhatsapp: wa = true } = {}) {
  const results = [];
  if (tg) results.push(await sendTelegram(config.telegram_bot_token, config.telegram_chat_id, text));
  if (wa) {
    const provider = (config.whatsapp_provider || "Twilio").trim();
    if (provider.toLowerCase().startsWith("meta")) {
      results.push(await sendWhatsAppMeta(config.meta_access_token, config.meta_phone_number_id, config.whatsapp_to, text));
    } else {
      results.push(await sendWhatsAppTwilio(config.twilio_account_sid, config.twilio_auth_token, config.twilio_whatsapp_from, config.whatsapp_to, text));
    }
  }
  return results;
}

export function configFromEnv(env) {
  return {
    telegram_bot_token: env.TELEGRAM_BOT_TOKEN || "",
    telegram_chat_id: env.TELEGRAM_CHAT_ID || "",
    whatsapp_provider: env.WHATSAPP_PROVIDER || "Twilio",
    whatsapp_to: env.WHATSAPP_TO || "",
    twilio_account_sid: env.TWILIO_ACCOUNT_SID || "",
    twilio_auth_token: env.TWILIO_AUTH_TOKEN || "",
    twilio_whatsapp_from: env.TWILIO_WHATSAPP_FROM || "whatsapp:+14155238886",
    meta_access_token: env.WHATSAPP_ACCESS_TOKEN || "",
    meta_phone_number_id: env.WHATSAPP_PHONE_NUMBER_ID || "",
  };
}
