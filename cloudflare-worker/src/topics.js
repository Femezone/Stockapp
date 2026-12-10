// News topic rules ported 1:1 from StockApp alert_notifier.py NEWS_TOPICS.
// Keep in sync with the Python version if topics/wording change there.
export const NEWS_TOPICS = {
  "Fed / US Rates": {
    keywords: ["fed", "federal reserve", "powell", "rate hike", "rate cut", "rates held", "us inflation", "cpi"],
    impact_pos: "US rates soft: global risk-on, FII inflows, rupee & IT ko support",
    impact_neg: "Fed hawkish/rate-hike: dollar strong, FII outflow risk, IT/banking pressure",
    action: "Naya buy roko/support check karo; IT stocks me jyada dhyan do. Rate-cut news aaye to dip-buy socho.",
  },
  "Crude Oil": {
    keywords: ["crude", "oil prices", "brent", "wti", "oPEC", "petrol", "diesel"],
    impact_pos: "Crude upar: OMCs (BPCL/HPCL/IOC), paints, tyre, aviation par pressure; energy cos ko fayda",
    impact_neg: "Crude neeche: OMCs/paints/tyre ko fayda, current account improve",
    action: "Crude spike par OMC/paint/tyre avoid; crude girne par inme dip-buy socho.",
  },
  "Trade Deal / Tariff": {
    keywords: ["trade deal", "trade war", "tariff", "export ban", "import duty", "fta", "deal signed", "deal postponed"],
    impact_pos: "Deal sign/relief: exporters (IT, pharma, textiles) ko fayda, market up",
    impact_neg: "Deal delay/tariff badhe: exporter stocks pressure, rupee weak, market down",
    action: "Exporter-heavy portfolio hai to support check karo; deal-delay par fresh buy 1-2 din talo.",
  },
  "War / Geopolitics": {
    keywords: ["war", "attack", "missile", "invasion", "ceasefire", "sanctions", "red sea", "defence deal"],
    impact_pos: "Tension kam/ceasefire: risk-on rally, defence stocks thande, market up",
    impact_neg: "War/tension badhe: crash risk, crude spike, defence stocks up",
    action: "War headline par panic sell mat karo — pehle index/support check karo.",
  },
  "RBI / India Policy": {
    keywords: ["rbi", "repo rate", "monetary policy", "budget"],
    impact_pos: "Dovish RBI/budget relief: banking/NBFC up, market rally",
    impact_neg: "Hawkish RBI/tightening: banking/NBFC pressure, rate-sensitive stocks down",
    action: "RBI day par banking stocks me stop-loss tight rakho; policy ke baad hi naya buy socho.",
  },
  "Japan / Global": {
    keywords: ["japan", "bank of japan", "yen", "nikkei", "china", "ecb"],
    impact_pos: "Global cues positive: FII risk-on, broad rally mumkin",
    impact_neg: "Global selloff (Japan/China/EU): FII outflow risk, Indian opening weak",
    action: "Global selloff subah dikhe to opening me panic mat karo — pehle 30 min ka trend dekho.",
  },
  "Govt Policy": {
    keywords: ["cabinet approves", "government policy", "new policy", "budget", "finance ministry", "subsidy", "pli scheme", "export policy", "import policy", "sebi circular", "sebi new rule", "gst change", "tax change"],
    impact_pos: "Policy support/relief: fayda uthane wale sectors (infra, defence, EV, exports) me rally",
    impact_neg: "Policy tightening/tax badhe: affected sectors par pressure, broad market weak ho sakta hai",
    action: "Policy jis sector ko fayda/nuksan deta hai, usi sector ke stocks pehle check karo. Khabar ke baad sector chart dekho, phir entry/exit.",
  },
  "Company Orders & Deals": {
    keywords: ["wins order", "won order", "order worth", "bagged order", "contract worth", "crore deal", "acquisition", "merger", "stake sale", "bulk deal", "block deal"],
    impact_pos: "Bada order/deal: usi stock me gap-up/rally, sector peers me bhi interest",
    impact_neg: "Deal cancel/failed acquisition: stock me sharp fall possible",
    action: "Order news par stock gap-up khule to chase mat karo — VWAP/support par dip-buy socho. Tumhari holding hai to puraani entry par profit-lock socho.",
  },
  "Threats & Probes": {
    keywords: ["sebi probe", "sebi bans", "fraud", "scam", "raid", "investigation", "penalty", "fine imposed", "default", "insolvency", "bankruptcy", "downgrade"],
    impact_pos: "Threat clear/question cleared: stock me relief rally possible",
    impact_neg: "Probe/fraud/penalty: stock me sharp fall, sector contagion, FII/DII exit risk",
    action: "Agar tumhari holding hai to support check karo aur exit socho; naya buy bilkul talo jab tak clear na ho.",
  },
  "Results / Earnings": {
    keywords: ["results", "earnings", "q2 profit", "beat estimates", "miss estimates", "revenue growth", "dividend"],
    impact_pos: "Strong results: stock-specific rally, sector up",
    impact_neg: "Weak results: stock-specific fall, sector contagion possible",
    action: "Result ke baad gap-up chase mat karo; gap-down par support check karke hi averaging socho.",
  },
};

export const STRONG_NEG = new Set(["crash", "plunge", "fall", "falls", "drop", "drops", "slump", "panic", "selloff", "tumble", "decline", "postponed", "delayed", "cancelled", "ban", "sanction", "war", "attack", "missile", "hike", "surge in yields"]);
export const STRONG_POS = new Set(["surge", "rally", "rallies", "gain", "gains", "jump", "jumps", "record", "beat", "beats", "growth", "win", "wins", "signed", "deal", "approval", "cut", "eases", "ceasefire"]);
