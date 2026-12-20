// GET /api/cron  -> starts the GitHub "Daily data update" at about midnight Lagos time.
// GitHub's own schedule often runs hours late; a run started this way (like pressing "Run workflow") begins within a
// minute. Vercel calls this from the "crons" entry in vercel.json.
//
// Settings in Vercel -> Project -> Settings -> Environment Variables:
//   CRON_SECRET          any long random text. Vercel sends it with its own calls, so nobody else can trigger runs.
//   GH_DISPATCH_TOKEN    a GitHub fine-grained token for this repository only, with "Actions: Read and write".
const REPO = "IykeSol/Intelligent-Soccer-Prediction-System";
const WORKFLOW = "daily-update.yml";
const FRESH_HOURS = 3;     // the data is that recent already: nothing to do

export default async function handler(req, res) {
  res.setHeader("Content-Type", "application/json");
  res.setHeader("Cache-Control", "no-store");
  // one log line per call (Vercel -> Logs), never the secrets
  const say = (code, body) => { console.log(`cron ${code} ${JSON.stringify(body)}`); res.statusCode = code; res.end(JSON.stringify(body)); };
  const secret = process.env.CRON_SECRET, token = process.env.GH_DISPATCH_TOKEN;
  if (!secret || !token) return say(503, { ok: false, error: "not set up: add CRON_SECRET and GH_DISPATCH_TOKEN in Vercel" });
  if (req.headers.authorization !== `Bearer ${secret}`) return say(401, { ok: false, error: "unauthorized" });
  try {
    const host = req.headers["x-forwarded-host"] || req.headers.host;
    const meta = await fetch(`https://${host}/data/meta.json?t=${Date.now()}`).then((r) => r.json()).catch(() => null);
    const age = meta?.exported_at ? (Date.now() - Date.parse(meta.exported_at + "Z")) / 36e5 : Infinity;
    if (age >= 0 && age < FRESH_HOURS) return say(200, { ok: true, started: false, reason: `data is ${age.toFixed(1)} hours old` });
    const r = await fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, Accept: "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "soccer-predictor-cron", "Content-Type": "application/json" },
      body: JSON.stringify({ ref: "main" }),
      signal: AbortSignal.timeout(10000),
    });
    if (r.status === 204) return say(200, { ok: true, started: true });
    return say(502, { ok: false, error: `GitHub said ${r.status}`, detail: (await r.text()).slice(0, 200) });
  } catch (e) {
    return say(502, { ok: false, error: "could not reach GitHub" });
  }
}
